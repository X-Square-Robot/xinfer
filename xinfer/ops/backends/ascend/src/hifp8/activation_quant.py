# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Fused TileLang activation + HiFloat8 quantization kernels for Ascend 950DT.

Kernels:
- ``hf8_swiglu_static_quant``
- ``hf8_gelu_tanh_static_quant``
- ``hf8_gelu_static_quant``
"""

from pathlib import Path

import tilelang.ascend.language as T

from hifp8._common import (
    CORES,
    HIF8_INV_DYN_MAX,
    PACK_COLS,
    dyn_inv_scale_vec,
    gelu_exact_f32,
    gelu_tanh_f32,
    load_bf16_f32,
    pack_hif8_256,
    safe_scale_factors,
    scale_pack_hif8_256,
    silu_mul_f32,
    store_f32_bf16,
    vec_amax_f32_broadcast,
    vec_amax_u32_broadcast,
)

_HERE = Path(__file__).resolve().parent

COMPILE_OPTIONS = (f"-I{_HERE}",)

STATIC_ASCENDC = {
    "hf8_swiglu_static_quant": str(_HERE / "hf8_swiglu_static_quant.asc"),
    "hf8_gelu_tanh_static_quant": str(_HERE / "hf8_gelu_tanh_static_quant.asc"),
}

SWIGLU_STRIP = 1024
ELEM_STRIP = 8192
MAX_K = 12288


def _make_unary_static_quant(act_fn, strip_cols=ELEM_STRIP, cores=CORES, stages=2):
    """Factory for 2-stage 32 KB-burst pipelined unary activation + static HiFloat8 quantization."""
    packs = strip_cols // PACK_COLS

    @T.prim_func
    def main(qh: T.handle, xh: T.handle, sh: T.handle, rows: T.int64, cols: T.int64):
        total = rows * cols
        q = T.match_buffer(qh, (total,), "uint8")
        x = T.match_buffer(xh, (total,), "bfloat16")
        s = T.match_buffer(sh, (1,), "float32")
        blocks = T.max(T.int64(1), T.min((total + 2047) // 2048, T.int64(cores)))
        with T.Kernel(blocks) as core:
            x_ub = T.alloc_shared((strip_cols + 128,), "bfloat16")
            q_ub = T.alloc_shared((strip_cols + 256,), "uint8")
            s_ub = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({x_ub: stages, q_ub: stages, s_ub: 1})

            T.copy(s[0:1], s_ub[0:1])
            pre_mul, inv_s = safe_scale_factors(s_ub[0])

            n_strips = total // strip_cols
            for step in T.Pipelined((n_strips + blocks - 1) // blocks, num_stages=stages):
                sidx = step * blocks + core
                if sidx < n_strips:
                    off = sidx * strip_cols
                    T.copy(x[off : off + strip_cols], x_ub[0 : strip_cols])
                    with T.SimdVF():
                        m32 = T.simd.pset(32, "PAT_ALL")
                        m16 = T.simd.pset(16, "PAT_ALL")
                        m8 = T.simd.pset(8, "PAT_ALL")
                        v_pre = T.simd.vdup(pre_mul, "float32")
                        v_inv = T.simd.vdup(inv_s, "float32")
                        for p in range(packs):
                            pb = p * PACK_COLS
                            r0 = act_fn(load_bf16_f32(x_ub, pb, m16), m32)
                            r1 = act_fn(load_bf16_f32(x_ub, pb + 64, m16), m32)
                            r2 = act_fn(load_bf16_f32(x_ub, pb + 128, m16), m32)
                            r3 = act_fn(load_bf16_f32(x_ub, pb + 192, m16), m32)
                            T.simd.vsts(q_ub[pb], scale_pack_hif8_256(r0, r1, r2, r3, v_pre, v_inv, m32, m8),
                                        m8, dist="NORM_B8")
                    T.copy(q_ub[0 : strip_cols], q[off : off + strip_cols])

            done = n_strips * strip_cols
            rem = total - done
            if rem > 0:
                rx_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
                rq_ub = T.alloc_shared((PACK_COLS + 256,), "uint8")
                n_rem = (rem + PACK_COLS - 1) // PACK_COLS
                rsteps = (n_rem + blocks - 1) // blocks
                for rstep in T.serial(rsteps):
                    rt = rstep * blocks + core
                    if rt < n_rem:
                        rcol = rt * PACK_COLS
                        roff = done + rcol
                        rlen = rem - rcol
                        if rlen >= PACK_COLS:
                            T.copy(x[roff : roff + PACK_COLS], rx_ub[0 : PACK_COLS])
                        else:
                            with T.SimdVF():
                                z16 = T.simd.pset(16, "PAT_ALL")
                                zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                for zb in range(PACK_COLS // 64):
                                    T.simd.vsts(rx_ub[zb * 64], zv, z16, dist="PK_B32")
                            for sub in range(PACK_COLS // 64):
                                if sub * 64 < rlen:
                                    T.copy(x[roff + sub * 64 : roff + sub * 64 + 64], rx_ub[sub * 64 : sub * 64 + 64])
                        with T.SimdVF():
                            rm32 = T.simd.pset(32, "PAT_ALL")
                            rm16 = T.simd.pset(16, "PAT_ALL")
                            rm8 = T.simd.pset(8, "PAT_ALL")
                            rv_pre = T.simd.vdup(pre_mul, "float32")
                            rv_inv = T.simd.vdup(inv_s, "float32")
                            r0 = act_fn(load_bf16_f32(rx_ub, 0, rm16), rm32)
                            r1 = act_fn(load_bf16_f32(rx_ub, 64, rm16), rm32)
                            r2 = act_fn(load_bf16_f32(rx_ub, 128, rm16), rm32)
                            r3 = act_fn(load_bf16_f32(rx_ub, 192, rm16), rm32)
                            T.simd.vsts(rq_ub[0], scale_pack_hif8_256(r0, r1, r2, r3, rv_pre, rv_inv, rm32, rm8),
                                        rm8, dist="NORM_B8")
                        if rlen >= PACK_COLS:
                            T.copy(rq_ub[0 : PACK_COLS], q[roff : roff + PACK_COLS])
                        else:
                            for sub in range(PACK_COLS // 64):
                                if sub * 64 < rlen:
                                    T.copy(rq_ub[sub * 64 : sub * 64 + 64], q[roff + sub * 64 : roff + sub * 64 + 64])

    return main


def build_programs():
    yield "hf8_gelu_static_quant", _make_unary_static_quant(gelu_exact_f32)
