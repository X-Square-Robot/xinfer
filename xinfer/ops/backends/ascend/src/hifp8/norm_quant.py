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

"""Fused TileLang (Add+)RMSNorm and (Add+)LayerNorm + HiFloat8 quantization kernels.

All weights (``gamma`` = ``weight.float()`` or ``(1 + weight).float()`` for zero-centered
RMSNorm, and ``beta`` = ``bias.float()`` for LayerNorm) are precomputed once in FP32 by
the Python backend via ``_native.derived(...)`` (mirroring ``src/mxfp8/rms_norm_quant.py``),
eliminating per-row weight dtype/zero-center branching inside the SIMD loops.
"""

from pathlib import Path

import tilelang.ascend.language as T

from hifp8._common import (
    CORES,
    HIF8_DYN_MAX,
    HIF8_INV_DYN_MAX,
    PACK_COLS,
    dyn_inv_scale_vec,
    load_bf16_f32,
    pack_hif8_256,
    rms_inv_denom,
    safe_scale_factors,
    scale_pack_hif8_256,
    store_f32_bf16,
    vdup_f32_bits,
    vec_amax_f32_broadcast,
    vec_amax_u32_broadcast,
)

_HERE = Path(__file__).resolve().parent

COMPILE_OPTIONS = (f"-I{_HERE}",)

STATIC_ASCENDC = {
    "hf8_rmsnorm_static_quant": str(_HERE / "hf8_rmsnorm_static_quant.asc"),
    "hf8_layernorm_static_quant": str(_HERE / "hf8_layernorm_static_quant.asc"),
}

MAX_K = 8192


@T.macro
def _zero_pad_tail_bf16(buf, base, m16):
    zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
    for zb in range(PACK_COLS // 64):
        T.simd.vsts(buf[base + zb * 64], zv, m16, dist="PK_B32")


@T.macro
def _zero_pad_tail_f32(buf, base, m32):
    zv = T.simd.vdup(0.0, "float32")
    for zb in range(PACK_COLS // 64):
        T.simd.vsts(buf[base + zb * 64], zv, m32, dist="NORM_B32")


@T.macro
def _copy_f32_padded(src, dst, k, n_chunks):
    nc = T.cast((k + PACK_COLS - 1) // PACK_COLS, "int32")
    for b in T.serial(nc):
        bo = T.cast(b, "int64") * PACK_COLS
        if bo + PACK_COLS <= k:
            T.copy(src[bo : bo + PACK_COLS], dst[b * PACK_COLS : b * PACK_COLS + PACK_COLS])
        else:
            with T.SimdVF():
                _zero_pad_tail_f32(dst, b * PACK_COLS, T.simd.pset(32, "PAT_ALL"))
            for sub in range(PACK_COLS // 64):
                if bo + sub * 64 < k:
                    so = bo + sub * 64
                    T.copy(src[so : so + 64], dst[b * PACK_COLS + sub * 64 : b * PACK_COLS + sub * 64 + 64])


@T.macro
def _copy_row_bf16_in(src, row_off, dst, k, n_chunks):
    nc = T.cast((k + PACK_COLS - 1) // PACK_COLS, "int32")
    for b in T.serial(nc):
        bo = T.cast(b, "int64") * PACK_COLS
        if bo + PACK_COLS <= k:
            T.copy(src[row_off + bo : row_off + bo + PACK_COLS], dst[b * PACK_COLS : b * PACK_COLS + PACK_COLS])
        else:
            with T.SimdVF():
                _zero_pad_tail_bf16(dst, b * PACK_COLS, T.simd.pset(16, "PAT_ALL"))
            for sub in range(PACK_COLS // 64):
                if bo + sub * 64 < k:
                    so = bo + sub * 64
                    T.copy(src[row_off + so : row_off + so + 64],
                           dst[b * PACK_COLS + sub * 64 : b * PACK_COLS + sub * 64 + 64])


@T.macro
def _copy_row_out(src, dst, row_off, k, n_chunks):
    nc = T.cast((k + PACK_COLS - 1) // PACK_COLS, "int32")
    for b in T.serial(nc):
        bo = T.cast(b, "int64") * PACK_COLS
        if bo + PACK_COLS <= k:
            T.copy(src[bo : bo + PACK_COLS], dst[row_off + bo : row_off + bo + PACK_COLS])
        else:
            for sub in range(PACK_COLS // 64):
                if bo + sub * 64 < k:
                    so = bo + sub * 64
                    T.copy(src[bo + sub * 64 : bo + sub * 64 + 64],
                           dst[row_off + so : row_off + so + 64])


def hf8_add_rmsnorm_keep_quant(k_max=MAX_K, cores=CORES):
    """Fused (Add+)RMSNorm + row keep mask + optional dual BF16 & static HiFloat8 output."""
    n_chunks = k_max // PACK_COLS

    @T.prim_func
    def main(soh: T.handle, qh: T.handle, ybh: T.handle, xh: T.handle, rh: T.handle, gh: T.handle,
             kh: T.handle, sh: T.handle, eps_bits: T.int64, inv_k_bits: T.int64,
             rows: T.int64, k: T.int64, has_res: T.int64, has_keep: T.int64, emit_q: T.int64, emit_bf16: T.int64):
        sum_out = T.match_buffer(soh, (rows * k,), "bfloat16")
        q_out = T.match_buffer(qh, (rows * k,), "uint8")
        yb_out = T.match_buffer(ybh, (rows * k,), "bfloat16")
        x = T.match_buffer(xh, (rows * k,), "bfloat16")
        res = T.match_buffer(rh, (rows * k,), "bfloat16")
        gamma = T.match_buffer(gh, (k,), "float32")
        keep = T.match_buffer(kh, (rows,), "float32")
        s_in = T.match_buffer(sh, (1,), "float32")
        eps = T.reinterpret("float32", T.cast(eps_bits, "uint32"))
        inv_k = T.reinterpret("float32", T.cast(inv_k_bits, "uint32"))

        blocks = T.max(T.int64(1), T.min(rows, T.int64(cores)))
        with T.Kernel(blocks) as core:
            w_ub = T.alloc_shared((k_max + 256,), "float32")
            x_ub = T.alloc_shared((k_max + 256,), "bfloat16")
            r_ub = T.alloc_shared((k_max + 256,), "bfloat16")
            o_ub = T.alloc_shared((k_max + 256,), "bfloat16")
            yb_ub = T.alloc_shared((k_max + 256,), "bfloat16")
            q_ub = T.alloc_shared((k_max + 256,), "uint8")
            s_ub = T.alloc_shared((64,), "float32")
            kv_ub = T.alloc_shared((64,), "float32")
            _copy_f32_padded(gamma, w_ub, k, n_chunks)

            s_ub[1] = T.float32(1.0)
            s_ub[2] = T.float32(0.0)
            if emit_q != 0:
                T.copy(s_in[0:1], s_ub[0:1])
                pm, iv = safe_scale_factors(s_ub[0])
                s_ub[1] = pm
                s_ub[2] = iv
            pm_val = s_ub[1]
            iv_val = s_ub[2]

            nc = T.cast((k + PACK_COLS - 1) // PACK_COLS, "int32")
            for step in T.serial(T.ceildiv(rows, blocks)):
                row = step * blocks + core
                if row < rows:
                    row_off = row * k
                    _copy_row_bf16_in(x, row_off, x_ub, k, n_chunks)
                    if has_res != 0:
                        _copy_row_bf16_in(res, row_off, r_ub, k, n_chunks)
                    kv_ub[0] = T.float32(1.0)
                    if has_keep != 0:
                        T.copy(keep[row : row + 1], kv_ub[0:1])
                    k_val = kv_ub[0]
                    with T.SimdVF():
                        m32 = T.simd.pset(32, "PAT_ALL")
                        m16 = T.simd.pset(16, "PAT_ALL")
                        m8 = T.simd.pset(8, "PAT_ALL")
                        v_one = T.simd.vdup(1.0, "float32")
                        v_eps = vdup_f32_bits(eps_bits)
                        v_invk = vdup_f32_bits(inv_k_bits)
                        v_keep = T.simd.vdup(k_val, "float32")
                        v_pre = T.simd.vdup(pm_val, "float32")
                        v_inv = T.simd.vdup(iv_val, "float32")
                        acc = T.simd.alloc_local((4,), "float32")
                        for j in range(4):
                            acc[j] = T.simd.vdup(0.0, "float32")
                        if has_res != 0:
                            for c in T.serial(nc):
                                co = c * PACK_COLS
                                v0 = T.simd.vadd(load_bf16_f32(x_ub, co, m16), load_bf16_f32(r_ub, co, m16), m32)
                                v1 = T.simd.vadd(load_bf16_f32(x_ub, co + 64, m16), load_bf16_f32(r_ub, co + 64, m16), m32)
                                v2 = T.simd.vadd(load_bf16_f32(x_ub, co + 128, m16), load_bf16_f32(r_ub, co + 128, m16), m32)
                                v3 = T.simd.vadd(load_bf16_f32(x_ub, co + 192, m16), load_bf16_f32(r_ub, co + 192, m16), m32)
                                store_f32_bf16(o_ub, co, v0, m16)
                                store_f32_bf16(o_ub, co + 64, v1, m16)
                                store_f32_bf16(o_ub, co + 128, v2, m16)
                                store_f32_bf16(o_ub, co + 192, v3, m16)
                                acc[0] = T.simd.vadd(acc[0], T.simd.vmul(v0, v0, m32), m32)
                                acc[1] = T.simd.vadd(acc[1], T.simd.vmul(v1, v1, m32), m32)
                                acc[2] = T.simd.vadd(acc[2], T.simd.vmul(v2, v2, m32), m32)
                                acc[3] = T.simd.vadd(acc[3], T.simd.vmul(v3, v3, m32), m32)
                            inv_rms = T.simd.vmul(rms_inv_denom(acc[0], acc[1], acc[2], acc[3], m32, v_invk, v_eps, v_one), v_keep, m32)
                            for c in T.serial(nc):
                                co = c * PACK_COLS
                                a0 = T.simd.vadd(load_bf16_f32(x_ub, co, m16), load_bf16_f32(r_ub, co, m16), m32)
                                a1 = T.simd.vadd(load_bf16_f32(x_ub, co + 64, m16), load_bf16_f32(r_ub, co + 64, m16), m32)
                                a2 = T.simd.vadd(load_bf16_f32(x_ub, co + 128, m16), load_bf16_f32(r_ub, co + 128, m16), m32)
                                a3 = T.simd.vadd(load_bf16_f32(x_ub, co + 192, m16), load_bf16_f32(r_ub, co + 192, m16), m32)
                                y0 = T.simd.vmul(T.simd.vmul(a0, inv_rms, m32), T.simd.vld(w_ub[co]), m32)
                                y1 = T.simd.vmul(T.simd.vmul(a1, inv_rms, m32), T.simd.vld(w_ub[co + 64]), m32)
                                y2 = T.simd.vmul(T.simd.vmul(a2, inv_rms, m32), T.simd.vld(w_ub[co + 128]), m32)
                                y3 = T.simd.vmul(T.simd.vmul(a3, inv_rms, m32), T.simd.vld(w_ub[co + 192]), m32)
                                if emit_bf16 != 0:
                                    store_f32_bf16(yb_ub, co, y0, m16)
                                    store_f32_bf16(yb_ub, co + 64, y1, m16)
                                    store_f32_bf16(yb_ub, co + 128, y2, m16)
                                    store_f32_bf16(yb_ub, co + 192, y3, m16)
                                if emit_q != 0:
                                    T.simd.vsts(q_ub[co], scale_pack_hif8_256(y0, y1, y2, y3, v_pre, v_inv, m32, m8),
                                                m8, dist="NORM_B8")
                        else:
                            for c in T.serial(nc):
                                co = c * PACK_COLS
                                v0 = load_bf16_f32(x_ub, co, m16)
                                v1 = load_bf16_f32(x_ub, co + 64, m16)
                                v2 = load_bf16_f32(x_ub, co + 128, m16)
                                v3 = load_bf16_f32(x_ub, co + 192, m16)
                                acc[0] = T.simd.vadd(acc[0], T.simd.vmul(v0, v0, m32), m32)
                                acc[1] = T.simd.vadd(acc[1], T.simd.vmul(v1, v1, m32), m32)
                                acc[2] = T.simd.vadd(acc[2], T.simd.vmul(v2, v2, m32), m32)
                                acc[3] = T.simd.vadd(acc[3], T.simd.vmul(v3, v3, m32), m32)
                            inv_rms = T.simd.vmul(rms_inv_denom(acc[0], acc[1], acc[2], acc[3], m32, v_invk, v_eps, v_one), v_keep, m32)
                            for c in T.serial(nc):
                                co = c * PACK_COLS
                                y0 = T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co, m16), inv_rms, m32), T.simd.vld(w_ub[co]), m32)
                                y1 = T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 64, m16), inv_rms, m32), T.simd.vld(w_ub[co + 64]), m32)
                                y2 = T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 128, m16), inv_rms, m32), T.simd.vld(w_ub[co + 128]), m32)
                                y3 = T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 192, m16), inv_rms, m32), T.simd.vld(w_ub[co + 192]), m32)
                                if emit_bf16 != 0:
                                    store_f32_bf16(yb_ub, co, y0, m16)
                                    store_f32_bf16(yb_ub, co + 64, y1, m16)
                                    store_f32_bf16(yb_ub, co + 128, y2, m16)
                                    store_f32_bf16(yb_ub, co + 192, y3, m16)
                                if emit_q != 0:
                                    T.simd.vsts(q_ub[co], scale_pack_hif8_256(y0, y1, y2, y3, v_pre, v_inv, m32, m8),
                                                m8, dist="NORM_B8")
                    if has_res != 0:
                        _copy_row_out(o_ub, sum_out, row_off, k, n_chunks)
                    if emit_bf16 != 0:
                        _copy_row_out(yb_ub, yb_out, row_off, k, n_chunks)
                    if emit_q != 0:
                        _copy_row_out(q_ub, q_out, row_off, k, n_chunks)

    return main


def build_programs():
    yield "hf8_add_rmsnorm_keep_quant", hf8_add_rmsnorm_keep_quant()
