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

"""Fused TileLang GDN gated-RMSNorm + HiFloat8 quantization epilogue for Ascend 950DT.

Computes per-(token, head) ``w * rmsnorm(x) * silu(z)`` and emits either static
per-tensor HiFloat8 bytes (``emit_q != 0``) or BF16 (``emit_q == 0``).
Supports the CANN GDN head shapes ``dv == 128`` and ``hv`` in ``{16, 32}``
(``c_dim = hv * dv`` in ``{2048, 4096}``), with ``z_stride >= c_dim``. The Python
caller envelope (``hifp8/matmul.py`` ``gdn_quant_out``) enforces these shapes via
``_cann_gdn_supported`` and routes any other shape to the BF16 fallback.
"""

import tilelang.ascend.language as T

from hifp8._common import (
    CORES,
    PACK_COLS,
    load_bf16_f32,
    safe_scale_factors,
    scale_pack_hif8_256,
    silu_mul_f32,
    store_f32_bf16,
    vdup_f32_bits,
)

MAX_DV = 512
MAX_CDIM = 4096
FAST_CDIM = 2048


def _head128_norm_gate(tx_ub, tz_ub, co, w0, w1, v_invd, v_eps, v_one, m32, m16):
    x0 = load_bf16_f32(tx_ub, co, m16)
    x1 = load_bf16_f32(tx_ub, co + 64, m16)
    ss = T.simd.vadd(T.simd.vmul(x0, x0, m32), T.simd.vmul(x1, x1, m32), m32)
    tot = T.simd.vdupv(T.simd.vcadd(ss, m32), m32)
    inv_r = T.simd.vdiv(
        v_one,
        T.simd.vsqrt(T.simd.vadd(T.simd.vmul(tot, v_invd, m32), v_eps, m32), m32, precision="ftz_true"),
        m32,
        precision="ftz_true",
    )
    y0 = silu_mul_f32(load_bf16_f32(tz_ub, co, m16), T.simd.vmul(T.simd.vmul(x0, inv_r, m32), w0, m32), m32)
    y1 = silu_mul_f32(load_bf16_f32(tz_ub, co + 64, m16), T.simd.vmul(T.simd.vmul(x1, inv_r, m32), w1, m32), m32)
    return y0, y1


def hf8_gdr_gate_rmsnorm_quant(dv_max=MAX_DV, cores=CORES, stages=2):
    """Fused per-head GDN RMSNorm * SiLU(z) + optional static HiFloat8 quantization."""
    n_chunks = dv_max // PACK_COLS
    c_chunks = MAX_CDIM // PACK_COLS

    @T.prim_func
    def main(qh: T.handle, bfh: T.handle, xh: T.handle, zh: T.handle, wh: T.handle, sh: T.handle,
             eps_bits: T.int64, inv_dv_bits: T.int64, tokens: T.int64, hv: T.int64,
             dv: T.int64, z_stride: T.int64, emit_q: T.int64):
        c_dim = hv * dv
        q_out = T.match_buffer(qh, (tokens * c_dim,), "uint8")
        bf_out = T.match_buffer(bfh, (tokens * c_dim,), "bfloat16")
        x_in = T.match_buffer(xh, (tokens * c_dim,), "bfloat16")
        z_in = T.match_buffer(zh, (tokens * z_stride,), "bfloat16")
        w_in = T.match_buffer(wh, (dv,), "float32")
        s_in = T.match_buffer(sh, (1,), "float32")

        blocks = T.max(T.int64(1), T.min(tokens, T.int64(cores)))
        with T.Kernel(blocks) as core:
            w_ub = T.alloc_shared((dv_max + 256,), "float32")
            s_ub = T.alloc_shared((64,), "float32")
            for b in range(n_chunks):
                if b * PACK_COLS < dv:
                    if b * PACK_COLS + PACK_COLS <= dv:
                        T.copy(w_in[b * PACK_COLS : b * PACK_COLS + PACK_COLS],
                               w_ub[b * PACK_COLS : b * PACK_COLS + PACK_COLS])
                    else:
                        with T.SimdVF():
                            m32z = T.simd.pset(32, "PAT_ALL")
                            zv = T.simd.vdup(0.0, "float32")
                            for zb in range(PACK_COLS // 64):
                                T.simd.vsts(w_ub[b * PACK_COLS + zb * 64], zv, m32z, dist="NORM_B32")
                        for sub in range(PACK_COLS // 64):
                            if b * PACK_COLS + sub * 64 < dv:
                                so = b * PACK_COLS + sub * 64
                                T.copy(w_in[so : so + 64], w_ub[so : so + 64])

            s_ub[1] = T.float32(1.0)
            s_ub[2] = T.float32(0.0)
            if emit_q != 0:
                T.copy(s_in[0:1], s_ub[0:1])
                pm, iv = safe_scale_factors(s_ub[0])
                s_ub[1] = pm
                s_ub[2] = iv
            pm_val = s_ub[1]
            iv_val = s_ub[2]

            c_packs = T.cast(c_dim // PACK_COLS, "int32")

            tx_ub = T.alloc_shared((MAX_CDIM + 128,), "bfloat16")
            tz_ub = T.alloc_shared((MAX_CDIM + 128,), "bfloat16")
            if emit_q != 0:
                tq_ub = T.alloc_shared((MAX_CDIM + 256,), "uint8")
                T.annotate_buffer_versions({tx_ub: stages, tz_ub: stages, tq_ub: stages})
                for step in T.Pipelined(T.ceildiv(tokens, blocks), num_stages=stages):
                    tok = step * blocks + core
                    if tok < tokens:
                        x_off = tok * c_dim
                        z_off = tok * z_stride
                        if c_dim == FAST_CDIM:
                            T.copy(x_in[x_off : x_off + FAST_CDIM], tx_ub[0 : FAST_CDIM])
                            T.copy(z_in[z_off : z_off + FAST_CDIM], tz_ub[0 : FAST_CDIM])
                        else:
                            for b in range(c_chunks):
                                bo = b * PACK_COLS
                                if bo < c_dim:
                                    T.copy(x_in[x_off + bo : x_off + bo + PACK_COLS], tx_ub[bo : bo + PACK_COLS])
                                    T.copy(z_in[z_off + bo : z_off + bo + PACK_COLS], tz_ub[bo : bo + PACK_COLS])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            m8 = T.simd.pset(8, "PAT_ALL")
                            v_one = T.simd.vdup(1.0, "float32")
                            v_eps = vdup_f32_bits(eps_bits)
                            v_invd = vdup_f32_bits(inv_dv_bits)
                            v_pre = T.simd.vdup(pm_val, "float32")
                            v_inv = T.simd.vdup(iv_val, "float32")
                            w0 = T.simd.vld(w_ub[0])
                            w1 = T.simd.vld(w_ub[64])
                            for c in T.serial(c_packs):
                                co = c * PACK_COLS
                                y0, y1 = _head128_norm_gate(tx_ub, tz_ub, co, w0, w1, v_invd, v_eps, v_one, m32, m16)
                                y2, y3 = _head128_norm_gate(
                                    tx_ub, tz_ub, co + 128, w0, w1, v_invd, v_eps, v_one, m32, m16
                                )
                                qb = scale_pack_hif8_256(y0, y1, y2, y3, v_pre, v_inv, m32, m8)
                                T.simd.vsts(tq_ub[co], qb, m8, dist="NORM_B8")
                        if c_dim == FAST_CDIM:
                            T.copy(tq_ub[0 : FAST_CDIM], q_out[x_off : x_off + FAST_CDIM])
                        else:
                            for b in range(c_chunks):
                                bo = b * PACK_COLS
                                if bo < c_dim:
                                    T.copy(tq_ub[bo : bo + PACK_COLS], q_out[x_off + bo : x_off + bo + PACK_COLS])
            else:
                tbf_ub = T.alloc_shared((MAX_CDIM + 128,), "bfloat16")
                T.annotate_buffer_versions({tx_ub: stages, tz_ub: stages, tbf_ub: stages})
                for step in T.Pipelined(T.ceildiv(tokens, blocks), num_stages=stages):
                    tok = step * blocks + core
                    if tok < tokens:
                        x_off = tok * c_dim
                        z_off = tok * z_stride
                        if c_dim == FAST_CDIM:
                            T.copy(x_in[x_off : x_off + FAST_CDIM], tx_ub[0 : FAST_CDIM])
                            T.copy(z_in[z_off : z_off + FAST_CDIM], tz_ub[0 : FAST_CDIM])
                        else:
                            for b in range(c_chunks):
                                bo = b * PACK_COLS
                                if bo < c_dim:
                                    T.copy(x_in[x_off + bo : x_off + bo + PACK_COLS], tx_ub[bo : bo + PACK_COLS])
                                    T.copy(z_in[z_off + bo : z_off + bo + PACK_COLS], tz_ub[bo : bo + PACK_COLS])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            v_one = T.simd.vdup(1.0, "float32")
                            v_eps = vdup_f32_bits(eps_bits)
                            v_invd = vdup_f32_bits(inv_dv_bits)
                            w0 = T.simd.vld(w_ub[0])
                            w1 = T.simd.vld(w_ub[64])
                            for c in T.serial(c_packs):
                                co = c * PACK_COLS
                                y0, y1 = _head128_norm_gate(tx_ub, tz_ub, co, w0, w1, v_invd, v_eps, v_one, m32, m16)
                                y2, y3 = _head128_norm_gate(
                                    tx_ub, tz_ub, co + 128, w0, w1, v_invd, v_eps, v_one, m32, m16
                                )
                                store_f32_bf16(tbf_ub, co, y0, m16)
                                store_f32_bf16(tbf_ub, co + 64, y1, m16)
                                store_f32_bf16(tbf_ub, co + 128, y2, m16)
                                store_f32_bf16(tbf_ub, co + 192, y3, m16)
                        if c_dim == FAST_CDIM:
                            T.copy(tbf_ub[0 : FAST_CDIM], bf_out[x_off : x_off + FAST_CDIM])
                        else:
                            for b in range(c_chunks):
                                bo = b * PACK_COLS
                                if bo < c_dim:
                                    T.copy(tbf_ub[bo : bo + PACK_COLS], bf_out[x_off + bo : x_off + bo + PACK_COLS])

    return main


def build_programs():
    yield "hf8_gdr_gate_rmsnorm_quant", hf8_gdr_gate_rmsnorm_quant()
