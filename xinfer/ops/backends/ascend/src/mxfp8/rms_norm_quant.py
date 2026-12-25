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

"""Zero-centered (add-)RMSNorm and 1x128 MXFP8 shared-scale quantization.

Runtime contract:
- ``x`` and ``res`` (``bfloat16``): row-major rows of stride ``ldx >= k`` elements.
- ``out_s`` (``bfloat16``): contiguous ``(rows * k,)`` sum output equal to BF16(``x + res``)
  when ``add_residual != 0`` and BF16(``x``) otherwise.
- ``gamma`` (``float32``): contiguous ``(k,)`` precomputed ``(1 + weight).float()`` vector.
- ``q`` (``uint8``): contiguous ``(rows * k,)`` E4M3 bytes of the BF16-rounded normalized stream.
- ``s`` (``uint32``): scale words at flat index ``r * n_groups + g`` where
  ``n_groups = ceildiv(k, 128)``, each ``e * 0x01010101``. No word outside
  ``[0, rows * n_groups)`` is written.
- ``eps_bits`` / ``inv_k_bits``: IEEE-754 bit patterns of FP32 ``eps`` and ``1 / k`` packed in
  int64 scalars. ``k`` is any multiple of 32 with ``32 <= k <= MAX_K`` (default 8192); partial
  256-element chunks and partial 128-groups are zero-padded inside UB.

Math (matches ``reference.zero_centered_rms_norm_quantize`` and
``reference.add_zero_centered_rms_norm_quantize`` on BF16 inputs):
``v = x_f32 + res_f32`` (or ``x_f32``), ``inv_rms = 1 / sqrt(sum(v*v) * inv_k + eps)``,
``normed_bf16 = bf16(v * inv_rms * gamma)`` (one BF16 rounding), then 1x128 ``e8m0_ceil``
quantization of the FP32-widened ``normed_bf16``.

Pure helpers return vector values only; all memory operations stay in ``main``.
"""

import tilelang.ascend.language as T

CORES = 64
GROUP = 128
PACK_COLS = 256
CHUNK = 256
TILE_K = 4096
MAX_K = 8192
STAGES_NORM = 2


def _load_bf16_f32(buf, idx, m16):
    return T.simd.vcvt(T.simd.vld(buf[idx], dist="UNPK_B16"), "float32", m16, part=0)


def _group_amax(v0, v1, m32):
    """Max of absolute values over two 64-lane halves (one group), broadcast to lanes."""
    u0 = T.reinterpret("uint32x64", T.simd.vabs(v0, m32))
    u1 = T.reinterpret("uint32x64", T.simd.vabs(v1, m32))
    mxu = T.simd.vmax(u0, u1, m32)
    d1 = T.simd.vcgmax(mxu, m32)
    d2 = T.simd.vcgmax(d1, m32)
    return T.simd.vdupv(d2, m32)


def _pack_groups_bytes(s0, s1, s2, s3, m32, m8):
    """Quantize two 64-lane pairs to FP8 E4M3 (RNE, saturating) and pack 256 bytes."""
    pr_a = T.simd.vdintlv(s0, s1)
    pr_b = T.simd.vdintlv(s2, s3)
    e01, o01 = T.simd.pair_get(pr_a, 0), T.simd.pair_get(pr_a, 1)
    e23, o23 = T.simd.pair_get(pr_b, 0), T.simd.pair_get(pr_b, 1)
    pr_c = T.simd.vdintlv(e01, e23)
    pr_d = T.simd.vdintlv(o01, o23)
    q0, q2 = T.simd.pair_get(pr_c, 0), T.simd.pair_get(pr_c, 1)
    q1, q3 = T.simd.pair_get(pr_d, 0), T.simd.pair_get(pr_d, 1)
    fp0 = T.simd.vcvt(q0, "float8_e4m3", m32, round="ROUND_R", sat=True, part=0)
    fp1 = T.simd.vcvt(q1, "float8_e4m3", m32, round="ROUND_R", sat=True, part=1)
    fp2 = T.simd.vcvt(q2, "float8_e4m3", m32, round="ROUND_R", sat=True, part=2)
    fp3 = T.simd.vcvt(q3, "float8_e4m3", m32, round="ROUND_R", sat=True, part=3)
    o_0 = T.simd.vor(T.reinterpret("uint8x256", fp0), T.reinterpret("uint8x256", fp1), m8)
    o_1 = T.simd.vor(T.reinterpret("uint8x256", fp2), T.reinterpret("uint8x256", fp3), m8)
    return T.simd.vor(o_0, o_1, m8)


def _norm_bf16_f32(a, inv_rms, w, m32, m16):
    """Scale by inv_rms and gamma, round once to BF16, then widen back to FP32 for quantization."""
    prod = T.simd.vmul(T.simd.vmul(a, inv_rms, m32), w, m32)
    n = T.simd.vcvt(prod, "bfloat16", round="ROUND_R")
    return T.simd.vcvt(n, "float32", m16, part=0)


def _rms_inv_denom_from_sum(total, m32, v_invk, v_eps, v_one):
    denom = T.simd.vadd(T.simd.vmul(total, v_invk, m32), v_eps, m32)
    sq = T.simd.vsqrt(denom, m32, precision="ftz_true")
    return T.simd.vdiv(v_one, sq, m32, precision="ftz_true")


def _rms_inv_denom(acc, m32, v_invk, v_eps, v_one):
    sm01 = T.simd.vadd(acc[0], acc[1], m32)
    sm23 = T.simd.vadd(acc[2], acc[3], m32)
    smsum = T.simd.vadd(sm01, sm23, m32)
    total = T.simd.vdupv(T.simd.vcadd(smsum, m32), m32)
    return _rms_inv_denom_from_sum(total, m32, v_invk, v_eps, v_one)


def zc_rmsnorm_mx_quant(k_max=MAX_K, tile_k=TILE_K, cores=CORES, stages=STAGES_NORM):
    """Fused zero-centered (add-)RMSNorm + 1x128 MXFP8 quantization for ``32 <= k <= k_max``."""
    s_tile_words = tile_k // GROUP

    @T.prim_func
    def main(qh: T.handle, sh: T.handle, oh: T.handle, xh: T.handle, rh: T.handle, wh: T.handle,
             eps_bits: T.int64, inv_k_bits: T.int64, rows: T.int64, k: T.int64, ldx: T.int64,
             add_residual: T.int64):
        q = T.match_buffer(qh, (rows * k,), "uint8")
        s = T.match_buffer(sh, (rows * T.ceildiv(k, GROUP),), "uint32")
        out_s = T.match_buffer(oh, (rows * k,), "bfloat16")
        x = T.match_buffer(xh, (rows * ldx,), "bfloat16")
        res = T.match_buffer(rh, (rows * ldx,), "bfloat16")
        gamma = T.match_buffer(wh, (k,), "float32")
        eps = T.reinterpret("float32", T.cast(eps_bits, "uint32"))
        inv_k = T.reinterpret("float32", T.cast(inv_k_bits, "uint32"))

        with T.Kernel(cores) as core:
            # Unified single UB set: tile_k=4096 (stages=2) + v_ub(4096 f32, 1 stage) + gamma(8192 f32) -> ~107 KB.
            x_ub = T.alloc_shared((tile_k,), "bfloat16")
            r_ub = T.alloc_shared((tile_k,), "bfloat16")
            os_ub = T.alloc_shared((tile_k,), "bfloat16")
            w_ub = T.alloc_shared((k_max,), "float32")
            v_ub = T.alloc_shared((tile_k,), "float32")
            q_ub = T.alloc_shared((tile_k,), "uint8")
            s_ub = T.alloc_shared((s_tile_words,), "uint32")
            acc_ub = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({x_ub: stages, r_ub: stages, os_ub: stages, q_ub: stages, s_ub: stages, v_ub: 1})

            # Preload gamma (1 + weight) full 256-chunks once per core; any <256 tail is handled in the general path.
            w_full = k // CHUNK
            for wb in T.serial(w_full):
                w_off = wb * CHUNK
                w_u = T.cast(wb, "int32") * CHUNK
                T.copy(gamma[w_off : w_off + CHUNK], w_ub[w_u : w_u + CHUNK])
            w_tail_base = w_full * CHUNK

            k_rem1024 = k - (k // 1024) * 1024
            if k <= tile_k and k_rem1024 == 0 and add_residual != 0:
                # Fast path for k <= 4096, k % 1024 == 0, add_residual != 0.
                n_groups = k // GROUP
                for step in T.Pipelined(T.ceildiv(rows, cores), num_stages=stages):
                    row = step * cores + core
                    if row < rows:
                        row_x = row * ldx
                        row_o = row * k
                        for db in T.serial(k // 1024):
                            d_gm = row_x + db * 1024
                            d_ub = T.cast(db, "int32") * 1024
                            T.copy(x[d_gm : d_gm + 1024], x_ub[d_ub : d_ub + 1024])
                            T.copy(res[d_gm : d_gm + 1024], r_ub[d_ub : d_ub + 1024])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            m8 = T.simd.pset(8, "PAT_ALL")
                            m_vl1 = T.simd.pset(32, "PAT_VL1")
                            v_one = T.simd.vdup(1.0, "float32")
                            v_eps = T.simd.vdup(eps, "float32")
                            v_invk = T.simd.vdup(inv_k, "float32")
                            vzero_u = T.simd.vdup(0, "uint32")
                            v_0xff = T.simd.vdup(0xFF, "uint32")
                            v_0x7fffff = T.simd.vdup(0x7FFFFF, "uint32")
                            v_0x600000 = T.simd.vdup(0x600000, "int32")
                            v_255i = T.simd.vdup(255, "int32")
                            v_255u = T.simd.vdup(255, "uint32")
                            v_254u = T.simd.vdup(254, "uint32")
                            v_253u = T.simd.vdup(253, "uint32")
                            v_05f = T.simd.vdup(0.5, "float32")
                            v_025f = T.simd.vdup(0.25, "float32")
                            v_448 = T.simd.vdup(448.0, "float32")
                            v_n448 = T.simd.vdup(-448.0, "float32")
                            v_0101 = T.simd.vdup(0x01010101, "uint32")
                            acc = T.simd.alloc_local((4,), "float32")
                            acc[0] = T.simd.vdup(0.0, "float32")
                            acc[1] = T.simd.vdup(0.0, "float32")
                            acc[2] = T.simd.vdup(0.0, "float32")
                            acc[3] = T.simd.vdup(0.0, "float32")
                            n_c = T.cast(k // CHUNK, "int32")
                            for c in T.serial(n_c):
                                c_off = c * CHUNK
                                x0 = _load_bf16_f32(x_ub, c_off, m16)
                                x1 = _load_bf16_f32(x_ub, c_off + 64, m16)
                                x2 = _load_bf16_f32(x_ub, c_off + 128, m16)
                                x3 = _load_bf16_f32(x_ub, c_off + 192, m16)
                                r0 = _load_bf16_f32(r_ub, c_off, m16)
                                r1 = _load_bf16_f32(r_ub, c_off + 64, m16)
                                r2 = _load_bf16_f32(r_ub, c_off + 128, m16)
                                r3 = _load_bf16_f32(r_ub, c_off + 192, m16)
                                v0 = T.simd.vadd(x0, r0, m32)
                                v1 = T.simd.vadd(x1, r1, m32)
                                v2 = T.simd.vadd(x2, r2, m32)
                                v3 = T.simd.vadd(x3, r3, m32)
                                T.simd.vsts(os_ub[c_off], T.simd.vcvt(v0, "bfloat16", round="ROUND_R"),
                                            m16, dist="PK_B32")
                                T.simd.vsts(os_ub[c_off + 64], T.simd.vcvt(v1, "bfloat16", round="ROUND_R"),
                                            m16, dist="PK_B32")
                                T.simd.vsts(os_ub[c_off + 128], T.simd.vcvt(v2, "bfloat16", round="ROUND_R"),
                                            m16, dist="PK_B32")
                                T.simd.vsts(os_ub[c_off + 192], T.simd.vcvt(v3, "bfloat16", round="ROUND_R"),
                                            m16, dist="PK_B32")
                                T.simd.vsts(v_ub[c_off], v0, m32, dist="NORM_B32")
                                T.simd.vsts(v_ub[c_off + 64], v1, m32, dist="NORM_B32")
                                T.simd.vsts(v_ub[c_off + 128], v2, m32, dist="NORM_B32")
                                T.simd.vsts(v_ub[c_off + 192], v3, m32, dist="NORM_B32")
                                acc[0] = T.simd.vadd(acc[0], T.simd.vmul(v0, v0, m32), m32)
                                acc[1] = T.simd.vadd(acc[1], T.simd.vmul(v1, v1, m32), m32)
                                acc[2] = T.simd.vadd(acc[2], T.simd.vmul(v2, v2, m32), m32)
                                acc[3] = T.simd.vadd(acc[3], T.simd.vmul(v3, v3, m32), m32)
                            inv_rms = _rms_inv_denom(acc, m32, v_invk, v_eps, v_one)
                            for g in T.serial(n_c):
                                g_base = g * CHUNK
                                a0 = T.simd.vld(v_ub[g_base])
                                a1 = T.simd.vld(v_ub[g_base + 64])
                                a2 = T.simd.vld(v_ub[g_base + 128])
                                a3 = T.simd.vld(v_ub[g_base + 192])
                                w0 = T.simd.vld(w_ub[g_base])
                                w1 = T.simd.vld(w_ub[g_base + 64])
                                w2 = T.simd.vld(w_ub[g_base + 128])
                                w3 = T.simd.vld(w_ub[g_base + 192])
                                ra0 = _norm_bf16_f32(a0, inv_rms, w0, m32, m16)
                                ra1 = _norm_bf16_f32(a1, inv_rms, w1, m32, m16)
                                rb0 = _norm_bf16_f32(a2, inv_rms, w2, m32, m16)
                                rb1 = _norm_bf16_f32(a3, inv_rms, w3, m32, m16)
                                # Group A: bind SSA values inside PrimFunc to avoid expression duplication.
                                amax_a = _group_amax(ra0, ra1, m32)
                                exp_a_u = T.simd.vand(T.simd.vshrs(amax_a, 23, m32), v_0xff, m32)
                                exp_a_i = T.reinterpret("int32x64", exp_a_u)
                                mant_a_i = T.reinterpret("int32x64", T.simd.vand(amax_a, v_0x7fffff, m32))
                                b0_a = T.simd.vadds(exp_a_i, -8, m32)
                                ea = T.reinterpret("uint32x64", T.simd.vsel(
                                    v_255i,
                                    T.simd.vmaxs(T.simd.vmins(T.simd.vsel(
                                        T.simd.vadds(b0_a, 1, m32), b0_a,
                                        T.simd.vcmp(mant_a_i, v_0x600000, m32, "gt")), 254, m32), 0, m32),
                                    T.simd.vcmp(exp_a_i, v_255i, m32, "eq")))
                                inv_a = T.reinterpret("float32x64", T.simd.vshls(
                                    T.simd.vsub(v_254u, T.simd.vmin(ea, v_253u, m32), m32), 23, m32))
                                post_a1 = T.simd.vsel(v_05f, v_one, T.simd.vcmp(ea, v_254u, m32, "eq"))
                                post_a = T.simd.vsel(v_025f, post_a1, T.simd.vcmp(ea, v_255u, m32, "eq"))
                                qva0 = T.simd.vmul(T.simd.vmul(ra0, inv_a, m32), post_a, m32)
                                s0 = T.simd.vsel(qva0, T.simd.vmax(T.simd.vmin(qva0, v_448, m32), v_n448, m32),
                                                 T.simd.vcmp(qva0, qva0, m32, "ne"))
                                qva1 = T.simd.vmul(T.simd.vmul(ra1, inv_a, m32), post_a, m32)
                                s1 = T.simd.vsel(qva1, T.simd.vmax(T.simd.vmin(qva1, v_448, m32), v_n448, m32),
                                                 T.simd.vcmp(qva1, qva1, m32, "ne"))
                                # Group B
                                amax_b = _group_amax(rb0, rb1, m32)
                                exp_b_u = T.simd.vand(T.simd.vshrs(amax_b, 23, m32), v_0xff, m32)
                                exp_b_i = T.reinterpret("int32x64", exp_b_u)
                                mant_b_i = T.reinterpret("int32x64", T.simd.vand(amax_b, v_0x7fffff, m32))
                                b0_b = T.simd.vadds(exp_b_i, -8, m32)
                                eb = T.reinterpret("uint32x64", T.simd.vsel(
                                    v_255i,
                                    T.simd.vmaxs(T.simd.vmins(T.simd.vsel(
                                        T.simd.vadds(b0_b, 1, m32), b0_b,
                                        T.simd.vcmp(mant_b_i, v_0x600000, m32, "gt")), 254, m32), 0, m32),
                                    T.simd.vcmp(exp_b_i, v_255i, m32, "eq")))
                                inv_b = T.reinterpret("float32x64", T.simd.vshls(
                                    T.simd.vsub(v_254u, T.simd.vmin(eb, v_253u, m32), m32), 23, m32))
                                post_b1 = T.simd.vsel(v_05f, v_one, T.simd.vcmp(eb, v_254u, m32, "eq"))
                                post_b = T.simd.vsel(v_025f, post_b1, T.simd.vcmp(eb, v_255u, m32, "eq"))
                                qvb0 = T.simd.vmul(T.simd.vmul(rb0, inv_b, m32), post_b, m32)
                                s2 = T.simd.vsel(qvb0, T.simd.vmax(T.simd.vmin(qvb0, v_448, m32), v_n448, m32),
                                                 T.simd.vcmp(qvb0, qvb0, m32, "ne"))
                                qvb1 = T.simd.vmul(T.simd.vmul(rb1, inv_b, m32), post_b, m32)
                                s3 = T.simd.vsel(qvb1, T.simd.vmax(T.simd.vmin(qvb1, v_448, m32), v_n448, m32),
                                                 T.simd.vcmp(qvb1, qvb1, m32, "ne"))
                                q_bytes = _pack_groups_bytes(s0, s1, s2, s3, m32, m8)
                                T.simd.vscatter(T.simd.vmul(ea, v_0101, m32), s_ub[g * 2], vzero_u, m_vl1)
                                T.simd.vscatter(T.simd.vmul(eb, v_0101, m32), s_ub[g * 2 + 1], vzero_u, m_vl1)
                                T.simd.vsts(q_ub[g_base], q_bytes, m8, dist="NORM_B8")
                        for ob in T.serial(k // 1024):
                            o_gm = row_o + ob * 1024
                            o_ub = T.cast(ob, "int32") * 1024
                            T.copy(q_ub[o_ub : o_ub + 1024], q[o_gm : o_gm + 1024])
                            T.copy(os_ub[o_ub : o_ub + 1024], out_s[o_gm : o_gm + 1024])
                            s_gm_w = row * n_groups + ob * 8
                            s_ub_w = T.cast(ob, "int32") * 8
                            T.copy(s_ub[s_ub_w : s_ub_w + 8], s[s_gm_w : s_gm_w + 8])
            else:
                # General path: handles any k % 32 == 0 up to MAX_K (including 4096 < k <= 8192 and add_residual == 0).
                if w_tail_base < k:
                    with T.SimdVF():
                        wz_m32 = T.simd.pset(32, "PAT_ALL")
                        wz_v = T.simd.vdup(0.0, "float32")
                        w_ub_base = T.cast(w_tail_base, "int32")
                        for z in range(CHUNK // 64):
                            T.simd.vsts(w_ub[w_ub_base + z * 64], wz_v, wz_m32, dist="NORM_B32")
                    for ws in T.serial(T.ceildiv(k - w_tail_base, 32)):
                        wg_off = w_tail_base + ws * 32
                        wg_u = T.cast(wg_off, "int32")
                        T.copy(gamma[wg_off : wg_off + 32], w_ub[wg_u : wg_u + 32])
                n_groups = T.ceildiv(k, GROUP)
                n_tiles = T.ceildiv(k, tile_k)
                for step in T.Pipelined(T.ceildiv(rows, cores), num_stages=1):
                    row = step * cores + core
                    if row < rows:
                        x_gm = row * ldx
                        o_gm = row * k
                        s_gm_row = row * n_groups
                        # Pass 1: tile over k, compute sum(v*v), store bf16(v) to out_s, finalize inv_rms in acc_ub.
                        with T.SimdVF():
                            z_m32 = T.simd.pset(32, "PAT_ALL")
                            T.simd.vsts(acc_ub[0], T.simd.vdup(0.0, "float32"), z_m32, dist="NORM_B32")
                        for ti in T.serial(n_tiles):
                            t_off = ti * tile_k
                            tile_len = T.min(tile_k, k - t_off)
                            t_full = tile_len // CHUNK
                            t_tail_base = t_full * CHUNK
                            n_ct = T.cast(T.ceildiv(tile_len, CHUNK), "int32")
                            for b in T.serial(t_full):
                                b_gm = x_gm + t_off + b * CHUNK
                                b_ub = T.cast(b, "int32") * CHUNK
                                T.copy(x[b_gm : b_gm + CHUNK], x_ub[b_ub : b_ub + CHUNK])
                                if add_residual != 0:
                                    T.copy(res[b_gm : b_gm + CHUNK], r_ub[b_ub : b_ub + CHUNK])
                            if t_tail_base < tile_len:
                                with T.SimdVF():
                                    tz16 = T.simd.pset(16, "PAT_ALL")
                                    tzv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                    z_base = T.cast(t_tail_base, "int32")
                                    for zb in range(CHUNK // 64):
                                        T.simd.vsts(x_ub[z_base + zb * 64], tzv, tz16, dist="PK_B32")
                                        if add_residual != 0:
                                            T.simd.vsts(r_ub[z_base + zb * 64], tzv, tz16, dist="PK_B32")
                                for sub in T.serial(T.ceildiv(tile_len - t_tail_base, 32)):
                                    sub_off = t_tail_base + sub * 32
                                    sub_ub = T.cast(sub_off, "int32")
                                    T.copy(x[x_gm + t_off + sub_off : x_gm + t_off + sub_off + 32],
                                           x_ub[sub_ub : sub_ub + 32])
                                    if add_residual != 0:
                                        T.copy(res[x_gm + t_off + sub_off : x_gm + t_off + sub_off + 32],
                                               r_ub[sub_ub : sub_ub + 32])
                            with T.SimdVF():
                                m32 = T.simd.pset(32, "PAT_ALL")
                                m16 = T.simd.pset(16, "PAT_ALL")
                                v_one = T.simd.vdup(1.0, "float32")
                                v_eps = T.simd.vdup(eps, "float32")
                                v_invk = T.simd.vdup(inv_k, "float32")
                                acc_t = T.simd.alloc_local((4,), "float32")
                                acc_t[0] = T.simd.vdup(0.0, "float32")
                                acc_t[1] = T.simd.vdup(0.0, "float32")
                                acc_t[2] = T.simd.vdup(0.0, "float32")
                                acc_t[3] = T.simd.vdup(0.0, "float32")
                                if add_residual != 0:
                                    for ct in T.serial(n_ct):
                                        ct_off = ct * CHUNK
                                        xt0 = _load_bf16_f32(x_ub, ct_off, m16)
                                        xt1 = _load_bf16_f32(x_ub, ct_off + 64, m16)
                                        xt2 = _load_bf16_f32(x_ub, ct_off + 128, m16)
                                        xt3 = _load_bf16_f32(x_ub, ct_off + 192, m16)
                                        rt0 = _load_bf16_f32(r_ub, ct_off, m16)
                                        rt1 = _load_bf16_f32(r_ub, ct_off + 64, m16)
                                        rt2 = _load_bf16_f32(r_ub, ct_off + 128, m16)
                                        rt3 = _load_bf16_f32(r_ub, ct_off + 192, m16)
                                        vt0 = T.simd.vadd(xt0, rt0, m32)
                                        vt1 = T.simd.vadd(xt1, rt1, m32)
                                        vt2 = T.simd.vadd(xt2, rt2, m32)
                                        vt3 = T.simd.vadd(xt3, rt3, m32)
                                        T.simd.vsts(os_ub[ct_off], T.simd.vcvt(vt0, "bfloat16", round="ROUND_R"),
                                                    m16, dist="PK_B32")
                                        T.simd.vsts(os_ub[ct_off + 64], T.simd.vcvt(vt1, "bfloat16", round="ROUND_R"),
                                                    m16, dist="PK_B32")
                                        T.simd.vsts(os_ub[ct_off + 128], T.simd.vcvt(vt2, "bfloat16", round="ROUND_R"),
                                                    m16, dist="PK_B32")
                                        T.simd.vsts(os_ub[ct_off + 192], T.simd.vcvt(vt3, "bfloat16", round="ROUND_R"),
                                                    m16, dist="PK_B32")
                                        acc_t[0] = T.simd.vadd(acc_t[0], T.simd.vmul(vt0, vt0, m32), m32)
                                        acc_t[1] = T.simd.vadd(acc_t[1], T.simd.vmul(vt1, vt1, m32), m32)
                                        acc_t[2] = T.simd.vadd(acc_t[2], T.simd.vmul(vt2, vt2, m32), m32)
                                        acc_t[3] = T.simd.vadd(acc_t[3], T.simd.vmul(vt3, vt3, m32), m32)
                                else:
                                    for ct in T.serial(n_ct):
                                        ct_off = ct * CHUNK
                                        xt0 = _load_bf16_f32(x_ub, ct_off, m16)
                                        xt1 = _load_bf16_f32(x_ub, ct_off + 64, m16)
                                        xt2 = _load_bf16_f32(x_ub, ct_off + 128, m16)
                                        xt3 = _load_bf16_f32(x_ub, ct_off + 192, m16)
                                        T.simd.vsts(os_ub[ct_off], T.simd.vcvt(xt0, "bfloat16", round="ROUND_R"),
                                                    m16, dist="PK_B32")
                                        T.simd.vsts(os_ub[ct_off + 64], T.simd.vcvt(xt1, "bfloat16", round="ROUND_R"),
                                                    m16, dist="PK_B32")
                                        T.simd.vsts(os_ub[ct_off + 128], T.simd.vcvt(xt2, "bfloat16", round="ROUND_R"),
                                                    m16, dist="PK_B32")
                                        T.simd.vsts(os_ub[ct_off + 192], T.simd.vcvt(xt3, "bfloat16", round="ROUND_R"),
                                                    m16, dist="PK_B32")
                                        acc_t[0] = T.simd.vadd(acc_t[0], T.simd.vmul(xt0, xt0, m32), m32)
                                        acc_t[1] = T.simd.vadd(acc_t[1], T.simd.vmul(xt1, xt1, m32), m32)
                                        acc_t[2] = T.simd.vadd(acc_t[2], T.simd.vmul(xt2, xt2, m32), m32)
                                        acc_t[3] = T.simd.vadd(acc_t[3], T.simd.vmul(xt3, xt3, m32), m32)
                                sm01 = T.simd.vadd(acc_t[0], acc_t[1], m32)
                                sm23 = T.simd.vadd(acc_t[2], acc_t[3], m32)
                                smsum = T.simd.vadd(sm01, sm23, m32)
                                tile_sum = T.simd.vdupv(T.simd.vcadd(smsum, m32), m32)
                                prev_sum = T.simd.vld(acc_ub[0])
                                tot_sum = T.simd.vadd(prev_sum, tile_sum, m32)
                                if ti + 1 == n_tiles:
                                    T.simd.vsts(acc_ub[0], _rms_inv_denom_from_sum(tot_sum, m32, v_invk, v_eps, v_one),
                                                m32, dist="NORM_B32")
                                else:
                                    T.simd.vsts(acc_ub[0], tot_sum, m32, dist="NORM_B32")
                            for b in T.serial(t_full):
                                b_gm = o_gm + t_off + b * CHUNK
                                b_ub = T.cast(b, "int32") * CHUNK
                                T.copy(os_ub[b_ub : b_ub + CHUNK], out_s[b_gm : b_gm + CHUNK])
                            if t_tail_base < tile_len:
                                for ob in T.serial(T.ceildiv(tile_len - t_tail_base, 32)):
                                    oo = t_tail_base + ob * 32
                                    oo_ub = T.cast(oo, "int32")
                                    T.copy(os_ub[oo_ub : oo_ub + 32], out_s[o_gm + t_off + oo : o_gm + t_off + oo + 32])

                        # Pass 2: normalize and quantize each tile using inv_rms in acc_ub.
                        for ti in T.serial(n_tiles):
                            t_off = ti * tile_k
                            tile_len = T.min(tile_k, k - t_off)
                            t_full = tile_len // CHUNK
                            t_tail_base = t_full * CHUNK
                            n_ct = T.cast(T.ceildiv(tile_len, CHUNK), "int32")
                            w_base = T.cast(t_off, "int32")
                            tile_groups = T.ceildiv(tile_len, GROUP)
                            s_tile_gm = s_gm_row + ti * s_tile_words
                            if n_tiles > 1:
                                for b in T.serial(t_full):
                                    b_gm = x_gm + t_off + b * CHUNK
                                    b_ub = T.cast(b, "int32") * CHUNK
                                    T.copy(x[b_gm : b_gm + CHUNK], x_ub[b_ub : b_ub + CHUNK])
                                    if add_residual != 0:
                                        T.copy(res[b_gm : b_gm + CHUNK], r_ub[b_ub : b_ub + CHUNK])
                                if t_tail_base < tile_len:
                                    with T.SimdVF():
                                        tz16 = T.simd.pset(16, "PAT_ALL")
                                        tzv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                        z_base = T.cast(t_tail_base, "int32")
                                        for zb in range(CHUNK // 64):
                                            T.simd.vsts(x_ub[z_base + zb * 64], tzv, tz16, dist="PK_B32")
                                            if add_residual != 0:
                                                T.simd.vsts(r_ub[z_base + zb * 64], tzv, tz16, dist="PK_B32")
                                    for sub in T.serial(T.ceildiv(tile_len - t_tail_base, 32)):
                                        sub_off = t_tail_base + sub * 32
                                        sub_ub = T.cast(sub_off, "int32")
                                        T.copy(x[x_gm + t_off + sub_off : x_gm + t_off + sub_off + 32],
                                               x_ub[sub_ub : sub_ub + 32])
                                        if add_residual != 0:
                                            T.copy(res[x_gm + t_off + sub_off : x_gm + t_off + sub_off + 32],
                                                   r_ub[sub_ub : sub_ub + 32])
                            with T.SimdVF():
                                m32 = T.simd.pset(32, "PAT_ALL")
                                m16 = T.simd.pset(16, "PAT_ALL")
                                m8 = T.simd.pset(8, "PAT_ALL")
                                m_vl1 = T.simd.pset(32, "PAT_VL1")
                                vzero_u = T.simd.vdup(0, "uint32")
                                v_one_t = T.simd.vdup(1.0, "float32")
                                v_0xff_t = T.simd.vdup(0xFF, "uint32")
                                v_0x7fffff_t = T.simd.vdup(0x7FFFFF, "uint32")
                                v_0x600000_t = T.simd.vdup(0x600000, "int32")
                                v_255i_t = T.simd.vdup(255, "int32")
                                v_255u_t = T.simd.vdup(255, "uint32")
                                v_254u_t = T.simd.vdup(254, "uint32")
                                v_253u_t = T.simd.vdup(253, "uint32")
                                v_05f_t = T.simd.vdup(0.5, "float32")
                                v_025f_t = T.simd.vdup(0.25, "float32")
                                v_448_t = T.simd.vdup(448.0, "float32")
                                v_n448_t = T.simd.vdup(-448.0, "float32")
                                v_0101_t = T.simd.vdup(0x01010101, "uint32")
                                inv_rms_t = T.simd.vld(acc_ub[0])
                                if add_residual != 0:
                                    for gt in T.serial(n_ct):
                                        gt_base = gt * CHUNK
                                        gx0 = _load_bf16_f32(x_ub, gt_base, m16)
                                        gx1 = _load_bf16_f32(x_ub, gt_base + 64, m16)
                                        gx2 = _load_bf16_f32(x_ub, gt_base + 128, m16)
                                        gx3 = _load_bf16_f32(x_ub, gt_base + 192, m16)
                                        gr0 = _load_bf16_f32(r_ub, gt_base, m16)
                                        gr1 = _load_bf16_f32(r_ub, gt_base + 64, m16)
                                        gr2 = _load_bf16_f32(r_ub, gt_base + 128, m16)
                                        gr3 = _load_bf16_f32(r_ub, gt_base + 192, m16)
                                        a0 = T.simd.vadd(gx0, gr0, m32)
                                        a1 = T.simd.vadd(gx1, gr1, m32)
                                        a2 = T.simd.vadd(gx2, gr2, m32)
                                        a3 = T.simd.vadd(gx3, gr3, m32)
                                        w0 = T.simd.vld(w_ub[w_base + gt_base])
                                        w1 = T.simd.vld(w_ub[w_base + gt_base + 64])
                                        w2 = T.simd.vld(w_ub[w_base + gt_base + 128])
                                        w3 = T.simd.vld(w_ub[w_base + gt_base + 192])
                                        ra0 = _norm_bf16_f32(a0, inv_rms_t, w0, m32, m16)
                                        ra1 = _norm_bf16_f32(a1, inv_rms_t, w1, m32, m16)
                                        rb0 = _norm_bf16_f32(a2, inv_rms_t, w2, m32, m16)
                                        rb1 = _norm_bf16_f32(a3, inv_rms_t, w3, m32, m16)
                                        amax_ar = _group_amax(ra0, ra1, m32)
                                        exp_ar_u = T.simd.vand(T.simd.vshrs(amax_ar, 23, m32), v_0xff_t, m32)
                                        exp_ar_i = T.reinterpret("int32x64", exp_ar_u)
                                        mant_ar_i = T.reinterpret("int32x64", T.simd.vand(amax_ar, v_0x7fffff_t, m32))
                                        b0_ar = T.simd.vadds(exp_ar_i, -8, m32)
                                        ear = T.reinterpret("uint32x64", T.simd.vsel(
                                            v_255i_t,
                                            T.simd.vmaxs(T.simd.vmins(T.simd.vsel(
                                                T.simd.vadds(b0_ar, 1, m32), b0_ar,
                                                T.simd.vcmp(mant_ar_i, v_0x600000_t, m32, "gt")),
                                                254, m32), 0, m32),
                                            T.simd.vcmp(exp_ar_i, v_255i_t, m32, "eq")))
                                        inv_ar = T.reinterpret("float32x64", T.simd.vshls(
                                            T.simd.vsub(v_254u_t, T.simd.vmin(ear, v_253u_t, m32), m32), 23, m32))
                                        post_ar1 = T.simd.vsel(v_05f_t, v_one_t, T.simd.vcmp(ear, v_254u_t, m32, "eq"))
                                        post_ar = T.simd.vsel(v_025f_t, post_ar1, T.simd.vcmp(ear, v_255u_t, m32, "eq"))
                                        qvar0 = T.simd.vmul(T.simd.vmul(ra0, inv_ar, m32), post_ar, m32)
                                        clamp_ar0 = T.simd.vmax(T.simd.vmin(qvar0, v_448_t, m32), v_n448_t, m32)
                                        sr0 = T.simd.vsel(qvar0, clamp_ar0, T.simd.vcmp(qvar0, qvar0, m32, "ne"))
                                        qvar1 = T.simd.vmul(T.simd.vmul(ra1, inv_ar, m32), post_ar, m32)
                                        clamp_ar1 = T.simd.vmax(T.simd.vmin(qvar1, v_448_t, m32), v_n448_t, m32)
                                        sr1 = T.simd.vsel(qvar1, clamp_ar1, T.simd.vcmp(qvar1, qvar1, m32, "ne"))
                                        amax_br = _group_amax(rb0, rb1, m32)
                                        exp_br_u = T.simd.vand(T.simd.vshrs(amax_br, 23, m32), v_0xff_t, m32)
                                        exp_br_i = T.reinterpret("int32x64", exp_br_u)
                                        mant_br_i = T.reinterpret("int32x64", T.simd.vand(amax_br, v_0x7fffff_t, m32))
                                        b0_br = T.simd.vadds(exp_br_i, -8, m32)
                                        ebr = T.reinterpret("uint32x64", T.simd.vsel(
                                            v_255i_t,
                                            T.simd.vmaxs(T.simd.vmins(T.simd.vsel(
                                                T.simd.vadds(b0_br, 1, m32), b0_br,
                                                T.simd.vcmp(mant_br_i, v_0x600000_t, m32, "gt")),
                                                254, m32), 0, m32),
                                            T.simd.vcmp(exp_br_i, v_255i_t, m32, "eq")))
                                        inv_br = T.reinterpret("float32x64", T.simd.vshls(
                                            T.simd.vsub(v_254u_t, T.simd.vmin(ebr, v_253u_t, m32), m32), 23, m32))
                                        post_br1 = T.simd.vsel(v_05f_t, v_one_t, T.simd.vcmp(ebr, v_254u_t, m32, "eq"))
                                        post_br = T.simd.vsel(v_025f_t, post_br1, T.simd.vcmp(ebr, v_255u_t, m32, "eq"))
                                        qvbr0 = T.simd.vmul(T.simd.vmul(rb0, inv_br, m32), post_br, m32)
                                        clamp_br0 = T.simd.vmax(T.simd.vmin(qvbr0, v_448_t, m32), v_n448_t, m32)
                                        sr2 = T.simd.vsel(qvbr0, clamp_br0, T.simd.vcmp(qvbr0, qvbr0, m32, "ne"))
                                        qvbr1 = T.simd.vmul(T.simd.vmul(rb1, inv_br, m32), post_br, m32)
                                        clamp_br1 = T.simd.vmax(T.simd.vmin(qvbr1, v_448_t, m32), v_n448_t, m32)
                                        sr3 = T.simd.vsel(qvbr1, clamp_br1, T.simd.vcmp(qvbr1, qvbr1, m32, "ne"))
                                        qbr = _pack_groups_bytes(sr0, sr1, sr2, sr3, m32, m8)
                                        T.simd.vscatter(T.simd.vmul(ear, v_0101_t, m32), s_ub[gt * 2], vzero_u, m_vl1)
                                        T.simd.vscatter(
                                            T.simd.vmul(ebr, v_0101_t, m32), s_ub[gt * 2 + 1], vzero_u, m_vl1
                                        )
                                        T.simd.vsts(q_ub[gt_base], qbr, m8, dist="NORM_B8")
                                else:
                                    for gt in T.serial(n_ct):
                                        gt_base = gt * CHUNK
                                        gx0 = _load_bf16_f32(x_ub, gt_base, m16)
                                        gx1 = _load_bf16_f32(x_ub, gt_base + 64, m16)
                                        gx2 = _load_bf16_f32(x_ub, gt_base + 128, m16)
                                        gx3 = _load_bf16_f32(x_ub, gt_base + 192, m16)
                                        w0 = T.simd.vld(w_ub[w_base + gt_base])
                                        w1 = T.simd.vld(w_ub[w_base + gt_base + 64])
                                        w2 = T.simd.vld(w_ub[w_base + gt_base + 128])
                                        w3 = T.simd.vld(w_ub[w_base + gt_base + 192])
                                        ra0 = _norm_bf16_f32(gx0, inv_rms_t, w0, m32, m16)
                                        ra1 = _norm_bf16_f32(gx1, inv_rms_t, w1, m32, m16)
                                        rb0 = _norm_bf16_f32(gx2, inv_rms_t, w2, m32, m16)
                                        rb1 = _norm_bf16_f32(gx3, inv_rms_t, w3, m32, m16)
                                        amax_an = _group_amax(ra0, ra1, m32)
                                        exp_an_u = T.simd.vand(T.simd.vshrs(amax_an, 23, m32), v_0xff_t, m32)
                                        exp_an_i = T.reinterpret("int32x64", exp_an_u)
                                        mant_an_i = T.reinterpret("int32x64", T.simd.vand(amax_an, v_0x7fffff_t, m32))
                                        b0_an = T.simd.vadds(exp_an_i, -8, m32)
                                        ean = T.reinterpret("uint32x64", T.simd.vsel(
                                            v_255i_t,
                                            T.simd.vmaxs(T.simd.vmins(T.simd.vsel(
                                                T.simd.vadds(b0_an, 1, m32), b0_an,
                                                T.simd.vcmp(mant_an_i, v_0x600000_t, m32, "gt")),
                                                254, m32), 0, m32),
                                            T.simd.vcmp(exp_an_i, v_255i_t, m32, "eq")))
                                        inv_an = T.reinterpret("float32x64", T.simd.vshls(
                                            T.simd.vsub(v_254u_t, T.simd.vmin(ean, v_253u_t, m32), m32), 23, m32))
                                        post_an1 = T.simd.vsel(v_05f_t, v_one_t, T.simd.vcmp(ean, v_254u_t, m32, "eq"))
                                        post_an = T.simd.vsel(v_025f_t, post_an1, T.simd.vcmp(ean, v_255u_t, m32, "eq"))
                                        qvan0 = T.simd.vmul(T.simd.vmul(ra0, inv_an, m32), post_an, m32)
                                        clamp_an0 = T.simd.vmax(T.simd.vmin(qvan0, v_448_t, m32), v_n448_t, m32)
                                        sn0 = T.simd.vsel(qvan0, clamp_an0, T.simd.vcmp(qvan0, qvan0, m32, "ne"))
                                        qvan1 = T.simd.vmul(T.simd.vmul(ra1, inv_an, m32), post_an, m32)
                                        clamp_an1 = T.simd.vmax(T.simd.vmin(qvan1, v_448_t, m32), v_n448_t, m32)
                                        sn1 = T.simd.vsel(qvan1, clamp_an1, T.simd.vcmp(qvan1, qvan1, m32, "ne"))
                                        amax_bn = _group_amax(rb0, rb1, m32)
                                        exp_bn_u = T.simd.vand(T.simd.vshrs(amax_bn, 23, m32), v_0xff_t, m32)
                                        exp_bn_i = T.reinterpret("int32x64", exp_bn_u)
                                        mant_bn_i = T.reinterpret("int32x64", T.simd.vand(amax_bn, v_0x7fffff_t, m32))
                                        b0_bn = T.simd.vadds(exp_bn_i, -8, m32)
                                        ebn = T.reinterpret("uint32x64", T.simd.vsel(
                                            v_255i_t,
                                            T.simd.vmaxs(T.simd.vmins(T.simd.vsel(
                                                T.simd.vadds(b0_bn, 1, m32), b0_bn,
                                                T.simd.vcmp(mant_bn_i, v_0x600000_t, m32, "gt")),
                                                254, m32), 0, m32),
                                            T.simd.vcmp(exp_bn_i, v_255i_t, m32, "eq")))
                                        inv_bn = T.reinterpret("float32x64", T.simd.vshls(
                                            T.simd.vsub(v_254u_t, T.simd.vmin(ebn, v_253u_t, m32), m32), 23, m32))
                                        post_bn1 = T.simd.vsel(v_05f_t, v_one_t, T.simd.vcmp(ebn, v_254u_t, m32, "eq"))
                                        post_bn = T.simd.vsel(v_025f_t, post_bn1, T.simd.vcmp(ebn, v_255u_t, m32, "eq"))
                                        qvbn0 = T.simd.vmul(T.simd.vmul(rb0, inv_bn, m32), post_bn, m32)
                                        clamp_bn0 = T.simd.vmax(T.simd.vmin(qvbn0, v_448_t, m32), v_n448_t, m32)
                                        sn2 = T.simd.vsel(qvbn0, clamp_bn0, T.simd.vcmp(qvbn0, qvbn0, m32, "ne"))
                                        qvbn1 = T.simd.vmul(T.simd.vmul(rb1, inv_bn, m32), post_bn, m32)
                                        clamp_bn1 = T.simd.vmax(T.simd.vmin(qvbn1, v_448_t, m32), v_n448_t, m32)
                                        sn3 = T.simd.vsel(qvbn1, clamp_bn1, T.simd.vcmp(qvbn1, qvbn1, m32, "ne"))
                                        qbn = _pack_groups_bytes(sn0, sn1, sn2, sn3, m32, m8)
                                        T.simd.vscatter(T.simd.vmul(ean, v_0101_t, m32), s_ub[gt * 2], vzero_u, m_vl1)
                                        T.simd.vscatter(
                                            T.simd.vmul(ebn, v_0101_t, m32), s_ub[gt * 2 + 1], vzero_u, m_vl1
                                        )
                                        T.simd.vsts(q_ub[gt_base], qbn, m8, dist="NORM_B8")
                            for b in T.serial(t_full):
                                b_gm = o_gm + t_off + b * CHUNK
                                b_ub = T.cast(b, "int32") * CHUNK
                                T.copy(q_ub[b_ub : b_ub + CHUNK], q[b_gm : b_gm + CHUNK])
                            if t_tail_base < tile_len:
                                for ob in T.serial(T.ceildiv(tile_len - t_tail_base, 32)):
                                    oo = t_tail_base + ob * 32
                                    oo_ub = T.cast(oo, "int32")
                                    T.copy(q_ub[oo_ub : oo_ub + 32], q[o_gm + t_off + oo : o_gm + t_off + oo + 32])
                            s_full = tile_groups // 8
                            for wb in T.serial(s_full):
                                w_gm = s_tile_gm + wb * 8
                                w_u = T.cast(wb, "int32") * 8
                                T.copy(s_ub[w_u : w_u + 8], s[w_gm : w_gm + 8])
                            if s_full * 8 < tile_groups:
                                for sw in T.serial(tile_groups - s_full * 8):
                                    sw_i = s_full * 8 + sw
                                    s[s_tile_gm + sw_i] = s_ub[T.cast(sw_i, "int32")]
    return main


def build_programs():
    yield "zc_rmsnorm_mx_quant", zc_rmsnorm_mx_quant()
