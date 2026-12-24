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

"""TileLang fused BF16 SiLU + Q/K RMS scaling kernel for Gated DeltaNet prefill.

Input ``x`` holds ``rows`` BF16 rows of stride ``ldx`` elements laid out per row as
``[Q (hk*dk) | K (hk*dk) | V (hv*dv)]`` (``ldx >= 2*hk*dk + hv*dv``).

Outputs (BF16, contiguous, logical shapes ``(rows, hk, dk)``, ``(rows, hk, dk)``, ``(rows, hv, dv)``):
- Q/K: per head of ``dk`` elements, ``sf = bf16(silu(f32(x)))``, ``sq = bf16(sf*sf)``,
  ``rs = 1 / sqrt(sum(sq over dk) + 1e-6)``, ``out = bf16(sf * rs)`` (FP32 SFU ``vsqrt``/``vdiv``).
- V: ``out = bf16(silu(f32(x_v)))`` over all ``hv*dv`` columns independently of ``dv``.

Runtime parameters: ``rows >= 1``, ``hk >= 1``, ``hv >= 1`` (independent of ``hk``),
``dk >= 1``, ``dv >= 1``, ``ldx >= 2*hk*dk + hv*dv``. Flat 1-D buffers ``q``, ``k`` of
length ``rows*hk*dk`` and ``v`` of length ``rows*hv*dv``.
"""

import tilelang.ascend.language as T

CORES = 64
IN_CAP = 6144
QK_CAP = 2048
V_CAP = 2048


def _load_bf16_f32(buf, idx, m16):
    return T.simd.vcvt(T.simd.vld(buf[idx], dist="UNPK_B16"), "float32", m16, part=0)


def _rbf16(v, m16):
    b = T.simd.vcvt(v, "bfloat16", round="ROUND_R")
    return T.simd.vcvt(b, "float32", m16, part=0)


def _silu_f32(x, m32):
    nx = T.simd.vmuls(x, -1.0, m32)
    e = T.simd.vexp(nx, m32, precision="ftz_true")
    d = T.simd.vadd(T.simd.vdup(1.0, "float32"), e, m32)
    sig = T.simd.vdiv(T.simd.vdup(1.0, "float32"), d, m32, precision="ftz_true")
    return T.simd.vmul(x, sig, m32)


def _rstd_l2(tot, m32):
    return T.simd.vdiv(T.simd.vdup(1.0, "float32"),
                       T.simd.vsqrt(T.simd.vadd(tot, T.simd.vdup(1e-6, "float32"), m32), m32,
                                   precision="ftz_true"),
                       m32, precision="ftz_true")


def _silu_qk_head_bf16(x0, x1, m32, m16):
    s0 = _silu_f32(x0, m32)
    s1 = _silu_f32(x1, m32)
    sf0 = _rbf16(s0, m16)
    sf1 = _rbf16(s1, m16)
    bq0 = _rbf16(T.simd.vmul(sf0, sf0, m32), m16)
    bq1 = _rbf16(T.simd.vmul(sf1, sf1, m32), m16)
    ss = T.simd.vadd(bq0, bq1, m32)
    tot = T.simd.vdupv(T.simd.vcadd(ss, m32), m32)
    rs = _rstd_l2(tot, m32)
    return (T.simd.vcvt(T.simd.vmul(sf0, rs, m32), "bfloat16", round="ROUND_R"),
            T.simd.vcvt(T.simd.vmul(sf1, rs, m32), "bfloat16", round="ROUND_R"))


def gdn_silu_qkv_norm(cores=CORES, stages=3):
    """Fused BF16 SiLU + per-head Q/K RMS scaling for independent ``hk``, ``hv``, ``dk``, ``dv``."""

    @T.prim_func
    def main(qh: T.handle, kh: T.handle, vh: T.handle, xh: T.handle,
             rows: T.int64, hk_hv: T.int64, dk_dv: T.int64, ldx: T.int64):
        hk = hk_hv & T.int64(0xFFFFFFFF)
        hv = hk_hv >> T.int64(32)
        dk = dk_dv & T.int64(0xFFFFFFFF)
        dv = dk_dv >> T.int64(32)
        q = T.match_buffer(qh, (rows * hk * dk,), "bfloat16")
        k = T.match_buffer(kh, (rows * hk * dk,), "bfloat16")
        v = T.match_buffer(vh, (rows * hv * dv,), "bfloat16")
        x = T.match_buffer(xh, (rows * ldx,), "bfloat16")

        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((IN_CAP,), "bfloat16")
            q_ub = T.alloc_shared((QK_CAP + 64,), "bfloat16")
            k_ub = T.alloc_shared((QK_CAP + 64,), "bfloat16")
            v_ub = T.alloc_shared((V_CAP + 64,), "bfloat16")
            T.annotate_buffer_versions({
                x_ub: stages, q_ub: stages, k_ub: stages, v_ub: stages,
            })

            qk_cols_loc = T.alloc_local((1,), "int64")
            v_cols_loc = T.alloc_local((1,), "int64")
            flag_loc = T.alloc_local((1,), "int32")
            qk_cols_loc[0] = hk * dk
            v_cols_loc[0] = hv * dv
            qk_cols = qk_cols_loc[0]
            v_cols = v_cols_loc[0]
            flag_loc[0] = 0
            if dk == 128 and qk_cols == QK_CAP and v_cols == V_CAP:
                flag_loc[0] = 1

            # Exact UB-tile contiguous [Q|K|V] fast path (compile-time head loop count QK_CAP // 128).
            if flag_loc[0] == 1:
                for step in T.Pipelined(T.ceildiv(rows, cores), num_stages=stages):
                    row = step * cores + core
                    if row < rows:
                        xgm = row * ldx
                        T.copy(x[xgm:xgm + IN_CAP], x_ub[0:IN_CAP])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            for h in range(2 * (QK_CAP // 128)):
                                off = h * 128
                                x0 = _load_bf16_f32(x_ub, off, m16)
                                x1 = _load_bf16_f32(x_ub, off + 64, m16)
                                by0, by1 = _silu_qk_head_bf16(x0, x1, m32, m16)
                                if h < (QK_CAP // 128):
                                    T.simd.vsts(q_ub[off], by0, m16, dist="PK_B32")
                                    T.simd.vsts(q_ub[off + 64], by1, m16, dist="PK_B32")
                                else:
                                    ko = (h - (QK_CAP // 128)) * 128
                                    T.simd.vsts(k_ub[ko], by0, m16, dist="PK_B32")
                                    T.simd.vsts(k_ub[ko + 64], by1, m16, dist="PK_B32")
                            for vc in range(V_CAP // 64):
                                vo = vc * 64
                                vxv = _load_bf16_f32(x_ub, 2 * QK_CAP + vo, m16)
                                vbv = T.simd.vcvt(_silu_f32(vxv, m32), "bfloat16", round="ROUND_R")
                                T.simd.vsts(v_ub[vo], vbv, m16, dist="PK_B32")
                        qk_out_gm = row * QK_CAP
                        v_out_gm = row * V_CAP
                        T.copy(q_ub[0:QK_CAP], q[qk_out_gm:qk_out_gm + QK_CAP])
                        T.copy(k_ub[0:QK_CAP], k[qk_out_gm:qk_out_gm + QK_CAP])
                        T.copy(v_ub[0:V_CAP], v[v_out_gm:v_out_gm + V_CAP])
            else:
                # General tiled path for arbitrary (hk, hv, dk, dv) with dk % 32 == 0 and (hv*dv) % 32 == 0.
                h_per_blk_loc = T.alloc_local((1,), "int64")
                n_blks_loc = T.alloc_local((1,), "int64")
                n_vs_loc = T.alloc_local((1,), "int64")
                h_per_blk_loc[0] = T.max(T.int64(1), T.min(hk, T.int64(QK_CAP) // dk))
                n_blks_loc[0] = T.ceildiv(hk, h_per_blk_loc[0])
                n_vs_loc[0] = T.ceildiv(v_cols, V_CAP)
                h_per_blk = h_per_blk_loc[0]
                n_blks = n_blks_loc[0]
                n_vs = n_vs_loc[0]

                for step2 in T.Pipelined(T.ceildiv(rows, cores), num_stages=stages):
                    row2 = step2 * cores + core
                    if row2 < rows:
                        for hb in T.serial(n_blks):
                            h0 = hb * h_per_blk
                            cur_h = T.min(h_per_blk, hk - h0)
                            cols = cur_h * dk
                            qgm = row2 * ldx + h0 * dk
                            kgm = qgm + qk_cols
                            for cq in range(QK_CAP // 32):
                                cq_off = cq * 32
                                if cq_off + 32 <= cols:
                                    T.copy(x[qgm + cq_off:qgm + cq_off + 32],
                                           x_ub[cq_off:cq_off + 32])
                                    T.copy(x[kgm + cq_off:kgm + cq_off + 32],
                                           x_ub[QK_CAP + cq_off:QK_CAP + cq_off + 32])
                            with T.SimdVF():
                                m32b = T.simd.pset(32, "PAT_ALL")
                                m16b = T.simd.pset(16, "PAT_ALL")
                                zvb = T.simd.vdup(0.0, "float32", m32b)
                                vci_b = T.simd.vci(0, "float32")
                                m32_halfb = T.simd.vcmps(vci_b, 32.0, m32b, op="lt")
                                for hq2 in T.serial(cur_h):
                                    qhoff = hq2 * dk
                                    accq = T.simd.alloc_var("float32")
                                    accq = zvb
                                    for kcq in T.serial(dk // 64):
                                        qk0 = kcq * 64
                                        qxv = _load_bf16_f32(x_ub, qhoff + qk0, m16b)
                                        qsf = _rbf16(_silu_f32(qxv, m32b), m16b)
                                        qsq = _rbf16(T.simd.vmul(qsf, qsf, m32b), m16b)
                                        accq = T.simd.vadd(accq, qsq, m32b)
                                    if (dk % 64) != 0:
                                        qkt = (dk // 64) * 64
                                        qxvt = _load_bf16_f32(x_ub, qhoff + qkt, m16b)
                                        qsf_t = _rbf16(_silu_f32(qxvt, m32b), m16b)
                                        qsq_t = _rbf16(T.simd.vmul(qsf_t, qsf_t, m32b), m16b)
                                        accq = T.simd.vadd(accq, T.simd.vsel(qsq_t, zvb, m32_halfb), m32b)
                                    qtot = T.simd.vdupv(T.simd.vcadd(accq, m32b), m32b)
                                    qrs = _rstd_l2(qtot, m32b)
                                    for koq in T.serial(T.ceildiv(dk, 64)):
                                        qo0 = koq * 64
                                        qxo = _load_bf16_f32(x_ub, qhoff + qo0, m16b)
                                        qsfo = _rbf16(_silu_f32(qxo, m32b), m16b)
                                        qob = T.simd.vcvt(T.simd.vmul(qsfo, qrs, m32b),
                                                          "bfloat16", round="ROUND_R")
                                        T.simd.vsts(q_ub[qhoff + qo0], qob, m16b, dist="PK_B32")
                                for hk2 in T.serial(cur_h):
                                    khoff = hk2 * dk
                                    acck = T.simd.alloc_var("float32")
                                    acck = zvb
                                    for kck in T.serial(dk // 64):
                                        kk0 = kck * 64
                                        kxv = _load_bf16_f32(x_ub, QK_CAP + khoff + kk0, m16b)
                                        ksf = _rbf16(_silu_f32(kxv, m32b), m16b)
                                        ksq = _rbf16(T.simd.vmul(ksf, ksf, m32b), m16b)
                                        acck = T.simd.vadd(acck, ksq, m32b)
                                    if (dk % 64) != 0:
                                        kkt = (dk // 64) * 64
                                        kxvt = _load_bf16_f32(x_ub, QK_CAP + khoff + kkt, m16b)
                                        ksf_t = _rbf16(_silu_f32(kxvt, m32b), m16b)
                                        ksq_t = _rbf16(T.simd.vmul(ksf_t, ksf_t, m32b), m16b)
                                        acck = T.simd.vadd(acck, T.simd.vsel(ksq_t, zvb, m32_halfb), m32b)
                                    ktot = T.simd.vdupv(T.simd.vcadd(acck, m32b), m32b)
                                    krs = _rstd_l2(ktot, m32b)
                                    for kok in T.serial(T.ceildiv(dk, 64)):
                                        ko0 = kok * 64
                                        kxo = _load_bf16_f32(x_ub, QK_CAP + khoff + ko0, m16b)
                                        ksfo = _rbf16(_silu_f32(kxo, m32b), m16b)
                                        kob = T.simd.vcvt(T.simd.vmul(ksfo, krs, m32b),
                                                          "bfloat16", round="ROUND_R")
                                        T.simd.vsts(k_ub[khoff + ko0], kob, m16b, dist="PK_B32")
                            qout_gm2 = row2 * qk_cols + h0 * dk
                            for coq2 in range(QK_CAP // 32):
                                coq2_off = coq2 * 32
                                if coq2_off + 32 <= cols:
                                    T.copy(q_ub[coq2_off:coq2_off + 32],
                                           q[qout_gm2 + coq2_off:qout_gm2 + coq2_off + 32])
                                    T.copy(k_ub[coq2_off:coq2_off + 32],
                                           k[qout_gm2 + coq2_off:qout_gm2 + coq2_off + 32])
                        for vsv in T.serial(n_vs):
                            v_off = vsv * V_CAP
                            cnt_v = T.min(T.int64(V_CAP), v_cols - v_off)
                            vingm = row2 * ldx + 2 * qk_cols + v_off
                            voutgm = row2 * v_cols + v_off
                            for cv in range(V_CAP // 32):
                                cv_off = cv * 32
                                if cv_off + 32 <= cnt_v:
                                    T.copy(x[vingm + cv_off:vingm + cv_off + 32],
                                           x_ub[2 * QK_CAP + cv_off:2 * QK_CAP + cv_off + 32])
                            with T.SimdVF():
                                m32v = T.simd.pset(32, "PAT_ALL")
                                m16v = T.simd.pset(16, "PAT_ALL")
                                for vc2 in T.serial(T.ceildiv(cnt_v, 64)):
                                    vo2 = vc2 * 64
                                    vxv2 = _load_bf16_f32(x_ub, 2 * QK_CAP + vo2, m16v)
                                    vbv2 = T.simd.vcvt(_silu_f32(vxv2, m32v), "bfloat16", round="ROUND_R")
                                    T.simd.vsts(v_ub[vo2], vbv2, m16v, dist="PK_B32")
                            for cov2 in range(V_CAP // 32):
                                cov2_off = cov2 * 32
                                if cov2_off + 32 <= cnt_v:
                                    T.copy(v_ub[cov2_off:cov2_off + 32],
                                           v[voutgm + cov2_off:voutgm + cov2_off + 32])
    return main


def build_programs():
    yield "gdn_silu_qkv_norm", gdn_silu_qkv_norm()
