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

"""General fused MXFP8 QKV bias + partial rotate-half RoPE + BF16 split kernel.

The FP32 accumulator ``y`` is flat row-major ``[rows, 3 * num_heads * head_dim]``
(section 0 = Q, 1 = K, 2 = V, without bias).  The output ``o`` is packed
section-major ``[3, rows, num_heads, head_dim]`` in BF16, so Python's
``packed.view(3, rows, num_heads, head_dim).unbind(0)`` yields three contiguous
``(rows, num_heads, head_dim)`` BF16 tensors.  ``num_heads``, ``head_dim``,
``rot_half`` and ``rows`` are runtime scalars; ``bias`` (BF16) is read only when
``has_bias != 0``.  Head dimensions up to ``MAX_HEAD_DIM`` and section widths up
to ``MAX_SEC`` are staged in UB.
"""

import tilelang.ascend.language as T

# Round scalar FP32 products separately (no FMA contraction) to match PyTorch rope_qk_heads bit-for-bit.
COMPILE_OPTIONS = ("-ffp-contract=off",)
CORES = 64
MAX_HEAD_DIM = 512
MAX_SEC = 4096
RPT = 2
LANES = 64
VG = 256  # left/right guard (floats), >= max rot_half (MAX_HEAD_DIM // 2)
ROW_ELEMS = 3 * MAX_SEC
ACC_UB_FLOATS = VG + ROW_ELEMS + VG
BIAS_UB_BF16 = ROW_ELEMS + LANES
OUT_UB_BF16 = ROW_ELEMS + LANES
CS_UB_FLOATS = VG + RPT * (MAX_HEAD_DIM // 2) + VG


def _rope_value_vec(v_a, v_prev, v_next, c_ab, s_ab, m_a, m_b, m32):
    """Pure VReg RoPE select: m_a -> a*c - b*s, m_b -> b*c + a*s, else v_a (products before +/-)."""
    t_ac = T.simd.vmul(v_a, c_ab, m32)
    val_a = T.simd.vsub(t_ac, T.simd.vmul(v_next, s_ab, m32), m32)
    val_b = T.simd.vadd(t_ac, T.simd.vmul(v_prev, s_ab, m32), m32)
    picked_b = T.simd.vsel(val_b, v_a, m_b)
    return T.simd.vsel(val_a, picked_b, m_a)


def qkv_rope_split(cores=CORES, stages=2):
    """Build the general ``qkv_rope_split_bf16`` program (runtime shapes, UB caps ``MAX_HEAD_DIM``, ``MAX_SEC``)."""
    acc_n = ACC_UB_FLOATS
    b_n = BIAS_UB_BF16
    o_n = OUT_UB_BF16
    cs_n = CS_UB_FLOATS

    @T.prim_func
    def main(oh: T.handle, yh: T.handle, bh: T.handle, ch: T.handle, sh: T.handle,
             rows: T.int64, num_heads: T.int64, head_dim: T.int64, rot_half: T.int64, has_bias: T.int64):
        out = T.match_buffer(oh, (3 * rows * num_heads * head_dim,), "bfloat16")
        y = T.match_buffer(yh, (rows * 3 * num_heads * head_dim,), "float32")
        bias = T.match_buffer(bh, (3 * num_heads * head_dim,), "bfloat16")
        cos = T.match_buffer(ch, (rows * rot_half,), "float32")
        sin = T.match_buffer(sh, (rows * rot_half,), "float32")
        sec = num_heads * head_dim
        three_sec = 3 * sec
        plane = rows * sec
        nhead_vec = T.cast((head_dim + LANES - 1) // LANES, "int32")
        hd32 = T.cast(head_dim, "int32")
        sec32 = T.cast(sec, "int32")
        three_sec32 = T.cast(three_sec, "int32")
        rh32 = T.cast(rot_half, "int32")
        two_rh32 = T.cast(2 * rot_half, "int32")
        num_h32 = T.cast(num_heads, "int32")
        nhead_vec64 = hd32 // LANES
        sec_vec64 = sec32 // LANES
        qk_vec64 = 2 * sec_vec64

        with T.Kernel(cores) as core:
            bias_ub = T.alloc_shared((b_n,), "bfloat16")
            acc_ub = T.alloc_shared((acc_n,), "float32")
            out_ub = T.alloc_shared((o_n,), "bfloat16")
            cos_ub = T.alloc_shared((cs_n,), "float32")
            sin_ub = T.alloc_shared((cs_n,), "float32")
            T.annotate_buffer_versions({acc_ub: stages, out_ub: stages, cos_ub: stages, sin_ub: stages})

            if head_dim % 64 == 0 and rot_half % 8 == 0 and rot_half > 0 and RPT * three_sec <= ROW_ELEMS:
                if has_bias != 0:
                    T.copy(bias[0 : three_sec], bias_ub[0 : three_sec32])

                tiles = T.ceildiv(rows, RPT)

                for step in (T.Pipelined(T.ceildiv(tiles, cores), num_stages=stages)
                             if stages > 1 else T.serial(T.ceildiv(tiles, cores))):
                    tile = step * cores + core
                    if tile < tiles:
                        row0 = tile * RPT
                        cur_rows = T.min(RPT, rows - row0)
                        cur_rows32 = T.cast(cur_rows, "int32")
                        y_off = row0 * three_sec
                        y_len = cur_rows * three_sec
                        y_len32 = cur_rows32 * three_sec32
                        c_off = row0 * rot_half
                        c_len = cur_rows * rot_half
                        c_len32 = cur_rows32 * rh32
                        T.copy(y[y_off : y_off + y_len], acc_ub[VG : VG + y_len32])
                        T.copy(cos[c_off : c_off + c_len], cos_ub[VG : VG + c_len32])
                        T.copy(sin[c_off : c_off + c_len], sin_ub[VG : VG + c_len32])

                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")

                            if has_bias != 0:
                                for bi in T.serial(qk_vec64):
                                    bo = bi * LANES
                                    bv = T.simd.vcvt(
                                        T.simd.vld(bias_ub[bo], dist="UNPK_B16"),
                                        "float32", m16, part=0)
                                    av0 = T.simd.vld(acc_ub[VG + bo])
                                    av1 = T.simd.vld(acc_ub[VG + three_sec32 + bo])
                                    T.simd.vsts(acc_ub[VG + bo],
                                                T.simd.vadd(av0, bv, m32), m32, dist="NORM_B32")
                                    T.simd.vsts(acc_ub[VG + three_sec32 + bo],
                                                T.simd.vadd(av1, bv, m32), m32, dist="NORM_B32")
                                for vi in T.serial(sec_vec64):
                                    vo = 2 * sec32 + vi * LANES
                                    bv_v = T.simd.vcvt(
                                        T.simd.vld(bias_ub[vo], dist="UNPK_B16"),
                                        "float32", m16, part=0)
                                    av_v0 = T.simd.vld(acc_ub[VG + vo])
                                    av_v1 = T.simd.vld(acc_ub[VG + three_sec32 + vo])
                                    bv0 = T.simd.vcvt(T.simd.vadd(av_v0, bv_v, m32), "bfloat16", m16, round="ROUND_R")
                                    bv1 = T.simd.vcvt(T.simd.vadd(av_v1, bv_v, m32), "bfloat16", m16, round="ROUND_R")
                                    T.simd.vsts(out_ub[vo], bv0, m16, dist="PK_B32")
                                    T.simd.vsts(out_ub[three_sec32 + vo], bv1, m16, dist="PK_B32")
                            else:
                                for vi in T.serial(sec_vec64):
                                    vo = 2 * sec32 + vi * LANES
                                    av_v0 = T.simd.vld(acc_ub[VG + vo])
                                    av_v1 = T.simd.vld(acc_ub[VG + three_sec32 + vo])
                                    bv0 = T.simd.vcvt(av_v0, "bfloat16", m16, round="ROUND_R")
                                    bv1 = T.simd.vcvt(av_v1, "bfloat16", m16, round="ROUND_R")
                                    T.simd.vsts(out_ub[vo], bv0, m16, dist="PK_B32")
                                    T.simd.vsts(out_ub[three_sec32 + vo], bv1, m16, dist="PK_B32")

                            for pq in T.serial(nhead_vec64):
                                qlocal = pq * LANES
                                vi32 = T.simd.vci(qlocal, "int32")
                                m_aq = T.simd.vcmps(vi32, rh32, m32, op="lt")
                                m_bq = T.simd.pand(
                                    T.simd.vcmps(vi32, rh32, m32, op="ge"),
                                    T.simd.vcmps(vi32, two_rh32, m32, op="lt"),
                                    m32)
                                c_aq0 = T.simd.vld(cos_ub[VG + qlocal])
                                s_aq0 = T.simd.vld(sin_ub[VG + qlocal])
                                c_bq0 = T.simd.vld(cos_ub[VG + qlocal - rh32])
                                s_bq0 = T.simd.vld(sin_ub[VG + qlocal - rh32])
                                c_aq1 = T.simd.vld(cos_ub[VG + rh32 + qlocal])
                                s_aq1 = T.simd.vld(sin_ub[VG + rh32 + qlocal])
                                c_bq1 = T.simd.vld(cos_ub[VG + qlocal])
                                s_bq1 = T.simd.vld(sin_ub[VG + qlocal])
                                c_ab0 = T.simd.vsel(c_aq0, c_bq0, m_aq)
                                s_ab0 = T.simd.vsel(s_aq0, s_bq0, m_aq)
                                c_ab1 = T.simd.vsel(c_aq1, c_bq1, m_aq)
                                s_ab1 = T.simd.vsel(s_aq1, s_bq1, m_aq)
                                for h in T.serial(num_h32):
                                    q0 = h * hd32 + qlocal
                                    k0 = q0 + sec32
                                    q1 = q0 + three_sec32
                                    k1 = k0 + three_sec32
                                    va_q0 = T.simd.vld(acc_ub[VG + q0])
                                    va_k0 = T.simd.vld(acc_ub[VG + k0])
                                    va_q1 = T.simd.vld(acc_ub[VG + q1])
                                    va_k1 = T.simd.vld(acc_ub[VG + k1])
                                    vn_q0 = T.simd.vld(acc_ub[VG + q0 + rh32])
                                    vn_k0 = T.simd.vld(acc_ub[VG + k0 + rh32])
                                    vn_q1 = T.simd.vld(acc_ub[VG + q1 + rh32])
                                    vn_k1 = T.simd.vld(acc_ub[VG + k1 + rh32])
                                    vp_q0 = T.simd.vld(acc_ub[VG + q0 - rh32])
                                    vp_k0 = T.simd.vld(acc_ub[VG + k0 - rh32])
                                    vp_q1 = T.simd.vld(acc_ub[VG + q1 - rh32])
                                    vp_k1 = T.simd.vld(acc_ub[VG + k1 - rh32])
                                    tq0 = T.simd.vmul(va_q0, c_ab0, m32)
                                    tk0 = T.simd.vmul(va_k0, c_ab0, m32)
                                    tq1 = T.simd.vmul(va_q1, c_ab1, m32)
                                    tk1 = T.simd.vmul(va_k1, c_ab1, m32)
                                    vaq0 = T.simd.vsub(tq0, T.simd.vmul(vn_q0, s_ab0, m32), m32)
                                    vak0 = T.simd.vsub(tk0, T.simd.vmul(vn_k0, s_ab0, m32), m32)
                                    vaq1 = T.simd.vsub(tq1, T.simd.vmul(vn_q1, s_ab1, m32), m32)
                                    vak1 = T.simd.vsub(tk1, T.simd.vmul(vn_k1, s_ab1, m32), m32)
                                    vbq0 = T.simd.vadd(tq0, T.simd.vmul(vp_q0, s_ab0, m32), m32)
                                    vbk0 = T.simd.vadd(tk0, T.simd.vmul(vp_k0, s_ab0, m32), m32)
                                    vbq1 = T.simd.vadd(tq1, T.simd.vmul(vp_q1, s_ab1, m32), m32)
                                    vbk1 = T.simd.vadd(tk1, T.simd.vmul(vp_k1, s_ab1, m32), m32)
                                    rq0 = T.simd.vsel(vaq0, T.simd.vsel(vbq0, va_q0, m_bq), m_aq)
                                    rk0 = T.simd.vsel(vak0, T.simd.vsel(vbk0, va_k0, m_bq), m_aq)
                                    rq1 = T.simd.vsel(vaq1, T.simd.vsel(vbq1, va_q1, m_bq), m_aq)
                                    rk1 = T.simd.vsel(vak1, T.simd.vsel(vbk1, va_k1, m_bq), m_aq)
                                    bq0 = T.simd.vcvt(rq0, "bfloat16", m16, round="ROUND_R")
                                    bk0 = T.simd.vcvt(rk0, "bfloat16", m16, round="ROUND_R")
                                    bq1 = T.simd.vcvt(rq1, "bfloat16", m16, round="ROUND_R")
                                    bk1 = T.simd.vcvt(rk1, "bfloat16", m16, round="ROUND_R")
                                    T.simd.vsts(out_ub[q0], bq0, m16, dist="PK_B32")
                                    T.simd.vsts(out_ub[k0], bk0, m16, dist="PK_B32")
                                    T.simd.vsts(out_ub[q1], bq1, m16, dist="PK_B32")
                                    T.simd.vsts(out_ub[k1], bk1, m16, dist="PK_B32")

                        for r in T.serial(cur_rows):
                            for s in T.serial(3):
                                src0 = T.cast(r * three_sec + s * sec, "int32")
                                dst0 = s * plane + (row0 + r) * sec
                                T.copy(out_ub[src0 : src0 + sec32], out[dst0 : dst0 + sec])

            else:
                # General elementwise / per-section path for irregular head_dim or rot_half.
                total_sec_work = rows * 3
                nsec_vec = T.cast((sec + LANES - 1) // LANES, "int32")
                sec_scalar = sec
                for step in T.serial(T.ceildiv(total_sec_work, cores)):
                    wid = step * cores + core
                    if wid < total_sec_work:
                        row = wid // 3
                        s_idx = wid % 3
                        y_off = (row * 3 + s_idx) * sec
                        o_off = s_idx * plane + row * sec
                        c_off = row * rot_half
                        T.copy(y[y_off : y_off + sec], acc_ub[VG : VG + sec32])
                        if has_bias != 0:
                            b_off = s_idx * sec
                            T.copy(bias[b_off : b_off + sec], bias_ub[0 : sec32])
                            with T.SimdVF():
                                m32_b = T.simd.pset(32, "PAT_ALL")
                                m16_b = T.simd.pset(16, "PAT_ALL")
                                for bi in T.serial(nsec_vec):
                                    bv_off = bi * LANES
                                    by_v = T.simd.vld(acc_ub[VG + bv_off])
                                    bb_v = T.simd.vcvt(T.simd.vld(bias_ub[bv_off], dist="UNPK_B16"),
                                                       "float32", m16_b, part=0)
                                    T.simd.vsts(acc_ub[VG + bv_off], T.simd.vadd(by_v, bb_v, m32_b),
                                                m32_b, dist="NORM_B32")

                        if s_idx < 2 and rot_half > 0:
                            T.copy(cos[c_off : c_off + rot_half], cos_ub[VG : VG + rh32])
                            T.copy(sin[c_off : c_off + rot_half], sin_ub[VG : VG + rh32])
                            if head_dim % 8 == 0 and rot_half % 8 == 0:
                                with T.SimdVF():
                                    m32_s = T.simd.pset(32, "PAT_ALL")
                                    m16_s = T.simd.pset(16, "PAT_ALL")
                                    for hs in T.serial(num_h32):
                                        hs_base = hs * hd32
                                        for ps in T.serial(nhead_vec):
                                            slocal = ps * LANES
                                            soff = hs_base + slocal
                                            vi32_s = T.simd.vci(slocal, "int32")
                                            m_as = T.simd.vcmps(vi32_s, rh32, m32_s, op="lt")
                                            m_bs = T.simd.pand(T.simd.vcmps(vi32_s, rh32, m32_s, op="ge"),
                                                               T.simd.vcmps(vi32_s, two_rh32, m32_s, op="lt"), m32_s)
                                            v_as = T.simd.vld(acc_ub[VG + soff])
                                            v_ns = T.simd.vld(acc_ub[VG + soff + rh32])
                                            v_ps = T.simd.vld(acc_ub[VG + soff - rh32])
                                            c_as = T.simd.vld(cos_ub[VG + slocal])
                                            s_as = T.simd.vld(sin_ub[VG + slocal])
                                            c_bs = T.simd.vld(cos_ub[VG + slocal - rh32])
                                            s_bs = T.simd.vld(sin_ub[VG + slocal - rh32])
                                            c_abs = T.simd.vsel(c_as, c_bs, m_as)
                                            s_abs = T.simd.vsel(s_as, s_bs, m_as)
                                            res_s = _rope_value_vec(v_as, v_ps, v_ns, c_abs, s_abs,
                                                                    m_as, m_bs, m32_s)
                                            T.simd.vsts(out_ub[soff],
                                                        T.simd.vcvt(res_s, "bfloat16", m16_s, round="ROUND_R"),
                                                        m16_s, dist="PK_B32")
                            else:
                                # Two single-multiply passes into UB prevent CCE FMA contraction; SIMD vadd rounds once.
                                neg_z = T.reinterpret("float32", T.uint32(0x80000000))
                                for jpa in T.serial(sec_scalar):
                                    lja = jpa % head_dim
                                    if lja < rot_half:
                                        acc_ub[VG + MAX_SEC + jpa] = acc_ub[VG + jpa] * cos_ub[VG + lja]
                                        acc_ub[VG + 2 * MAX_SEC + jpa] = (
                                            (-acc_ub[VG + jpa + rot_half]) * sin_ub[VG + lja]
                                        )
                                    elif lja < 2 * rot_half:
                                        acc_ub[VG + MAX_SEC + jpa] = acc_ub[VG + jpa] * cos_ub[VG + lja - rot_half]
                                        acc_ub[VG + 2 * MAX_SEC + jpa] = (
                                            acc_ub[VG + jpa - rot_half] * sin_ub[VG + lja - rot_half]
                                        )
                                    else:
                                        acc_ub[VG + MAX_SEC + jpa] = acc_ub[VG + jpa]
                                        acc_ub[VG + 2 * MAX_SEC + jpa] = neg_z
                                with T.SimdVF():
                                    m32_c = T.simd.pset(32, "PAT_ALL")
                                    m16_c = T.simd.pset(16, "PAT_ALL")
                                    for pcs in T.serial(nsec_vec):
                                        rc_off = pcs * LANES
                                        pa_v = T.simd.vld(acc_ub[VG + MAX_SEC + rc_off])
                                        pb_v = T.simd.vld(acc_ub[VG + 2 * MAX_SEC + rc_off])
                                        rc_v = T.simd.vadd(pa_v, pb_v, m32_c)
                                        T.simd.vsts(out_ub[rc_off],
                                                    T.simd.vcvt(rc_v, "bfloat16", m16_c, round="ROUND_R"),
                                                    m16_c, dist="PK_B32")
                        else:
                            with T.SimdVF():
                                m16_v = T.simd.pset(16, "PAT_ALL")
                                for pvv in T.serial(nsec_vec):
                                    vv_off2 = pvv * LANES
                                    vv_val2 = T.simd.vld(acc_ub[VG + vv_off2])
                                    T.simd.vsts(out_ub[vv_off2],
                                                T.simd.vcvt(vv_val2, "bfloat16", m16_v, round="ROUND_R"),
                                                m16_v, dist="PK_B32")
                        T.copy(out_ub[0 : sec32], out[o_off : o_off + sec])

    return main


def build_programs():
    yield "qkv_rope_split_bf16", qkv_rope_split()
