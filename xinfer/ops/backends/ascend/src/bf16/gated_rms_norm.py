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

"""TileLang BF16 gated RMSNorm epilogue kernel for Gated DeltaNet prefill.

Operation per head ``h in [0, hv)`` of each row ``r in [0, rows)`` (head width ``dv``):
``raw_h = raw[r, h, :]`` (contiguous), ``gate_h = z[r*ldz + h*dv : r*ldz + (h+1)*dv]``,
``w`` is a shared BF16 scale vector of length ``dv``:
``rstd = 1 / sqrt(sum(raw_f32^2) / dv + eps)``, ``nb = bf16(raw_f32 * rstd)``,
``wn = bf16(w * nb)``, ``out = bf16(wn * silu(gate_f32))``.

Runtime parameters: ``rows >= 1``, ``hv >= 1``, ``dv >= 1``, ``ldz >= hv * dv``,
``eps_bits`` and ``inv_dv_bits`` (IEEE-754 FP32 bit patterns in int64 scalars, ``inv_dv = 1/dv``).
Layouts: ``out`` and ``raw`` flat BF16 of length ``rows*hv*dv`` (logical ``[rows, hv, dv]``),
``z`` flat BF16 ``[rows, ldz]`` with ``hv*dv`` gate elements per row, ``w`` BF16 ``[dv]``.
"""

import tilelang.ascend.language as T

CORES = 64
NCAP = 2048
ROWS_PER_TILE = 2
SPAN = ROWS_PER_TILE * NCAP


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


def _gated_rmsnorm_head_bf16(raw0, raw1, z0, z1, w0, w1, eps_v, inv_dv_v, m32, m16):
    ss = T.simd.vadd(T.simd.vmul(raw0, raw0, m32), T.simd.vmul(raw1, raw1, m32), m32)
    tot = T.simd.vdupv(T.simd.vcadd(ss, m32), m32)
    denom = T.simd.vadd(T.simd.vmul(tot, inv_dv_v, m32), eps_v, m32)
    rstd = T.simd.vdiv(T.simd.vdup(1.0, "float32"),
                       T.simd.vsqrt(denom, m32, precision="ftz_true"), m32, precision="ftz_true")
    nbf0 = _rbf16(T.simd.vmul(raw0, rstd, m32), m16)
    nbf1 = _rbf16(T.simd.vmul(raw1, rstd, m32), m16)
    wn0 = _rbf16(T.simd.vmul(w0, nbf0, m32), m16)
    wn1 = _rbf16(T.simd.vmul(w1, nbf1, m32), m16)
    o0 = T.simd.vmul(wn0, _silu_f32(z0, m32), m32)
    o1 = T.simd.vmul(wn1, _silu_f32(z1, m32), m32)
    return (T.simd.vcvt(o0, "bfloat16", round="ROUND_R"),
            T.simd.vcvt(o1, "bfloat16", round="ROUND_R"))


def gdn_gated_rmsnorm(rows_per_tile=ROWS_PER_TILE, cores=CORES, stages=2):
    """Fused gated RMSNorm over strided ``z`` rows for general ``hv`` and ``dv`` (``dv % 32 == 0``)."""

    @T.prim_func
    def main(oh: T.handle, rawh: T.handle, zh: T.handle, wh: T.handle,
             rows: T.int64, hv_dv: T.int64, ldz: T.int64, eps_inv: T.int64):
        hv = hv_dv & T.int64(0xFFFFFFFF)
        dv = hv_dv >> T.int64(32)
        out = T.match_buffer(oh, (rows * hv * dv,), "bfloat16")
        raw = T.match_buffer(rawh, (rows * hv * dv,), "bfloat16")
        z = T.match_buffer(zh, (rows * ldz,), "bfloat16")
        w = T.match_buffer(wh, (dv,), "bfloat16")
        eps = T.reinterpret("float32", T.cast(eps_inv & T.int64(0xFFFFFFFF), "uint32"))
        inv_dv = T.reinterpret("float32", T.cast(eps_inv >> T.int64(32), "uint32"))

        with T.Kernel(cores) as core:
            w_ub = T.alloc_shared((NCAP,), "bfloat16")
            raw_ub = T.alloc_shared((SPAN,), "bfloat16")
            z_ub = T.alloc_shared((SPAN,), "bfloat16")
            out_ub = T.alloc_shared((SPAN,), "bfloat16")
            T.annotate_buffer_versions({raw_ub: stages, z_ub: stages, out_ub: stages})

            row_cols_loc = T.alloc_local((1,), "int64")
            flag_loc = T.alloc_local((1,), "int32")
            row_cols_loc[0] = hv * dv
            row_cols = row_cols_loc[0]
            flag_loc[0] = 0
            if dv == 128 and row_cols == NCAP:
                flag_loc[0] = 1

            # Exact-tile multi-row fast path with 2-head SFU/ALU overlap when row matches NCAP (2048) and dv == 128.
            if flag_loc[0] == 1:
                T.copy(w[0:128], w_ub[0:128])
                n_tiles = T.ceildiv(rows, rows_per_tile)
                for step in T.Pipelined(T.ceildiv(n_tiles, cores), num_stages=stages):
                    tid = step * cores + core
                    if tid < n_tiles:
                        row0 = tid * rows_per_tile
                        cur_t = T.cast(T.min(rows - row0, T.int64(rows_per_tile)), "int32")
                        in_base = row0 * NCAP
                        n_el = cur_t * NCAP
                        T.copy(raw[in_base:in_base + n_el], raw_ub[0:n_el])
                        for r in range(rows_per_tile):
                            if r < cur_t:
                                zgm = (row0 + r) * ldz
                                T.copy(z[zgm:zgm + NCAP], z_ub[r * NCAP:r * NCAP + NCAP])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            eps_v = T.simd.vdup(eps, "float32")
                            inv_dv_v = T.simd.vdup(inv_dv, "float32")
                            w0 = _load_bf16_f32(w_ub, 0, m16)
                            w1 = _load_bf16_f32(w_ub, 64, m16)
                            for r in T.serial(cur_t):
                                rb = r * NCAP
                                for hg in range(NCAP // 256):
                                    off_a = rb + hg * 256
                                    off_b = off_a + 128
                                    raw0a = _load_bf16_f32(raw_ub, off_a, m16)
                                    raw1a = _load_bf16_f32(raw_ub, off_a + 64, m16)
                                    raw0b = _load_bf16_f32(raw_ub, off_b, m16)
                                    raw1b = _load_bf16_f32(raw_ub, off_b + 64, m16)
                                    z0a = _load_bf16_f32(z_ub, off_a, m16)
                                    z1a = _load_bf16_f32(z_ub, off_a + 64, m16)
                                    z0b = _load_bf16_f32(z_ub, off_b, m16)
                                    z1b = _load_bf16_f32(z_ub, off_b + 64, m16)
                                    o0a, o1a = _gated_rmsnorm_head_bf16(
                                        raw0a, raw1a, z0a, z1a, w0, w1, eps_v, inv_dv_v, m32, m16)
                                    o0b, o1b = _gated_rmsnorm_head_bf16(
                                        raw0b, raw1b, z0b, z1b, w0, w1, eps_v, inv_dv_v, m32, m16)
                                    T.simd.vsts(out_ub[off_a], o0a, m16, dist="PK_B32")
                                    T.simd.vsts(out_ub[off_a + 64], o1a, m16, dist="PK_B32")
                                    T.simd.vsts(out_ub[off_b], o0b, m16, dist="PK_B32")
                                    T.simd.vsts(out_ub[off_b + 64], o1b, m16, dist="PK_B32")
                        T.copy(out_ub[0:n_el], out[in_base:in_base + n_el])
            else:
                for cw in range(NCAP // 32):
                    if cw * 32 < dv:
                        T.copy(w[cw * 32:cw * 32 + 32], w_ub[cw * 32:cw * 32 + 32])
                h_per_blk_loc = T.alloc_local((1,), "int64")
                n_blks_loc = T.alloc_local((1,), "int64")
                h_per_blk_loc[0] = T.max(T.int64(1), T.min(hv, T.int64(NCAP) // dv))
                n_blks_loc[0] = T.ceildiv(hv, h_per_blk_loc[0])
                h_per_blk = h_per_blk_loc[0]
                n_blks = n_blks_loc[0]

                for step2 in T.Pipelined(T.ceildiv(rows, cores), num_stages=stages):
                    row2 = step2 * cores + core
                    if row2 < rows:
                        for hb2 in T.serial(n_blks):
                            h02 = hb2 * h_per_blk
                            cur_h2 = T.min(h_per_blk, hv - h02)
                            cols2 = cur_h2 * dv
                            rgm2 = row2 * row_cols + h02 * dv
                            zgm2 = row2 * ldz + h02 * dv
                            for c4 in range(NCAP // 32):
                                c4_off = c4 * 32
                                if c4_off + 32 <= cols2:
                                    T.copy(raw[rgm2 + c4_off:rgm2 + c4_off + 32],
                                           raw_ub[c4_off:c4_off + 32])
                                    T.copy(z[zgm2 + c4_off:zgm2 + c4_off + 32],
                                           z_ub[c4_off:c4_off + 32])
                            with T.SimdVF():
                                m32g = T.simd.pset(32, "PAT_ALL")
                                m16g = T.simd.pset(16, "PAT_ALL")
                                eps_vg = T.simd.vdup(eps, "float32")
                                inv_dv_vg = T.simd.vdup(inv_dv, "float32")
                                zvg = T.simd.vdup(0.0, "float32", m32g)
                                vci_g = T.simd.vci(0, "float32")
                                m32_half = T.simd.vcmps(vci_g, 32.0, m32g, op="lt")
                                for hg in T.serial(cur_h2):
                                    hoff = hg * dv
                                    acc = T.simd.alloc_var("float32")
                                    acc = zvg
                                    for kc in T.serial(dv // 64):
                                        k0 = kc * 64
                                        rv = _load_bf16_f32(raw_ub, hoff + k0, m16g)
                                        acc = T.simd.vadd(acc, T.simd.vmul(rv, rv, m32g), m32g)
                                    if (dv % 64) != 0:
                                        ktail = (dv // 64) * 64
                                        rvt = _load_bf16_f32(raw_ub, hoff + ktail, m16g)
                                        sqt = T.simd.vsel(T.simd.vmul(rvt, rvt, m32g), zvg, m32_half)
                                        acc = T.simd.vadd(acc, sqt, m32g)
                                    totg = T.simd.vdupv(T.simd.vcadd(acc, m32g), m32g)
                                    deng = T.simd.vadd(T.simd.vmul(totg, inv_dv_vg, m32g), eps_vg, m32g)
                                    rstdg = T.simd.vdiv(T.simd.vdup(1.0, "float32"),
                                                        T.simd.vsqrt(deng, m32g, precision="ftz_true"),
                                                        m32g, precision="ftz_true")
                                    for kc2 in T.serial(T.ceildiv(dv, 64)):
                                        k02 = kc2 * 64
                                        rv2 = _load_bf16_f32(raw_ub, hoff + k02, m16g)
                                        zv2 = _load_bf16_f32(z_ub, hoff + k02, m16g)
                                        wv2 = _load_bf16_f32(w_ub, k02, m16g)
                                        nbf2 = _rbf16(T.simd.vmul(rv2, rstdg, m32g), m16g)
                                        wn2 = _rbf16(T.simd.vmul(wv2, nbf2, m32g), m16g)
                                        og2 = T.simd.vmul(wn2, _silu_f32(zv2, m32g), m32g)
                                        obg = T.simd.vcvt(og2, "bfloat16", round="ROUND_R")
                                        T.simd.vsts(out_ub[hoff + k02], obg, m16g, dist="PK_B32")
                            for c6 in range(NCAP // 32):
                                c6_off = c6 * 32
                                if c6_off + 32 <= cols2:
                                    T.copy(out_ub[c6_off:c6_off + 32],
                                           out[rgm2 + c6_off:rgm2 + c6_off + 32])
    return main


def build_programs():
    yield "gdn_gated_rmsnorm", gdn_gated_rmsnorm()
