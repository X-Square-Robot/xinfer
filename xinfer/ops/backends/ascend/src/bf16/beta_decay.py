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

"""TileLang BF16/FP32 Gated DeltaNet beta and log-decay kernel.

Operation: for each of ``rows`` rows of stride ``ldz`` BF16 elements in ``z``,
``b_j = z[r, b_off + j]`` and ``a_j = z[r, b_off + hv + j]`` for ``j in [0, hv)`` produce
``bo[r, j] = bf16(sigmoid(b_j))`` (BF16) and ``go[r, j] = pm[j] * softplus(a_j + dt[j])`` (FP32),
where ``dt`` (FP32 ``[hv]``) is ``dt_bias.float()`` and ``pm`` (FP32 ``[hv]``) is ``-exp(A_log.float())``.

Runtime parameters: ``rows >= 1``, ``hv >= 1``, ``b_off >= 0``, ``ldz >= b_off + 2 * hv``.
Layouts: flat 1-D buffers ``bo`` (``rows*hv`` BF16), ``go`` (``rows*hv`` FP32),
``z`` (``rows*ldz`` BF16), ``dt`` and ``pm`` (``hv`` FP32). Any positive head count and
any row count are computed on device without scenario-specific shape guards.
"""

import tilelang.ascend.language as T

CORES = 64


def _load_bf16_f32(buf, idx, m16):
    return T.simd.vcvt(T.simd.vld(buf[idx], dist="UNPK_B16"), "float32", m16, part=0)


def _softplus_f32(x, m32):
    ax = T.simd.vabs(x, m32)
    nax = T.simd.vmuls(ax, -1.0, m32)
    e = T.simd.vexp(nax, m32, precision="ftz_true")
    lg = T.simd.vln(T.simd.vadd(T.simd.vdup(1.0, "float32"), e, m32), m32, precision="ftz_true")
    mx = T.simd.vmax(x, T.simd.vdup(0.0, "float32"), m32)
    return T.simd.vadd(mx, lg, m32)


def _sigmoid_f32(x, m32):
    nx = T.simd.vmuls(x, -1.0, m32)
    e = T.simd.vexp(nx, m32, precision="ftz_true")
    d = T.simd.vadd(T.simd.vdup(1.0, "float32"), e, m32)
    return T.simd.vdiv(T.simd.vdup(1.0, "float32"), d, m32, precision="ftz_true")


def _beta_from_bf(b_v, m32):
    return T.simd.vcvt(_sigmoid_f32(b_v, m32), "bfloat16", round="ROUND_R")


def _g_from_af(a_v, dt_v, pm_v, m32):
    x_sum = T.simd.vadd(a_v, dt_v, m32)
    sp = _softplus_f32(x_sum, m32)
    return T.simd.vmul(sp, pm_v, m32)


def gdn_beta_decay(stages=2, cores=CORES, rows_per_tile=4):
    """Fused sigmoid(b) and premul*softplus(a+dt) across arbitrary ``rows`` and ``hv``.

    Uses a compact shared UB buffer set:
    - Pipelined 4-row coalesced-output fast path when ``hv <= 32`` and ``hv % 16 == 0``.
    - 8-element block-tiled general path for all other ``hv >= 8`` with safe per-row
      clamped tail blocks (no cross-core GM races and no OOB reads on the last row).
    """

    @T.prim_func
    def main(boh: T.handle, goh: T.handle, zh: T.handle, dth: T.handle, pmh: T.handle,
             rows: T.int64, hv_boff: T.int64, ldz: T.int64):
        hv_p = hv_boff & T.int64(0xFFFFFFFF)
        bo = T.match_buffer(boh, (rows * hv_p,), "bfloat16")
        go = T.match_buffer(goh, (rows * hv_p,), "float32")
        z = T.match_buffer(zh, (rows * ldz,), "bfloat16")
        dt = T.match_buffer(dth, (hv_p,), "float32")
        pm = T.match_buffer(pmh, (hv_p,), "float32")

        with T.Kernel(cores) as core:
            hv_loc = T.alloc_local((1,), "int64")
            boff_loc = T.alloc_local((1,), "int64")
            hv_loc[0] = hv_boff & T.int64(0xFFFFFFFF)
            boff_loc[0] = hv_boff >> T.int64(32)
            hv = hv_loc[0]
            b_off = boff_loc[0]

            dt_ub = T.alloc_shared((64,), "float32")
            pm_ub = T.alloc_shared((64,), "float32")
            ba_ub = T.alloc_shared((rows_per_tile * 64 + 64,), "bfloat16")
            bo_ub = T.alloc_shared((256,), "bfloat16")
            go_ub = T.alloc_shared((256,), "float32")
            T.annotate_buffer_versions({ba_ub: stages, bo_ub: stages, go_ub: stages})

            flag_loc = T.alloc_local((1,), "int32")
            flag_loc[0] = 0
            if hv <= 32 and (hv % 16) == 0:
                flag_loc[0] = 1

            if flag_loc[0] == 1:
                two_hv = 2 * hv
                n_tiles = T.ceildiv(rows, rows_per_tile)
                for step in T.Pipelined(T.ceildiv(n_tiles, cores), num_stages=stages):
                    if step == 0:
                        T.copy(dt[0:hv], dt_ub[0:hv])
                        T.copy(pm[0:hv], pm_ub[0:hv])
                    tid = step * cores + core
                    if tid < n_tiles:
                        row0 = tid * rows_per_tile
                        cur_t = T.cast(T.min(rows - row0, T.int64(rows_per_tile)), "int32")
                        for r in range(rows_per_tile):
                            if r < cur_t:
                                gm_b = (row0 + r) * ldz + b_off
                                T.copy(z[gm_b:gm_b + two_hv],
                                       ba_ub[r * two_hv:r * two_hv + two_hv])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            dt_v = T.simd.vld(dt_ub[0])
                            pm_v = T.simd.vld(pm_ub[0])
                            for r in T.serial(cur_t):
                                b_v = _load_bf16_f32(ba_ub, r * two_hv, m16)
                                a_v = _load_bf16_f32(ba_ub, r * two_hv + hv, m16)
                                beta_bf = _beta_from_bf(b_v, m32)
                                gv = _g_from_af(a_v, dt_v, pm_v, m32)
                                T.simd.vsts(bo_ub[r * hv], beta_bf, m16, dist="PK_B32")
                                T.simd.vsts(go_ub[r * hv], gv, m32, dist="NORM_B32")
                        n_out = cur_t * hv
                        T.copy(bo_ub[0:n_out], bo[row0 * hv:row0 * hv + n_out])
                        T.copy(go_ub[0:n_out], go[row0 * hv:row0 * hv + n_out])
            else:
                dt_s = T.alloc_shared((64,), "float32")
                pm_s = T.alloc_shared((64,), "float32")
                ba_s = T.alloc_shared((128,), "bfloat16")
                bo_s = T.alloc_shared((64,), "bfloat16")
                go_s = T.alloc_shared((64,), "float32")
                n_blks = T.ceildiv(hv, 8)
                for step_g in T.serial(T.ceildiv(rows, cores)):
                    row_g = step_g * cores + core
                    if row_g < rows:
                        gm_row = row_g * ldz + b_off
                        for bi in T.serial(n_blks):
                            j0 = T.min(bi * 8, hv - 8)
                            T.copy(dt[j0:j0 + 8], dt_s[0:8])
                            T.copy(pm[j0:j0 + 8], pm_s[0:8])
                            T.copy(z[gm_row + j0:gm_row + j0 + 8], ba_s[0:8])
                            T.copy(z[gm_row + hv + j0:gm_row + hv + j0 + 8], ba_s[64:72])
                            with T.SimdVF():
                                m32g = T.simd.pset(32, "PAT_ALL")
                                m16g = T.simd.pset(16, "PAT_ALL")
                                dtg_v = T.simd.vld(dt_s[0])
                                pmg_v = T.simd.vld(pm_s[0])
                                bg_v = _load_bf16_f32(ba_s, 0, m16g)
                                ag_v = _load_bf16_f32(ba_s, 64, m16g)
                                bgf = _beta_from_bf(bg_v, m32g)
                                ggf = _g_from_af(ag_v, dtg_v, pmg_v, m32g)
                                T.simd.vsts(bo_s[0], bgf, m16g, dist="PK_B32")
                                T.simd.vsts(go_s[0], ggf, m32g, dist="NORM_B32")
                            T.copy(bo_s[0:8], bo[row_g * hv + j0:row_g * hv + j0 + 8])
                            T.copy(go_s[0:8], go[row_g * hv + j0:row_g * hv + j0 + 8])
    return main


def build_programs():
    yield "gdn_beta_decay", gdn_beta_decay()
