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

"""Unified split-KV cache attention for Ascend 950DT (aligned with CUDA ``attention_kvcache``).

Serves both ``prefix_kvcache_attention`` (``has_gate == 0``) and ``gated_kvcache_attention``
(``has_gate != 0``, exact two-rounding RNE ``bf16(bf16(attn) * bf16(sigmoid(gate)))`` on the
hardware SIMD vector unit) across arbitrary batch sizes ``B >= 1``, query row counts ``M >= 1``
(tiled in 16-row blocks), and KV cache lengths ``L >= 1`` (caches shorter than ``KEY_TILE = 128``
are zero-padded to one 128-key tile on the caller's stream).

Compiled head configurations match ``xinfer.ops.backends.cuda.attn.KVCACHE_CHUNKS``:
- ``(16, 2, 128)``: WALL-OSS-0.5 (G = 8, two 4-head tiles of 64 query rows per KV head)
- ``(8, 2, 256)``: WALL-OSS-1.0-Nano (G = 4, two 2-head tiles of 32 query rows per KV head)
"""

import tilelang.ascend.language as T
import tilelang.ascend.language.simd as S

M_BLOCK = 16
KEY_TILE = 128
TILES = 2
CHUNK_BATCH = 8


def _make_scan(HEADS: int, KVHEADS: int, WIDTH: int):
    GROUP = HEADS // KVHEADS
    TILE_HEADS = GROUP // TILES
    TILE_ROWS = TILE_HEADS * M_BLOCK
    SID_ROWS = TILE_ROWS // 2
    PAIR_ROWS = TILE_ROWS + 1

    @T.prim_func
    def main(
        qh: T.handle,
        qhm_h: T.handle,
        kh: T.handle,
        vh: T.handle,
        fmh: T.handle,
        plh: T.handle,
        ph: T.handle,
        batch: T.int64,
        m_len: T.int64,
        m_tiles: T.int64,
        keys: T.int64,
        chunks: T.int64,
        new_pos: T.int64,
        q_total_rows: T.int64,
        q_pitch: T.int64,
        q_sb: T.int64,
        q_hm_total_rows: T.int64,
        q_is_bnsd: T.int64,
        has_mask: T.int64,
        fm_b_stride: T.int64,
        fm_h_stride: T.int64,
        scale_bits: T.int64,
    ):
        nbatch = T.max(batch, T.int64(1))
        nmt = T.max(m_tiles, T.int64(1))
        nkeys = T.max(keys, T.int64(KEY_TILE))
        nchunks = T.max(chunks, T.int64(1))
        total_blocks = nbatch * nmt * KVHEADS * TILES * nchunks

        q_rows = T.max(q_total_rows, T.int64(M_BLOCK))
        q_cols = T.max(q_pitch, T.int64(HEADS * WIDTH))
        q_hm_rows = T.max(q_hm_total_rows, T.int64(TILE_ROWS))
        kv_rows = T.max(nbatch * KVHEADS * nkeys, T.int64(KEY_TILE))
        fm_rows = T.max(nbatch * T.max(fm_b_stride, T.int64(1)), T.int64(KEY_TILE))

        Q = T.match_buffer(qh, (q_rows, q_cols), "bfloat16")
        Q_HM = T.match_buffer(qhm_h, (q_hm_rows, WIDTH), "bfloat16")
        K = T.match_buffer(kh, (kv_rows, WIDTH), "bfloat16")
        V = T.match_buffer(vh, (kv_rows, WIDTH), "bfloat16")
        FM = T.match_buffer(fmh, (fm_rows, 2), "int32")
        PL = T.match_buffer(plh, (nbatch,), "int32")
        P = T.match_buffer(ph, (total_blocks, PAIR_ROWS, WIDTH), "float32")
        scale = T.reinterpret("float32", T.cast(scale_bits, "uint32"))

        with T.MixedKernel(total_blocks, sids=2) as (bx, sid):
            T.set_hf32_mode(None)
            q_l1 = T.alloc_l1((TILE_ROWS, WIDTH), "bfloat16")
            k_l1 = T.alloc_l1((KEY_TILE, WIDTH), "bfloat16")
            v_l1 = T.alloc_l1((WIDTH, KEY_TILE), "bfloat16")
            p_l1 = T.alloc_l1((TILE_ROWS, KEY_TILE), "bfloat16")
            qk_cc = T.alloc_l0c((TILE_ROWS, KEY_TILE), "float32")
            pv_cc = T.alloc_l0c((TILE_ROWS, WIDTH), "float32")

            s_ub = T.alloc_shared((SID_ROWS, KEY_TILE), "float32")
            visible_ub = T.alloc_shared((SID_ROWS, KEY_TILE), "float32")
            p_ub = T.alloc_shared((SID_ROWS, KEY_TILE), "bfloat16")
            o_ub = T.alloc_shared((SID_ROWS, WIDTH), "float32")
            m_ub = T.alloc_shared((SID_ROWS,), "float32")
            sums = T.alloc_shared((SID_ROWS,), "float32")
            mask16_ub = T.alloc_shared((M_BLOCK, KEY_TILE), "float32")

            bx_i = T.cast(bx, "int64")
            chunk = bx_i % nchunks
            t1 = bx_i // nchunks
            tl = t1 % TILES
            t2 = t1 // TILES
            kv = t2 % KVHEADS
            t3 = t2 // KVHEADS
            mt = t3 % nmt
            b = T.min(t3 // nmt, nbatch - 1)

            m0 = mt * M_BLOCK

            base_row = T.alloc_var("int64", init=chunk * KEY_TILE)
            coverage = T.alloc_var("int64", init=nkeys)
            if chunk == nchunks - 1:
                base_row = nkeys - KEY_TILE
            if chunk < nchunks - 1:
                coverage = T.min((chunk + 1) * KEY_TILE, nkeys - KEY_TILE)

            base_b = T.min(T.max(base_row, T.int64(0)), nkeys - KEY_TILE)
            k_r0 = T.cast(T.min(T.max((b * KVHEADS + kv) * nkeys + base_b, T.int64(0)), kv_rows - KEY_TILE), "int32")
            T.copy(K[k_r0 : k_r0 + KEY_TILE, 0:WIDTH], k_l1)
            T.copy(V[k_r0 : k_r0 + KEY_TILE, 0:WIDTH], v_l1, transpose=True)

            base_b_s = T.alloc_var("int32", init=T.cast(base_b, "int32"))
            prefix_s = T.alloc_var("int32", init=PL[b])
            coverage_s = T.alloc_var("int32", init=T.cast(coverage, "int32"))
            m0_s = T.alloc_var("int32", init=T.cast(m0, "int32"))
            m_len_s = T.alloc_var("int32", init=T.cast(m_len, "int32"))
            new_pos_s = T.alloc_var("int32", init=T.cast(new_pos, "int32"))
            has_mask_s = T.alloc_var("int32", init=T.cast(has_mask, "int32"))
            fm_base_s = T.alloc_var("int64", init=b * fm_b_stride + kv * fm_h_stride + base_b)
            fm_max_s = T.alloc_var("int64", init=fm_rows - 1)

            with T.SimtVF(threads=KEY_TILE):
                for lane in T.Parallel(KEY_TILE):
                    kr = base_b_s + lane
                    in_prefix = kr < prefix_s
                    in_new = (new_pos_s >= 0) and (kr >= new_pos_s) and (kr < new_pos_s + m_len_s)
                    keep_col = (in_prefix or in_new) and (kr < coverage_s)
                    lts_col = T.alloc_var("int32", init=m_len_s)
                    ute_col = T.alloc_var("int32", init=T.int32(0))
                    if has_mask_s != 0:
                        fm_idx = T.min(T.max(fm_base_s + T.cast(lane, "int64"), T.int64(0)), fm_max_s)
                        lts_col = FM[fm_idx, 0]
                        ute_col = FM[fm_idx, 1]
                    for mm in range(M_BLOCK):
                        q_t = m0_s + mm
                        vis = keep_col and (q_t < m_len_s) and (q_t < lts_col) and (q_t >= ute_col)
                        mask16_ub[mm, lane] = T.Select(vis, T.float32(1), T.float32(0))

            h0 = ((kv * TILES + tl) % (KVHEADS * TILES)) * TILE_HEADS
            if q_is_bnsd == 0:
                qr0 = T.cast(T.min(T.max(b * q_sb + m0, T.int64(0)), q_rows - M_BLOCK), "int32")
                for h_local in range(TILE_HEADS):
                    qc0 = T.cast((h0 + h_local) * WIDTH, "int32")
                    T.copy(
                        Q[qr0 : qr0 + M_BLOCK, qc0 : qc0 + WIDTH],
                        q_l1[h_local * M_BLOCK : (h_local + 1) * M_BLOCK, 0:WIDTH],
                    )
            else:
                if nmt == 1:
                    qr_tile = T.cast(
                        T.min(T.max((b * HEADS + h0) * M_BLOCK, T.int64(0)), q_hm_rows - TILE_ROWS),
                        "int32",
                    )
                    T.copy(Q_HM[qr_tile : qr_tile + TILE_ROWS, 0:WIDTH], q_l1)
                else:
                    for h_local in range(TILE_HEADS):
                        qr_hm = T.cast(
                            T.min(
                                T.max(((b * HEADS + h0 + h_local) * nmt + mt) * M_BLOCK, T.int64(0)),
                                q_hm_rows - M_BLOCK,
                            ),
                            "int32",
                        )
                        T.copy(
                            Q_HM[qr_hm : qr_hm + M_BLOCK, 0:WIDTH],
                            q_l1[h_local * M_BLOCK : (h_local + 1) * M_BLOCK, 0:WIDTH],
                        )

            T.gemm(q_l1, k_l1, qk_cc, transpose_B=True, clear_accum=True)
            T.dual_copy(qk_cc, s_ub)

            with T.SimdVF():
                allp = S.pset(32, "PAT_ALL")
                one = S.pset(32, "PAT_VL1")
                ninf = S.vdup(-T.infinity("float32"), "float32", allp)
                onev = S.vdup(T.float32(1), "float32", allp)
                zerov = S.vdup(T.float32(0), "float32", allp)
                for r in range(SID_ROWS):
                    mi = (sid * SID_ROWS + r) % M_BLOCK
                    s0 = S.vmuls(S.vld(s_ub[r, 0], "NORM"), scale, allp)
                    v0 = S.vcmps(S.vld(mask16_ub[mi, 0], "NORM"), T.float32(0), allp, "gt")
                    s0 = S.vsel(s0, ninf, v0)
                    S.vsts(s_ub[r, 0], s0, allp, "NORM_B32")
                    S.vsts(visible_ub[r, 0], S.vsel(onev, zerov, v0), allp, "NORM_B32")
                    s64 = S.vmuls(S.vld(s_ub[r, 64], "NORM"), scale, allp)
                    v64 = S.vcmps(S.vld(mask16_ub[mi, 64], "NORM"), T.float32(0), allp, "gt")
                    s64 = S.vsel(s64, ninf, v64)
                    S.vsts(s_ub[r, 64], s64, allp, "NORM_B32")
                    S.vsts(visible_ub[r, 64], S.vsel(onev, zerov, v64), allp, "NORM_B32")
                    S.vsts(m_ub[r], S.vcmax(S.vmax(s0, s64, allp), allp), one, "ONEPT_B32")
                S.mem_bar("VST_VLD")

            with T.SimdVF():
                allp = S.pset(32, "PAT_ALL")
                one = S.pset(32, "PAT_VL1")
                zero = S.vdup(T.float32(0), "float32", allp)
                for r in range(SID_ROWS):
                    row_max = S.vld(m_ub[r], "BRC_B32")
                    prob0 = S.vexpdif(S.vld(s_ub[r, 0], "NORM"), row_max, allp)
                    prob0 = S.vsel(
                        prob0,
                        zero,
                        S.vcmps(S.vld(visible_ub[r, 0], "NORM"), T.float32(0), allp, "gt"),
                    )
                    S.vsts(p_ub[r, 0], S.vcvt(prob0, "bfloat16", allp), allp, "PK_B32")
                    prob64 = S.vexpdif(S.vld(s_ub[r, 64], "NORM"), row_max, allp)
                    prob64 = S.vsel(
                        prob64,
                        zero,
                        S.vcmps(S.vld(visible_ub[r, 64], "NORM"), T.float32(0), allp, "gt"),
                    )
                    S.vsts(p_ub[r, 64], S.vcvt(prob64, "bfloat16", allp), allp, "PK_B32")
                    S.vsts(sums[r], S.vcadd(S.vadd(prob0, prob64, allp), allp), one, "ONEPT_B32")
                S.mem_bar("VST_VLD")

            T.dual_copy(p_ub, p_l1)
            T.gemm(p_l1, v_l1, pv_cc, transpose_B=True, clear_accum=True)
            T.dual_copy(pv_cc, o_ub)

            T.copy(o_ub, P[bx_i, sid * SID_ROWS : (sid + 1) * SID_ROWS, 0:WIDTH])
            T.copy(m_ub, P[bx_i, TILE_ROWS, sid * SID_ROWS : (sid + 1) * SID_ROWS])
            T.copy(
                sums,
                P[bx_i, TILE_ROWS, TILE_ROWS + sid * SID_ROWS : TILE_ROWS + (sid + 1) * SID_ROWS],
            )

    return main


def _accum_batch_row(o_batch_ub, w_ub, m, col_off: int, allp):
    acc = S.vmul(S.vld(o_batch_ub[m, col_off], "NORM"), S.vld(w_ub[m, 0], "BRC_B32"), allp)
    for k in range(1, CHUNK_BATCH):
        acc = S.vadd(
            acc,
            S.vmul(S.vld(o_batch_ub[k * M_BLOCK + m, col_off], "NORM"), S.vld(w_ub[m, k], "BRC_B32"), allp),
            allp,
        )
    return acc


def _make_reduce(HEADS: int, KVHEADS: int, WIDTH: int):
    GROUP = HEADS // KVHEADS
    TILE_HEADS = GROUP // TILES
    TILE_ROWS = TILE_HEADS * M_BLOCK
    PAIR_ROWS = TILE_ROWS + 1
    COL_TILES = WIDTH // 128
    BLOCKS_PER_BM = HEADS * COL_TILES

    @T.prim_func
    def main(
        ph: T.handle,
        oh: T.handle,
        gh: T.handle,
        batch: T.int64,
        m_len: T.int64,
        m_tiles: T.int64,
        chunks: T.int64,
        has_gate: T.int64,
        g_total_rows: T.int64,
        g_pitch: T.int64,
        g_sb: T.int64,
    ):
        nbatch = T.max(batch, T.int64(1))
        nmlen = T.max(m_len, T.int64(1))
        nmt = T.max(m_tiles, T.int64(1))
        nchunks = T.max(chunks, T.int64(1))
        total_pairs = nbatch * nmt * KVHEADS * TILES * nchunks
        total_blocks = nbatch * nmt * BLOCKS_PER_BM
        g_rows = T.max(g_total_rows, T.int64(M_BLOCK))
        g_cols = T.max(g_pitch, T.int64(HEADS * WIDTH))
        P = T.match_buffer(ph, (total_pairs, PAIR_ROWS, WIDTH), "float32")
        OUT = T.match_buffer(oh, (nbatch * nmlen, HEADS * WIDTH), "bfloat16")
        GATE = T.match_buffer(gh, (g_rows, g_cols), "bfloat16")

        with T.Kernel(total_blocks) as block:
            blk = T.cast(block, "int64")
            local_blk = blk % BLOCKS_PER_BM
            t1 = blk // BLOCKS_PER_BM
            mt = t1 % nmt
            b = T.min(t1 // nmt, nbatch - 1)

            m0 = mt * M_BLOCK
            h = local_blk // COL_TILES
            c_half = local_blk % COL_TILES
            col0 = T.cast(c_half * 128, "int32")

            kv = h // GROUP
            h_in_kv = h % GROUP
            tl = h_in_kv // TILE_HEADS
            h_local = h_in_kv % TILE_HEADS
            lr0 = T.cast(h_local * M_BLOCK, "int32")

            base_pair = (((b * nmt + mt) * KVHEADS + kv) * TILES + tl) * nchunks

            o_batch_ub = T.alloc_shared((CHUNK_BATCH * M_BLOCK, 128), "float32")
            ml_batch_ub = T.alloc_shared((CHUNK_BATCH, 2 * TILE_ROWS), "float32")
            acc_ub = T.alloc_shared((M_BLOCK, 128), "float32")
            w_ub = T.alloc_shared((M_BLOCK, CHUNK_BATCH), "float32")
            m_star_ub = T.alloc_shared((M_BLOCK,), "float32")
            l_star_ub = T.alloc_shared((M_BLOCK,), "float32")
            alpha_ub = T.alloc_shared((M_BLOCK,), "float32")
            inv_ub = T.alloc_shared((M_BLOCK,), "float32")
            gate_ub = T.alloc_shared((M_BLOCK, 128), "bfloat16")
            sig_ub = T.alloc_shared((M_BLOCK, 128), "bfloat16")
            out_ub = T.alloc_shared((M_BLOCK, 128), "bfloat16")

            if has_gate != 0:
                gr0 = T.min(T.max(b * g_sb + m0, T.int64(0)), g_rows - M_BLOCK)
                gc0 = T.cast((h % HEADS) * WIDTH + (c_half % COL_TILES) * 128, "int32")
                for r in range(M_BLOCK):
                    gr_i = T.cast(gr0 + r, "int32")
                    T.copy(GATE[gr_i : gr_i + 1, gc0 : gc0 + 128], gate_ub[r : r + 1, 0:128])

            nbatches = (nchunks + CHUNK_BATCH - 1) // CHUNK_BATCH
            lr0_s = T.alloc_var("int32", init=lr0)
            nchunks_s = T.alloc_var("int32", init=T.cast(nchunks, "int32"))

            if nbatches == 1:
                if nchunks < CHUNK_BATCH:
                    with T.SimdVF():
                        allp = S.pset(32, "PAT_ALL")
                        zero = S.vdup(T.float32(0), "float32", allp)
                        for r in T.serial(CHUNK_BATCH * M_BLOCK):
                            S.vsts(o_batch_ub[r, 0], zero, allp, "NORM_B32")
                            S.vsts(o_batch_ub[r, 64], zero, allp, "NORM_B32")
                        S.mem_bar("VST_VLD")
                for k in range(CHUNK_BATCH):
                    if k < nchunks:
                        T.copy(P[base_pair + k, TILE_ROWS, 0 : 2 * TILE_ROWS], ml_batch_ub[k, 0 : 2 * TILE_ROWS])
                        T.copy(
                            P[base_pair + k, lr0 : lr0 + M_BLOCK, col0 : col0 + 128],
                            o_batch_ub[k * M_BLOCK : (k + 1) * M_BLOCK, 0:128],
                        )
                with T.SimtVF(threads=M_BLOCK):
                    for m in T.Parallel(M_BLOCK):
                        m_star = T.alloc_var("float32", init=-T.infinity("float32"))
                        for k in range(CHUNK_BATCH):
                            if k < nchunks_s:
                                mc = ml_batch_ub[k, lr0_s + m]
                                lc = ml_batch_ub[k, TILE_ROWS + lr0_s + m]
                                m_star = T.Select((lc > T.float32(0)) and (mc > m_star), mc, m_star)
                        l_star = T.alloc_var("float32", init=T.float32(0))
                        for k in range(CHUNK_BATCH):
                            wk = T.alloc_var("float32", init=T.float32(0))
                            if k < nchunks_s:
                                mc = ml_batch_ub[k, lr0_s + m]
                                lc = ml_batch_ub[k, TILE_ROWS + lr0_s + m]
                                wk = T.Select(lc > T.float32(0), T.exp(mc - m_star), T.float32(0))
                                l_star = l_star + wk * lc
                            w_ub[m, k] = wk
                        inv_ub[m] = T.Select(l_star > T.float32(0), T.float32(1) / l_star, T.float32(0))

                with T.SimdVF():
                    S.mem_bar("VST_VLD")
                    allp = S.pset(32, "PAT_ALL")
                    for m in range(M_BLOCK):
                        inv = S.vld(inv_ub[m], "BRC_B32")
                        a0 = _accum_batch_row(o_batch_ub, w_ub, m, 0, allp)
                        a64 = _accum_batch_row(o_batch_ub, w_ub, m, 64, allp)
                        S.vsts(
                            out_ub[m, 0],
                            S.vcvt(S.vmul(a0, inv, allp), "bfloat16", round="ROUND_R"),
                            dist="PK_B32",
                        )
                        S.vsts(
                            out_ub[m, 64],
                            S.vcvt(S.vmul(a64, inv, allp), "bfloat16", round="ROUND_R"),
                            dist="PK_B32",
                        )
                    S.mem_bar("VST_VLD")
            else:
                with T.SimtVF(threads=M_BLOCK):
                    for m in T.Parallel(M_BLOCK):
                        m_star_ub[m] = -T.infinity("float32")
                        l_star_ub[m] = T.float32(0)

                for cb in T.serial(nbatches):
                    c0 = cb * CHUNK_BATCH
                    valid_c = T.min(nchunks - c0, T.int64(CHUNK_BATCH))
                    for k in range(CHUNK_BATCH):
                        if k < valid_c:
                            T.copy(P[base_pair + c0 + k, TILE_ROWS, 0 : 2 * TILE_ROWS], ml_batch_ub[k, 0 : 2 * TILE_ROWS])
                            T.copy(
                                P[base_pair + c0 + k, lr0 : lr0 + M_BLOCK, col0 : col0 + 128],
                                o_batch_ub[k * M_BLOCK : (k + 1) * M_BLOCK, 0:128],
                            )

                    valid_c_s = T.alloc_var("int32", init=T.cast(valid_c, "int32"))
                    with T.SimtVF(threads=M_BLOCK):
                        for m in T.Parallel(M_BLOCK):
                            m_old = m_star_ub[m]
                            m_new = T.alloc_var("float32", init=m_old)
                            for k in range(CHUNK_BATCH):
                                if k < valid_c_s:
                                    mc = ml_batch_ub[k, lr0_s + m]
                                    lc = ml_batch_ub[k, TILE_ROWS + lr0_s + m]
                                    m_new = T.Select((lc > T.float32(0)) and (mc > m_new), mc, m_new)
                            alpha = T.Select(
                                m_new > m_old,
                                T.Select(m_old == -T.infinity("float32"), T.float32(0), T.exp(m_old - m_new)),
                                T.float32(1),
                            )
                            l_new = T.alloc_var("float32", init=alpha * l_star_ub[m])
                            for k in range(CHUNK_BATCH):
                                wk = T.alloc_var("float32", init=T.float32(0))
                                if k < valid_c_s:
                                    mc = ml_batch_ub[k, lr0_s + m]
                                    lc = ml_batch_ub[k, TILE_ROWS + lr0_s + m]
                                    wk = T.Select(lc > T.float32(0), T.exp(mc - m_new), T.float32(0))
                                    l_new = l_new + wk * lc
                                w_ub[m, k] = wk
                            alpha_ub[m] = alpha
                            m_star_ub[m] = m_new
                            l_star_ub[m] = l_new

                    with T.SimdVF():
                        S.mem_bar("VST_VLD")
                        allp = S.pset(32, "PAT_ALL")
                        if cb == 0:
                            for m in range(M_BLOCK):
                                w0 = S.vld(w_ub[m, 0], "BRC_B32")
                                S.vsts(acc_ub[m, 0], S.vmul(S.vld(o_batch_ub[m, 0], "NORM"), w0, allp), allp, "NORM_B32")
                                S.vsts(acc_ub[m, 64], S.vmul(S.vld(o_batch_ub[m, 64], "NORM"), w0, allp), allp, "NORM_B32")
                            S.mem_bar("VST_VLD")
                        else:
                            for m in range(M_BLOCK):
                                av = S.vld(alpha_ub[m], "BRC_B32")
                                w0 = S.vld(w_ub[m, 0], "BRC_B32")
                                a0 = S.vadd(
                                    S.vmul(S.vld(acc_ub[m, 0], "NORM"), av, allp),
                                    S.vmul(S.vld(o_batch_ub[m, 0], "NORM"), w0, allp),
                                    allp,
                                )
                                a64 = S.vadd(
                                    S.vmul(S.vld(acc_ub[m, 64], "NORM"), av, allp),
                                    S.vmul(S.vld(o_batch_ub[m, 64], "NORM"), w0, allp),
                                    allp,
                                )
                                S.vsts(acc_ub[m, 0], a0, allp, "NORM_B32")
                                S.vsts(acc_ub[m, 64], a64, allp, "NORM_B32")
                            S.mem_bar("VST_VLD")
                        for k in T.serial(1, valid_c):
                            k_row0 = k * M_BLOCK
                            for m in range(M_BLOCK):
                                wk = S.vld(w_ub[m, k], "BRC_B32")
                                a0 = S.vadd(
                                    S.vld(acc_ub[m, 0], "NORM"),
                                    S.vmul(S.vld(o_batch_ub[k_row0 + m, 0], "NORM"), wk, allp),
                                    allp,
                                )
                                a64 = S.vadd(
                                    S.vld(acc_ub[m, 64], "NORM"),
                                    S.vmul(S.vld(o_batch_ub[k_row0 + m, 64], "NORM"), wk, allp),
                                    allp,
                                )
                                S.vsts(acc_ub[m, 0], a0, allp, "NORM_B32")
                                S.vsts(acc_ub[m, 64], a64, allp, "NORM_B32")
                            S.mem_bar("VST_VLD")

                with T.SimtVF(threads=M_BLOCK):
                    for m in T.Parallel(M_BLOCK):
                        ls = l_star_ub[m]
                        inv_ub[m] = T.Select(ls > T.float32(0), T.float32(1) / ls, T.float32(0))

                with T.SimdVF():
                    S.mem_bar("VST_VLD")
                    allp = S.pset(32, "PAT_ALL")
                    for m in range(M_BLOCK):
                        inv = S.vld(inv_ub[m], "BRC_B32")
                        a0 = S.vmul(S.vld(acc_ub[m, 0], "NORM"), inv, allp)
                        a64 = S.vmul(S.vld(acc_ub[m, 64], "NORM"), inv, allp)
                        S.vsts(out_ub[m, 0], S.vcvt(a0, "bfloat16", round="ROUND_R"), dist="PK_B32")
                        S.vsts(out_ub[m, 64], S.vcvt(a64, "bfloat16", round="ROUND_R"), dist="PK_B32")
                    S.mem_bar("VST_VLD")

            if has_gate != 0:
                with T.SimdVF():
                    allp = S.pset(32, "PAT_ALL")
                    one_v = S.vdup(T.float32(1.0), "float32", allp)
                    for m in T.serial(M_BLOCK):
                        g0 = S.vcvt(S.vld(gate_ub[m, 0], dist="UNPK_B16"), "float32", part=0)
                        sig0 = S.vdiv(
                            one_v,
                            S.vadd(one_v, S.vexp(S.vneg(g0, allp), allp, precision="ftz_false"), allp),
                            allp,
                        )
                        S.vsts(sig_ub[m, 0], S.vcvt(sig0, "bfloat16", round="ROUND_R"), dist="PK_B32")
                        g64 = S.vcvt(S.vld(gate_ub[m, 64], dist="UNPK_B16"), "float32", part=0)
                        sig64 = S.vdiv(
                            one_v,
                            S.vadd(one_v, S.vexp(S.vneg(g64, allp), allp, precision="ftz_false"), allp),
                            allp,
                        )
                        S.vsts(sig_ub[m, 64], S.vcvt(sig64, "bfloat16", round="ROUND_R"), dist="PK_B32")
                    S.mem_bar("VST_VLD")
                    for m in T.serial(M_BLOCK):
                        o0 = S.vcvt(S.vld(out_ub[m, 0], dist="UNPK_B16"), "float32", part=0)
                        s0 = S.vcvt(S.vld(sig_ub[m, 0], dist="UNPK_B16"), "float32", part=0)
                        S.vsts(out_ub[m, 0], S.vcvt(S.vmul(o0, s0, allp), "bfloat16", round="ROUND_R"), dist="PK_B32")
                        o64 = S.vcvt(S.vld(out_ub[m, 64], dist="UNPK_B16"), "float32", part=0)
                        s64 = S.vcvt(S.vld(sig_ub[m, 64], dist="UNPK_B16"), "float32", part=0)
                        S.vsts(out_ub[m, 64], S.vcvt(S.vmul(o64, s64, allp), "bfloat16", round="ROUND_R"), dist="PK_B32")
                    S.mem_bar("VST_VLD")

            out_col_base = h * WIDTH + T.cast(col0, "int64")
            out_r0 = T.cast(b * nmlen + m0, "int32")
            out_c0 = T.cast(out_col_base, "int32")
            if m0 + M_BLOCK <= nmlen:
                T.copy(out_ub, OUT[out_r0 : out_r0 + M_BLOCK, out_c0 : out_c0 + 128])
            else:
                for r in T.serial(M_BLOCK):
                    if m0 + T.cast(r, "int64") < nmlen:
                        T.copy(
                            out_ub[r : r + 1, 0:128],
                            OUT[out_r0 + r : out_r0 + r + 1, out_c0 : out_c0 + 128],
                        )

    return main


def build_programs():
    yield "attention_kvcache_scan_h16_kv2_d128", _make_scan(16, 2, 128)
    yield "attention_kvcache_reduce_h16_kv2_d128", _make_reduce(16, 2, 128)
    yield "attention_kvcache_scan_h8_kv2_d256", _make_scan(8, 2, 256)
    yield "attention_kvcache_reduce_h8_kv2_d256", _make_reduce(8, 2, 256)
