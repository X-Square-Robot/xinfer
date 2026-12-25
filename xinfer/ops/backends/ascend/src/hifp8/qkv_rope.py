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

"""General runtime-shape TileLang & AscendC QKV + FP32 RoPE + KV-cache epilogues for Ascend 950DT.

Zero model-hardcoded names or dimensions:
- ``hf8_qkv_bias_rope_kvcache``: optional FP32 bias + FP32 rotate-half RoPE + KV-cache
  append, emitting Q in either BNSD (``q_bnsd != 0``) or BSND (``q_bnsd == 0``) layout.
- ``hf8_qkv_norm_rope_kvcache_hf8``: ``quantize_attention=True`` variant emitting
  per-row HiFloat8 Q and statically scaled HiFloat8 KV cache entries.
- ``hf8_qkv_norm_rope_prefill_hf8``: ``quantize_attention=True`` prefill variant
  emitting per-row HiFloat8 Q and BF16 BNSD K/V.
- ``hf8_qkv_rope_split``: vision packed QKV RoPE split.
- ``hf8_quant_prompt_kv``: ``quantize_attention=True`` prompt KV cache quantizer.
"""

from pathlib import Path

import tilelang.ascend.language as T

from hifp8._common import (
    CORES,
    HIF8_INV_DYN_MAX,
    PACK_COLS,
    load_bf16_f32,
    safe_scale_factors,
    scale_pack_hif8_256,
    vec_amax_u32_broadcast,
)

_HERE = Path(__file__).resolve().parent

COMPILE_OPTIONS = ("-ffp-contract=off", f"-I{_HERE}")

STATIC_ASCENDC = {
    "hf8_qkv_bias_rope_kvcache": str(_HERE / "hf8_qkv_bias_rope_kvcache.asc"),
    "hf8_qkv_norm_rope_kvcache_hf8": str(_HERE / "hf8_qkv_norm_rope_kvcache_hf8.asc"),
    "hf8_qkv_norm_rope_prefill_hf8": str(_HERE / "hf8_qkv_norm_rope_prefill_hf8.asc"),
    "hf8_qkv_rope_split": str(_HERE / "hf8_qkv_rope_split.asc"),
}


def hf8_quant_prompt_kv(cores=CORES):
    """Quantize BF16 ``prompt_kv[n_slots, 2, 1, kv_heads, p, head_dim]`` to padded HiFloat8 KV cache."""

    @T.prim_func
    def main(ch: T.handle, kvsh: T.handle, s5h: T.handle, pkh: T.handle,
             n_slots: T.int64, kv_heads: T.int64, p: T.int64, cap: T.int64, head_dim: T.int64):
        n_planes = n_slots * 2
        cache_hf8 = T.match_buffer(ch, (n_planes * kv_heads * cap * head_dim,), "uint8")
        kv_scales = T.match_buffer(kvsh, (n_planes,), "float32")
        scales_5 = T.match_buffer(s5h, (n_slots * 5,), "float32")
        prompt_kv = T.match_buffer(pkh, (n_planes * kv_heads * p * head_dim,), "bfloat16")
        tile_elems = 2048
        packs = tile_elems // PACK_COLS

        blocks = T.max(T.int64(1), T.min(n_planes, T.int64(cores)))
        with T.Kernel(blocks) as core:
            x_ub = T.alloc_shared((tile_elems + 256,), "bfloat16")
            q_ub = T.alloc_shared((tile_elems + 256,), "uint8")
            cm_ub = T.alloc_shared((64,), "uint32")
            s_out_ub = T.alloc_shared((64,), "float32")
            for step in T.serial(T.ceildiv(n_planes, blocks)):
                bid = step * blocks + core
                if bid < n_planes:
                    slot = bid // 2
                    kv_idx = bid % 2
                    src_plane = bid * kv_heads * p * head_dim
                    dst_plane = bid * kv_heads * cap * head_dim
                    plane_elems = kv_heads * p * head_dim
                    # Pass 1: plane amax
                    p_max = T.alloc_local((1,), "float32")
                    p_max[0] = T.float32(0.0)
                    n_tiles = T.cast((plane_elems + tile_elems - 1) // tile_elems, "int32")
                    for ti in T.serial(n_tiles):
                        off = T.cast(ti, "int64") * tile_elems
                        rem = plane_elems - off
                        if rem >= tile_elems:
                            T.copy(prompt_kv[src_plane + off : src_plane + off + tile_elems], x_ub[0 : tile_elems])
                            with T.SimdVF():
                                m32 = T.simd.pset(32, "PAT_ALL")
                                m16 = T.simd.pset(16, "PAT_ALL")
                                m_vl1 = T.simd.pset(32, "PAT_VL1")
                                vz = T.simd.vdup(0, "uint32")
                                am = T.simd.alloc_local((4,), "float32")
                                for j in range(4):
                                    am[j] = T.simd.vdup(0.0, "float32")
                                for pk in range(packs):
                                    pb = pk * PACK_COLS
                                    am[0] = T.simd.vmax(am[0], T.simd.vabs(load_bf16_f32(x_ub, pb, m16), m32), m32)
                                    am[1] = T.simd.vmax(am[1], T.simd.vabs(load_bf16_f32(x_ub, pb + 64, m16), m32), m32)
                                    am[2] = T.simd.vmax(am[2], T.simd.vabs(load_bf16_f32(x_ub, pb + 128, m16), m32), m32)
                                    am[3] = T.simd.vmax(am[3], T.simd.vabs(load_bf16_f32(x_ub, pb + 192, m16), m32), m32)
                                mx = T.simd.vmax(T.simd.vmax(am[0], am[1], m32), T.simd.vmax(am[2], am[3], m32), m32)
                                T.simd.vscatter(vec_amax_u32_broadcast(mx, m32), cm_ub[0], vz, m_vl1)
                        else:
                            with T.SimdVF():
                                z16 = T.simd.pset(16, "PAT_ALL")
                                zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                for zb in range(tile_elems // 64):
                                    T.simd.vsts(x_ub[zb * 64], zv, z16, dist="PK_B32")
                            for sub in range(tile_elems // 64):
                                if sub * 64 < rem:
                                    T.copy(prompt_kv[src_plane + off + sub * 64 : src_plane + off + sub * 64 + 64],
                                           x_ub[sub * 64 : sub * 64 + 64])
                            with T.SimdVF():
                                m32 = T.simd.pset(32, "PAT_ALL")
                                m16 = T.simd.pset(16, "PAT_ALL")
                                m_vl1 = T.simd.pset(32, "PAT_VL1")
                                vz = T.simd.vdup(0, "uint32")
                                am = T.simd.alloc_local((4,), "float32")
                                for j in range(4):
                                    am[j] = T.simd.vdup(0.0, "float32")
                                for pk in range(packs):
                                    pb = pk * PACK_COLS
                                    am[0] = T.simd.vmax(am[0], T.simd.vabs(load_bf16_f32(x_ub, pb, m16), m32), m32)
                                    am[1] = T.simd.vmax(am[1], T.simd.vabs(load_bf16_f32(x_ub, pb + 64, m16), m32), m32)
                                    am[2] = T.simd.vmax(am[2], T.simd.vabs(load_bf16_f32(x_ub, pb + 128, m16), m32), m32)
                                    am[3] = T.simd.vmax(am[3], T.simd.vabs(load_bf16_f32(x_ub, pb + 192, m16), m32), m32)
                                mx = T.simd.vmax(T.simd.vmax(am[0], am[1], m32), T.simd.vmax(am[2], am[3], m32), m32)
                                T.simd.vscatter(vec_amax_u32_broadcast(mx, m32), cm_ub[0], vz, m_vl1)
                        cur = T.reinterpret("float32", cm_ub[0])
                        if cur > p_max[0]:
                            p_max[0] = cur

                    amax = p_max[0]
                    scale = amax * T.float32(HIF8_INV_DYN_MAX)
                    pm_raw, iv_raw = safe_scale_factors(scale)
                    s_out_ub[4] = pm_raw
                    s_out_ub[5] = iv_raw
                    pre_mul = s_out_ub[4]
                    inv_s = s_out_ub[5]
                    s_out_ub[0] = scale
                    T.copy(s_out_ub[0:1], kv_scales[bid : bid + 1])
                    if kv_idx == 0:
                        s_out_ub[0] = T.float32(1.0)
                        s_out_ub[1] = scale
                        s_out_ub[8] = T.float32(HIF8_INV_DYN_MAX)
                        s_out_ub[9] = T.float32(0.0)
                        T.copy(s_out_ub[0:2], scales_5[slot * 5 : slot * 5 + 2])
                        T.copy(s_out_ub[8:10], scales_5[slot * 5 + 3 : slot * 5 + 5])
                    else:
                        s_out_ub[0] = scale
                        T.copy(s_out_ub[0:1], scales_5[slot * 5 + 2 : slot * 5 + 3])

                    # Pass 2: quantize per KV head into padded cap stride
                    head_elems = p * head_dim
                    nh_tiles = T.cast((head_elems + tile_elems - 1) // tile_elems, "int32")
                    for hk in T.serial(T.cast(kv_heads, "int32")):
                        hk64 = T.cast(hk, "int64")
                        h_src = src_plane + hk64 * head_elems
                        h_dst = dst_plane + hk64 * cap * head_dim
                        for ti in T.serial(nh_tiles):
                            off = T.cast(ti, "int64") * tile_elems
                            rem = head_elems - off
                            if rem >= tile_elems:
                                T.copy(prompt_kv[h_src + off : h_src + off + tile_elems], x_ub[0 : tile_elems])
                                with T.SimdVF():
                                    m32 = T.simd.pset(32, "PAT_ALL")
                                    m16 = T.simd.pset(16, "PAT_ALL")
                                    m8 = T.simd.pset(8, "PAT_ALL")
                                    v_pre = T.simd.vdup(pre_mul, "float32")
                                    v_inv = T.simd.vdup(inv_s, "float32")
                                    for pk in range(packs):
                                        pb = pk * PACK_COLS
                                        r0 = load_bf16_f32(x_ub, pb, m16)
                                        r1 = load_bf16_f32(x_ub, pb + 64, m16)
                                        r2 = load_bf16_f32(x_ub, pb + 128, m16)
                                        r3 = load_bf16_f32(x_ub, pb + 192, m16)
                                        T.simd.vsts(q_ub[pb], scale_pack_hif8_256(r0, r1, r2, r3, v_pre, v_inv, m32, m8), m8, dist="NORM_B8")
                                T.copy(q_ub[0 : tile_elems], cache_hf8[h_dst + off : h_dst + off + tile_elems])
                            else:
                                with T.SimdVF():
                                    z16 = T.simd.pset(16, "PAT_ALL")
                                    zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                    for zb in range(tile_elems // 64):
                                        T.simd.vsts(x_ub[zb * 64], zv, z16, dist="PK_B32")
                                for sub in range(tile_elems // 64):
                                    if sub * 64 < rem:
                                        T.copy(prompt_kv[h_src + off + sub * 64 : h_src + off + sub * 64 + 64],
                                               x_ub[sub * 64 : sub * 64 + 64])
                                with T.SimdVF():
                                    m32 = T.simd.pset(32, "PAT_ALL")
                                    m16 = T.simd.pset(16, "PAT_ALL")
                                    m8 = T.simd.pset(8, "PAT_ALL")
                                    v_pre = T.simd.vdup(pre_mul, "float32")
                                    v_inv = T.simd.vdup(inv_s, "float32")
                                    for pk in range(packs):
                                        pb = pk * PACK_COLS
                                        r0 = load_bf16_f32(x_ub, pb, m16)
                                        r1 = load_bf16_f32(x_ub, pb + 64, m16)
                                        r2 = load_bf16_f32(x_ub, pb + 128, m16)
                                        r3 = load_bf16_f32(x_ub, pb + 192, m16)
                                        T.simd.vsts(q_ub[pb], scale_pack_hif8_256(r0, r1, r2, r3, v_pre, v_inv, m32, m8), m8, dist="NORM_B8")
                                for sub in range(tile_elems // 64):
                                    if sub * 64 < rem:
                                        T.copy(q_ub[sub * 64 : sub * 64 + 64],
                                               cache_hf8[h_dst + off + sub * 64 : h_dst + off + sub * 64 + 64])

    return main


def build_programs():
    yield "hf8_quant_prompt_kv", hf8_quant_prompt_kv()
