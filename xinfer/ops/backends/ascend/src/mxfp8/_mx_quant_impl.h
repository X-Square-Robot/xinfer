// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.
//
// Shared double-buffered AscendC SIMD 1x128 MXFP8 quantization implementation.
#pragma once
#include "_mx_common.h"

namespace {

__simd_vf__ inline void _mx_quant_bf16_groups_vf(
    __ubuf__ bfloat16_t* x_ub, __ubuf__ uint8_t* q_ub, __ubuf__ uint32_t* s_ub, int32_t n_groups) {
  MX_DECLARE_QUANT_CONSTS();
  MX_SCALE_PACK_INIT(s_ub);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  for (int32_t g = 0; g < n_groups; ++g) {
    int32_t o = g * 128;
    vector_f32 v0 = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(x_ub + o, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_f32 v1 = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(x_ub + o + 64, 0), m16, PART_EVEN, MODE_ZEROING);
    MX_QUANT_GROUP128(q_ub + o, v0, v1);
  }
  MX_SCALE_PACK_FLUSH();
}

__simd_vf__ inline void _mx_quant_f32_groups_vf(
    __ubuf__ float* x_ub, __ubuf__ uint8_t* q_ub, __ubuf__ uint32_t* s_ub, int32_t n_groups) {
  MX_DECLARE_QUANT_CONSTS();
  MX_SCALE_PACK_INIT(s_ub);
  for (int32_t g = 0; g < n_groups; ++g) {
    int32_t o = g * 128;
    MX_QUANT_GROUP128(q_ub + o, simd_inst::vlds_norm<float>(x_ub + o, 0), simd_inst::vlds_norm<float>(x_ub + o + 64, 0));
  }
  MX_SCALE_PACK_FLUSH();
}

template <bool IS_BF16>
__aicore__ inline void _mx_quant_impl(
    __gm__ uint8_t* q, __gm__ uint32_t* s, __gm__ uint8_t* x_bytes,
    int64_t rows, int64_t k, int64_t ldx, int64_t grid) {
  asc_init();
  __ubuf__ uint8_t* ub = (__ubuf__ uint8_t*)0;
  constexpr int32_t ELEM_B = IS_BF16 ? 2 : 4;
  constexpr int32_t TILE_GROUPS = IS_BF16 ? 128 : 96;
  constexpr int32_t X_SZ = (TILE_GROUPS * 128 * ELEM_B + 255) & ~255;
  constexpr int32_t Q_SZ = (TILE_GROUPS * 128 + 255) & ~255;
  constexpr int32_t S_SZ = (TILE_GROUPS * 4 + 255) & ~255;
  constexpr int32_t SLOT_SZ = X_SZ + Q_SZ + S_SZ;

  int64_t core = (int64_t)(int32_t)block_idx;
  if (ldx == k && (k & 127) == 0) {
    int64_t total_groups = (rows * k) >> 7;
    int64_t g0 = (core * total_groups) / grid;
    int64_t g1 = ((core + 1) * total_groups) / grid;
    int64_t my_groups = g1 - g0;
    if (my_groups <= 0) {
      return;
    }
    int32_t step_g = (my_groups <= 128) ? 64 : TILE_GROUPS;
    if (step_g > TILE_GROUPS) {
      step_g = TILE_GROUPS;
    }
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
    int32_t it = 0;
    for (int64_t p = 0; p < my_groups; p += step_g, ++it) {
      int32_t ng = (int32_t)((p + step_g <= my_groups) ? step_g : (my_groups - p));
      int32_t slot = it & 1;
      __ubuf__ uint8_t* base = ub + slot * SLOT_SZ;
      __ubuf__ uint8_t* x_ub = base;
      __ubuf__ uint8_t* q_ub = base + X_SZ;
      __ubuf__ uint32_t* s_ub = (__ubuf__ uint32_t*)(base + X_SZ + Q_SZ);
      int64_t g_idx = g0 + p;
      uint32_t x_len = (uint32_t)(ng * 128 * ELEM_B);
      uint32_t q_len = (uint32_t)(ng * 128);
      uint32_t s_len = (uint32_t)(ng * 4);

      asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
      asc_copy_gm2ub_align(x_ub, x_bytes + g_idx * 128 * ELEM_B,
          1, x_len, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (uint64_t)x_len, x_len);
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + slot));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + slot));
      asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4 + slot));
      if constexpr (IS_BF16) {
        _mx_quant_bf16_groups_vf((__ubuf__ bfloat16_t*)x_ub, q_ub, s_ub, ng);
      } else {
        _mx_quant_f32_groups_vf((__ubuf__ float*)x_ub, q_ub, s_ub, ng);
      }
      asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(6 + slot));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(6 + slot));
      asc_copy_ub2gm_align(q + g_idx * 128, q_ub,
          1, q_len, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, (uint64_t)q_len, q_len);
      asc_copy_ub2gm_align((__gm__ uint8_t*)(s + g_idx), (__ubuf__ uint8_t*)s_ub,
          1, s_len, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, (uint64_t)s_len, s_len);
      asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4 + slot));
    }
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
    return;
  }

  int64_t n_groups = (k + 127) >> 7;
  int64_t strip_cols = (int64_t)TILE_GROUPS * 128;
  int64_t strips_per_row = (k + strip_cols - 1) / strip_cols;
  int64_t total_tiles = rows * strips_per_row;
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
  int32_t it = 0;
  for (int64_t tid = core; tid < total_tiles; tid += grid, ++it) {
    int64_t r = tid / strips_per_row;
    int64_t c0 = (tid % strips_per_row) * strip_cols;
    int64_t rem = k - c0;
    int32_t cur_cols = (int32_t)((rem < strip_cols) ? rem : strip_cols);
    int32_t cur_groups = (cur_cols + 127) >> 7;
    int32_t slot = it & 1;
    __ubuf__ uint8_t* base = ub + slot * SLOT_SZ;
    __ubuf__ uint8_t* x_ub = base;
    __ubuf__ uint8_t* q_ub = base + X_SZ;
    __ubuf__ uint32_t* s_ub = (__ubuf__ uint32_t*)(base + X_SZ + Q_SZ);

    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
    if ((cur_cols & 127) != 0) {
      int32_t last_g_off = (cur_groups - 1) * 128;
      if constexpr (IS_BF16) {
        _mx_zero_bf16_128_vf((__ubuf__ bfloat16_t*)x_ub + last_g_off);
      } else {
        _mx_zero_f32_128_vf((__ubuf__ float*)x_ub + last_g_off);
      }
      asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(7));
      asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(7));
    }
    uint32_t x_len = (uint32_t)(cur_cols * ELEM_B);
    asc_copy_gm2ub_align(x_ub, x_bytes + (r * ldx + c0) * ELEM_B,
        1, x_len, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (uint64_t)x_len, x_len);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + slot));
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + slot));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4 + slot));
    if constexpr (IS_BF16) {
      _mx_quant_bf16_groups_vf((__ubuf__ bfloat16_t*)x_ub, q_ub, s_ub, cur_groups);
    } else {
      _mx_quant_f32_groups_vf((__ubuf__ float*)x_ub, q_ub, s_ub, cur_groups);
    }
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(6 + slot));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(6 + slot));
    uint32_t q_len = (uint32_t)cur_cols;
    uint32_t s_len = (uint32_t)(cur_groups * 4);
    asc_copy_ub2gm_align(q + r * k + c0, q_ub,
        1, q_len, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, (uint64_t)q_len, q_len);
    asc_copy_ub2gm_align((__gm__ uint8_t*)(s + r * n_groups + (c0 >> 7)), (__ubuf__ uint8_t*)s_ub,
        1, s_len, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, (uint64_t)s_len, s_len);
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4 + slot));
  }
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}

}  // namespace
