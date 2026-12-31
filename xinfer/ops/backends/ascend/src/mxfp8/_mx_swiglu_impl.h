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
// Shared double-buffered AscendC SIMD SwiGLU + 1x128 MXFP8 quantization implementation.
#pragma once
#include "_mx_common.h"

namespace {

__simd_callee__ inline vector_f32 _mx_silu_mul_f32(
    vector_f32 g, vector_f32 u, vector_f32 v_one, vector_f32 c_max_g, vector_bool m32) {
  vector_f32 neg_g = simd_inst::vmin(simd_inst::vneg(g, m32, MODE_ZEROING), c_max_g, m32, MODE_ZEROING);
  vector_f32 e = simd_inst::vexp(neg_g, m32, MODE_ZEROING);
  vector_f32 denom = simd_inst::vadd(v_one, e, m32, MODE_ZEROING);
  vector_f32 sig = simd_inst::vdiv(g, denom, m32, MODE_ZEROING);
  return simd_inst::vmul(sig, u, m32, MODE_ZEROING);
}

__simd_callee__ inline void _mx_silu_mul_4vec(
    vector_f32 g0, vector_f32 u0, vector_f32 g1, vector_f32 u1,
    vector_f32 g2, vector_f32 u2, vector_f32 g3, vector_f32 u3,
    vector_f32& r0, vector_f32& r1, vector_f32& r2, vector_f32& r3,
    vector_f32 v_one, vector_f32 c_max_g, vector_bool m32) {
  vector_f32 ng0 = simd_inst::vmin(simd_inst::vneg(g0, m32, MODE_ZEROING), c_max_g, m32, MODE_ZEROING);
  vector_f32 ng1 = simd_inst::vmin(simd_inst::vneg(g1, m32, MODE_ZEROING), c_max_g, m32, MODE_ZEROING);
  vector_f32 ng2 = simd_inst::vmin(simd_inst::vneg(g2, m32, MODE_ZEROING), c_max_g, m32, MODE_ZEROING);
  vector_f32 ng3 = simd_inst::vmin(simd_inst::vneg(g3, m32, MODE_ZEROING), c_max_g, m32, MODE_ZEROING);
  vector_f32 e0 = simd_inst::vexp(ng0, m32, MODE_ZEROING);
  vector_f32 e1 = simd_inst::vexp(ng1, m32, MODE_ZEROING);
  vector_f32 e2 = simd_inst::vexp(ng2, m32, MODE_ZEROING);
  vector_f32 e3 = simd_inst::vexp(ng3, m32, MODE_ZEROING);
  vector_f32 d0 = simd_inst::vadd(v_one, e0, m32, MODE_ZEROING);
  vector_f32 d1 = simd_inst::vadd(v_one, e1, m32, MODE_ZEROING);
  vector_f32 d2 = simd_inst::vadd(v_one, e2, m32, MODE_ZEROING);
  vector_f32 d3 = simd_inst::vadd(v_one, e3, m32, MODE_ZEROING);
  vector_f32 s0 = simd_inst::vdiv(g0, d0, m32, MODE_ZEROING);
  vector_f32 s1 = simd_inst::vdiv(g1, d1, m32, MODE_ZEROING);
  vector_f32 s2 = simd_inst::vdiv(g2, d2, m32, MODE_ZEROING);
  vector_f32 s3 = simd_inst::vdiv(g3, d3, m32, MODE_ZEROING);
  r0 = simd_inst::vmul(s0, u0, m32, MODE_ZEROING);
  r1 = simd_inst::vmul(s1, u1, m32, MODE_ZEROING);
  r2 = simd_inst::vmul(s2, u2, m32, MODE_ZEROING);
  r3 = simd_inst::vmul(s3, u3, m32, MODE_ZEROING);
}

__simd_vf__ inline void _swiglu_mx_f32_rows_vf(
    __ubuf__ float* gu_ub, __ubuf__ uint8_t* q_ub, __ubuf__ uint32_t* s_ub,
    int32_t half_k, int32_t n_rows) {
  MX_DECLARE_QUANT_CONSTS();
  MX_SCALE_PACK_INIT(s_ub);
  vector_f32 c_max_g = simd_inst::vdup<float>(80.0f, m32, MODE_ZEROING);
  int32_t n_groups = half_k >> 7;
  for (int32_t b = 0; b < n_rows; ++b) {
    __ubuf__ float* g_ub = gu_ub + b * (2 * half_k);
    __ubuf__ float* u_ub = g_ub + half_k;
    __ubuf__ uint8_t* qr = q_ub + b * half_k;
    int32_t g = 0;
    for (; g + 1 < n_groups; g += 2) {
      int32_t o = g * 128;
      vector_f32 r0, r1, r2, r3;
      _mx_silu_mul_4vec(
          simd_inst::vlds_norm<float>(g_ub + o, 0), simd_inst::vlds_norm<float>(u_ub + o, 0),
          simd_inst::vlds_norm<float>(g_ub + o + 64, 0), simd_inst::vlds_norm<float>(u_ub + o + 64, 0),
          simd_inst::vlds_norm<float>(g_ub + o + 128, 0), simd_inst::vlds_norm<float>(u_ub + o + 128, 0),
          simd_inst::vlds_norm<float>(g_ub + o + 192, 0), simd_inst::vlds_norm<float>(u_ub + o + 192, 0),
          r0, r1, r2, r3, v_one, c_max_g, m32);
      MX_QUANT_2GROUPS256(qr + o, r0, r1, r2, r3);
    }
    if (g < n_groups) {
      int32_t o = g * 128;
      vector_f32 r0 = _mx_silu_mul_f32(simd_inst::vlds_norm<float>(g_ub + o, 0), simd_inst::vlds_norm<float>(u_ub + o, 0), v_one, c_max_g, m32);
      vector_f32 r1 = _mx_silu_mul_f32(simd_inst::vlds_norm<float>(g_ub + o + 64, 0), simd_inst::vlds_norm<float>(u_ub + o + 64, 0), v_one, c_max_g, m32);
      MX_QUANT_GROUP128(qr + o, r0, r1);
    }
  }
  MX_SCALE_PACK_FLUSH();
}

__simd_vf__ inline void _swiglu_mx_bf16_rows_vf(
    __ubuf__ bfloat16_t* gu_ub, __ubuf__ uint8_t* q_ub, __ubuf__ uint32_t* s_ub,
    int32_t half_k, int32_t n_rows) {
  MX_DECLARE_QUANT_CONSTS();
  MX_SCALE_PACK_INIT(s_ub);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  vector_f32 c_max_g = simd_inst::vdup<float>(80.0f, m32, MODE_ZEROING);
  int32_t n_groups = half_k >> 7;
  for (int32_t b = 0; b < n_rows; ++b) {
    __ubuf__ bfloat16_t* g_ub = gu_ub + b * (2 * half_k);
    __ubuf__ bfloat16_t* u_ub = g_ub + half_k;
    __ubuf__ uint8_t* qr = q_ub + b * half_k;
    int32_t g = 0;
    for (; g + 1 < n_groups; g += 2) {
      int32_t o = g * 128;
      vector_f32 r0, r1, r2, r3;
      _mx_silu_mul_4vec(
          simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(g_ub + o, 0), m16, PART_EVEN, MODE_ZEROING),
          simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(u_ub + o, 0), m16, PART_EVEN, MODE_ZEROING),
          simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(g_ub + o + 64, 0), m16, PART_EVEN, MODE_ZEROING),
          simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(u_ub + o + 64, 0), m16, PART_EVEN, MODE_ZEROING),
          simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(g_ub + o + 128, 0), m16, PART_EVEN, MODE_ZEROING),
          simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(u_ub + o + 128, 0), m16, PART_EVEN, MODE_ZEROING),
          simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(g_ub + o + 192, 0), m16, PART_EVEN, MODE_ZEROING),
          simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(u_ub + o + 192, 0), m16, PART_EVEN, MODE_ZEROING),
          r0, r1, r2, r3, v_one, c_max_g, m32);
      MX_QUANT_2GROUPS256(qr + o, r0, r1, r2, r3);
    }
    if (g < n_groups) {
      int32_t o = g * 128;
      vector_f32 g0 = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(g_ub + o, 0), m16, PART_EVEN, MODE_ZEROING);
      vector_f32 u0 = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(u_ub + o, 0), m16, PART_EVEN, MODE_ZEROING);
      vector_f32 g1 = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(g_ub + o + 64, 0), m16, PART_EVEN, MODE_ZEROING);
      vector_f32 u1 = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(u_ub + o + 64, 0), m16, PART_EVEN, MODE_ZEROING);
      MX_QUANT_GROUP128(qr + o, _mx_silu_mul_f32(g0, u0, v_one, c_max_g, m32), _mx_silu_mul_f32(g1, u1, v_one, c_max_g, m32));
    }
  }
  MX_SCALE_PACK_FLUSH();
}

__simd_vf__ inline void _swiglu_mx_f32_split_vf(
    __ubuf__ float* g_ub, __ubuf__ float* u_ub, __ubuf__ uint8_t* q_ub, __ubuf__ uint32_t* s_ub, int32_t n_groups) {
  MX_DECLARE_QUANT_CONSTS();
  MX_SCALE_PACK_INIT(s_ub);
  vector_f32 c_max_g = simd_inst::vdup<float>(80.0f, m32, MODE_ZEROING);
  for (int32_t g = 0; g < n_groups; ++g) {
    int32_t o = g * 128;
    vector_f32 r0 = _mx_silu_mul_f32(
        simd_inst::vlds_norm<float>(g_ub + o, 0), simd_inst::vlds_norm<float>(u_ub + o, 0), v_one, c_max_g, m32);
    vector_f32 r1 = _mx_silu_mul_f32(
        simd_inst::vlds_norm<float>(g_ub + o + 64, 0), simd_inst::vlds_norm<float>(u_ub + o + 64, 0),
        v_one, c_max_g, m32);
    MX_QUANT_GROUP128(q_ub + o, r0, r1);
  }
  MX_SCALE_PACK_FLUSH();
}

__simd_vf__ inline void _swiglu_mx_bf16_split_vf(
    __ubuf__ bfloat16_t* g_ub, __ubuf__ bfloat16_t* u_ub,
    __ubuf__ uint8_t* q_ub, __ubuf__ uint32_t* s_ub, int32_t n_groups) {
  MX_DECLARE_QUANT_CONSTS();
  MX_SCALE_PACK_INIT(s_ub);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  vector_f32 c_max_g = simd_inst::vdup<float>(80.0f, m32, MODE_ZEROING);
  for (int32_t g = 0; g < n_groups; ++g) {
    int32_t o = g * 128;
    vector_f32 g0 = simd_inst::vcvt<float>(
        simd_inst::vlds_unpack<bfloat16_t>(g_ub + o, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_f32 u0 = simd_inst::vcvt<float>(
        simd_inst::vlds_unpack<bfloat16_t>(u_ub + o, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_f32 g1 = simd_inst::vcvt<float>(
        simd_inst::vlds_unpack<bfloat16_t>(g_ub + o + 64, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_f32 u1 = simd_inst::vcvt<float>(
        simd_inst::vlds_unpack<bfloat16_t>(u_ub + o + 64, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_f32 r0 = _mx_silu_mul_f32(g0, u0, v_one, c_max_g, m32);
    vector_f32 r1 = _mx_silu_mul_f32(g1, u1, v_one, c_max_g, m32);
    MX_QUANT_GROUP128(q_ub + o, r0, r1);
  }
  MX_SCALE_PACK_FLUSH();
}

template <bool IS_BF16>
static inline int64_t _swiglu_row_batch(int64_t rows, int64_t half_k) {
  int64_t max_b = IS_BF16
      ? ((half_k <= 2048) ? 8 : ((half_k <= 4096) ? 6 : ((half_k <= 6144) ? 3 : ((half_k <= 11264) ? 2 : 1))))
      : ((half_k <= 2048) ? 6 : ((half_k <= 3584) ? 3 : ((half_k <= 6144) ? 2 : 1)));
  return _mx_pick_batch(rows, max_b);
}

template <bool IS_BF16>
__aicore__ inline void _swiglu_whole_row_impl(
    __gm__ uint8_t* q, __gm__ uint32_t* s, __gm__ uint8_t* gu_bytes,
    int64_t rows, int64_t half_k, int64_t batch, int64_t grid) {
  asc_init();
  __ubuf__ uint8_t* ub = (__ubuf__ uint8_t*)0;
  constexpr int32_t ELEM_B = IS_BF16 ? 2 : 4;
  int32_t hk = (int32_t)half_k;
  int32_t ng_row = hk >> 7;
  int32_t bmax = (int32_t)batch;
  int32_t gu_sz = (bmax * 2 * hk * ELEM_B + 255) & ~255;
  int32_t q_sz = (bmax * hk + 255) & ~255;
  int32_t s_sz = (bmax * ng_row * 4 + 255) & ~255;
  int32_t slot_sz = gu_sz + q_sz + s_sz;

  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
  int64_t core = (int64_t)(int32_t)block_idx;
  int32_t it = 0;
  for (int64_t r = core * batch; r < rows; r += grid * batch, ++it) {
    int32_t nr = (int32_t)((r + batch <= rows) ? batch : (rows - r));
    int32_t slot = it & 1;
    __ubuf__ uint8_t* base = ub + slot * slot_sz;
    __ubuf__ uint8_t* gu_ub = base;
    __ubuf__ uint8_t* q_ub = base + gu_sz;
    __ubuf__ uint32_t* s_ub = (__ubuf__ uint32_t*)(base + gu_sz + q_sz);
    uint32_t gu_len = (uint32_t)(nr * 2 * hk * ELEM_B);
    uint32_t q_len = (uint32_t)(nr * hk);
    uint32_t s_len = (uint32_t)(nr * ng_row * 4);

    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
    asc_copy_gm2ub_align(gu_ub, gu_bytes + r * (2 * half_k) * ELEM_B,
        1, gu_len, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (uint64_t)gu_len, gu_len);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + slot));
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + slot));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4 + slot));
    if constexpr (IS_BF16) {
      _swiglu_mx_bf16_rows_vf((__ubuf__ bfloat16_t*)gu_ub, q_ub, s_ub, hk, nr);
    } else {
      _swiglu_mx_f32_rows_vf((__ubuf__ float*)gu_ub, q_ub, s_ub, hk, nr);
    }
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(6 + slot));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(6 + slot));
    asc_copy_ub2gm_align(q + r * half_k, q_ub,
        1, q_len, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, (uint64_t)q_len, q_len);
    asc_copy_ub2gm_align((__gm__ uint8_t*)(s + r * ng_row), (__ubuf__ uint8_t*)s_ub,
        1, s_len, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, (uint64_t)s_len, s_len);
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4 + slot));
  }
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
}

template <bool IS_BF16>
__aicore__ inline void _swiglu_tiled_impl(
    __gm__ uint8_t* q, __gm__ uint32_t* s, __gm__ uint8_t* gu_bytes,
    int64_t rows, int64_t half_k, int64_t ldg, int64_t grid) {
  asc_init();
  __ubuf__ uint8_t* ub = (__ubuf__ uint8_t*)0;
  constexpr int32_t ELEM_B = IS_BF16 ? 2 : 4;
  constexpr int32_t STRIP_COLS = 4096;
  constexpr int32_t G_SZ = (STRIP_COLS * ELEM_B + 255) & ~255;
  constexpr int32_t Q_SZ = (STRIP_COLS + 255) & ~255;
  constexpr int32_t S_SZ = ((STRIP_COLS / 128) * 4 + 255) & ~255;
  constexpr int32_t SLOT_SZ = 2 * G_SZ + Q_SZ + S_SZ;

  int64_t n_groups = (half_k + 127) >> 7;
  int64_t spr = (half_k + STRIP_COLS - 1) / STRIP_COLS;
  int64_t total_tiles = rows * spr;

  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(5));
  int64_t core = (int64_t)(int32_t)block_idx;
  int32_t it = 0;
  for (int64_t tid = core; tid < total_tiles; tid += grid, ++it) {
    int64_t r = tid / spr;
    int64_t c0 = (tid % spr) * STRIP_COLS;
    int64_t rem = half_k - c0;
    int32_t cur_cols = (int32_t)((rem < STRIP_COLS) ? rem : STRIP_COLS);
    int32_t cur_groups = (cur_cols + 127) >> 7;
    int32_t slot = it & 1;
    __ubuf__ uint8_t* base = ub + slot * SLOT_SZ;
    __ubuf__ uint8_t* g_ub = base;
    __ubuf__ uint8_t* u_ub = base + G_SZ;
    __ubuf__ uint8_t* q_ub = base + 2 * G_SZ;
    __ubuf__ uint32_t* s_ub = (__ubuf__ uint32_t*)(base + 2 * G_SZ + Q_SZ);

    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
    if ((cur_cols & 127) != 0) {
      int32_t last_g_off = (cur_groups - 1) * 128;
      if constexpr (IS_BF16) {
        _mx_zero_bf16_128_vf((__ubuf__ bfloat16_t*)g_ub + last_g_off);
        _mx_zero_bf16_128_vf((__ubuf__ bfloat16_t*)u_ub + last_g_off);
      } else {
        _mx_zero_f32_128_vf((__ubuf__ float*)g_ub + last_g_off);
        _mx_zero_f32_128_vf((__ubuf__ float*)u_ub + last_g_off);
      }
      asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(7));
      asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(7));
    }
    uint32_t in_len = (uint32_t)(cur_cols * ELEM_B);
    int64_t g_gm = (r * ldg + c0) * ELEM_B;
    int64_t u_gm = (r * ldg + half_k + c0) * ELEM_B;
    asc_copy_gm2ub_align(g_ub, gu_bytes + g_gm,
        1, in_len, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (uint64_t)in_len, in_len);
    asc_copy_gm2ub_align(u_ub, gu_bytes + u_gm,
        1, in_len, 0, 0, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (uint64_t)in_len, in_len);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + slot));
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + slot));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4 + slot));
    if constexpr (IS_BF16) {
      _swiglu_mx_bf16_split_vf((__ubuf__ bfloat16_t*)g_ub, (__ubuf__ bfloat16_t*)u_ub, q_ub, s_ub, cur_groups);
    } else {
      _swiglu_mx_f32_split_vf((__ubuf__ float*)g_ub, (__ubuf__ float*)u_ub, q_ub, s_ub, cur_groups);
    }
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(slot));
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(6 + slot));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(6 + slot));
    uint32_t q_len = (uint32_t)cur_cols;
    uint32_t s_len = (uint32_t)(cur_groups * 4);
    asc_copy_ub2gm_align(q + r * half_k + c0, q_ub,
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
