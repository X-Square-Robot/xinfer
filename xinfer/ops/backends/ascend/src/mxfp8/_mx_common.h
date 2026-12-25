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
// Shared AscendC SIMD helpers for Ascend 950DT 1x128 MXFP8 vector kernels.
#pragma once
#include <stdint.h>
#include <tl_templates/ascend/common.h>

namespace {

static constexpr int MX_ERR_BUF_SIZE = 1024;
static thread_local char mx_err_buf[MX_ERR_BUF_SIZE];

static inline int64_t _mx_grid(int64_t items, int64_t batch) {
  constexpr int64_t cap = 64;
  int64_t need = (items + batch - 1) / batch;
  return need < 1 ? 1 : (need < cap ? need : cap);
}

static inline int64_t _mx_group_grid(int64_t total_groups, int64_t min_per_core) {
  constexpr int64_t cap = 64;
  int64_t need = (total_groups + min_per_core - 1) / min_per_core;
  return need < 1 ? 1 : (need < cap ? need : cap);
}

static inline int64_t _mx_pick_batch(int64_t rows, int64_t max_b) {
  if (rows <= 64 || max_b <= 1) {
    return 1;
  }
  int64_t rpc = (rows + 63) / 64;
  int64_t target = (rpc >= 8) ? max_b : ((rpc >= 4) ? (max_b < 2 ? max_b : 2) : 1);
  for (int64_t b = target; b >= 2; --b) {
    if ((rows % (64 * b)) == 0) {
      return b;
    }
  }
  return target;
}

__simd_callee__ inline vector_f32 _mx_rsqrt_newton2_vec(vector_f32 x, vector_bool m32) {
  vector_f32 half_x = simd_inst::vmul(simd_inst::vdup<float>(0.5f, m32, MODE_ZEROING), x, m32, MODE_ZEROING);
  vector_f32 c_15 = simd_inst::vdup<float>(1.5f, m32, MODE_ZEROING);
  vector_f32 c_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 y = simd_inst::vdiv(c_one, simd_inst::vsqrt(x, m32, MODE_ZEROING), m32, MODE_ZEROING);
  vector_f32 yy = simd_inst::vmul(y, y, m32, MODE_ZEROING);
  y = simd_inst::vmul(y, simd_inst::vsub(c_15, simd_inst::vmul(half_x, yy, m32, MODE_ZEROING), m32, MODE_ZEROING),
                      m32, MODE_ZEROING);
  yy = simd_inst::vmul(y, y, m32, MODE_ZEROING);
  y = simd_inst::vmul(y, simd_inst::vsub(c_15, simd_inst::vmul(half_x, yy, m32, MODE_ZEROING), m32, MODE_ZEROING),
                      m32, MODE_ZEROING);
  return y;
}

// Fast exact 1x128 e8m0_ceil quantization for one group (128 elements).
// Uses FP32 hardware vcmax + bit-carry (amax_u + 0x1FFFFF) >> 23 and returns the broadcast E8M0 scale vector.
__simd_callee__ inline vector_u32 _mx_quant_group128_ret(
    __ubuf__ uint8_t* q_dst,
    vector_f32 v0, vector_f32 v1,
    vector_bool m32,
    vector_u32 v_0x1fffff, vector_u32 v_inf_bits,
    vector_s32 v_255i, vector_u32 v_254u, vector_u32 v_253u,
    vector_f32 v_one, vector_f32 v_025f, vector_f32 v_448, vector_f32 v_m448) {
  vector_f32 af = simd_inst::vmax(simd_inst::vabs(v0, m32, MODE_ZEROING),
                                  simd_inst::vabs(v1, m32, MODE_ZEROING), m32, MODE_ZEROING);
  vector_f32 amax_f = simd_inst::vdupv(simd_inst::vcmax(af, m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
  vector_u32 amax_u = (vector_u32&)amax_f;

  vector_bool is_inf = simd_inst::vcmp_ge(amax_u, v_inf_bits, m32);
  vector_u32 exp_p = simd_inst::vshrs(simd_inst::vadd(amax_u, v_0x1fffff, m32, MODE_ZEROING), 23, m32, MODE_ZEROING);
  vector_s32 b = simd_inst::vmaxs(simd_inst::vadds((vector_s32&)exp_p, (int32_t)-8, m32, MODE_ZEROING),
                                  (int32_t)0, m32, MODE_ZEROING);
  vector_s32 e_i = simd_inst::vsel(v_255i, b, is_inf);
  vector_u32 e_u = (vector_u32&)e_i;

  vector_u32 ecl = simd_inst::vsel(v_253u, e_u, is_inf);
  vector_u32 inv_bits = simd_inst::vshls(simd_inst::vsub(v_254u, ecl, m32, MODE_ZEROING), 23, m32, MODE_ZEROING);
  vector_f32 inv_f = (vector_f32&)inv_bits;
  vector_f32 post_f = simd_inst::vsel(v_025f, v_one, is_inf);

  vector_f32 q0 = simd_inst::vmul(simd_inst::vmul(v0, inv_f, m32, MODE_ZEROING), post_f, m32, MODE_ZEROING);
  vector_f32 q1 = simd_inst::vmul(simd_inst::vmul(v1, inv_f, m32, MODE_ZEROING), post_f, m32, MODE_ZEROING);
  vector_f32 c0 = simd_inst::vmin(simd_inst::vmax(q0, v_m448, m32, MODE_ZEROING), v_448, m32, MODE_ZEROING);
  vector_f32 c1 = simd_inst::vmin(simd_inst::vmax(q1, v_m448, m32, MODE_ZEROING), v_448, m32, MODE_ZEROING);
  q0 = simd_inst::vsel(q0, c0, simd_inst::vcmp_ne(q0, q0, m32));
  q1 = simd_inst::vsel(q1, c1, simd_inst::vcmp_ne(q1, q1, m32));
  vector_fp8_e4m3fn_t f0 = asc_float2e4m3_rn_sat(q0, m32, ASC_DISPERSE_FIRST_QUARTER);
  vector_fp8_e4m3fn_t f1 = asc_float2e4m3_rn_sat(q1, m32, ASC_DISPERSE_FIRST_QUARTER);
  asc_storealign_pack_quarter((__ubuf__ uint32_t*)q_dst, (vector_u32&)f0, 0, m32);
  asc_storealign_pack_quarter((__ubuf__ uint32_t*)(q_dst + 64), (vector_u32&)f1, 0, m32);
  return e_u;
}

// Interleaved 2-group (256-element) 1x128 MXFP8 quantization without asc_scatter.
__simd_callee__ inline void _mx_quant_2groups256_ret(
    __ubuf__ uint8_t* q_dst,
    vector_f32 a0, vector_f32 a1, vector_f32 b0, vector_f32 b1,
    vector_u32& eua_out, vector_u32& eub_out,
    vector_bool m32,
    vector_u32 v_0x1fffff, vector_u32 v_inf_bits,
    vector_s32 v_255i, vector_u32 v_254u, vector_u32 v_253u,
    vector_f32 v_one, vector_f32 v_025f, vector_f32 v_448, vector_f32 v_m448) {
  vector_f32 afa = simd_inst::vmax(simd_inst::vabs(a0, m32, MODE_ZEROING),
                                   simd_inst::vabs(a1, m32, MODE_ZEROING), m32, MODE_ZEROING);
  vector_f32 afb = simd_inst::vmax(simd_inst::vabs(b0, m32, MODE_ZEROING),
                                   simd_inst::vabs(b1, m32, MODE_ZEROING), m32, MODE_ZEROING);
  vector_f32 red_a = simd_inst::vcmax(afa, m32, MODE_ZEROING);
  vector_f32 red_b = simd_inst::vcmax(afb, m32, MODE_ZEROING);
  vector_f32 amax_fa = simd_inst::vdupv(red_a, m32, POS_LOWEST, MODE_ZEROING);
  vector_f32 amax_fb = simd_inst::vdupv(red_b, m32, POS_LOWEST, MODE_ZEROING);
  vector_u32 amax_a = (vector_u32&)amax_fa;
  vector_u32 amax_b = (vector_u32&)amax_fb;

  vector_bool inf_a = simd_inst::vcmp_ge(amax_a, v_inf_bits, m32);
  vector_bool inf_b = simd_inst::vcmp_ge(amax_b, v_inf_bits, m32);
  vector_u32 ep_a = simd_inst::vshrs(simd_inst::vadd(amax_a, v_0x1fffff, m32, MODE_ZEROING), 23, m32, MODE_ZEROING);
  vector_u32 ep_b = simd_inst::vshrs(simd_inst::vadd(amax_b, v_0x1fffff, m32, MODE_ZEROING), 23, m32, MODE_ZEROING);
  vector_s32 ba = simd_inst::vmaxs(simd_inst::vadds((vector_s32&)ep_a, (int32_t)-8, m32, MODE_ZEROING), (int32_t)0, m32, MODE_ZEROING);
  vector_s32 bb = simd_inst::vmaxs(simd_inst::vadds((vector_s32&)ep_b, (int32_t)-8, m32, MODE_ZEROING), (int32_t)0, m32, MODE_ZEROING);
  vector_s32 eia = simd_inst::vsel(v_255i, ba, inf_a);
  vector_s32 eib = simd_inst::vsel(v_255i, bb, inf_b);
  vector_u32 eua = (vector_u32&)eia;
  vector_u32 eub = (vector_u32&)eib;
  eua_out = eua;
  eub_out = eub;

  vector_u32 inv_ba = simd_inst::vshls(simd_inst::vsub(v_254u, simd_inst::vsel(v_253u, eua, inf_a), m32, MODE_ZEROING), 23, m32, MODE_ZEROING);
  vector_u32 inv_bb = simd_inst::vshls(simd_inst::vsub(v_254u, simd_inst::vsel(v_253u, eub, inf_b), m32, MODE_ZEROING), 23, m32, MODE_ZEROING);
  vector_f32 inv_a = (vector_f32&)inv_ba;
  vector_f32 inv_b = (vector_f32&)inv_bb;
  vector_f32 post_a = simd_inst::vsel(v_025f, v_one, inf_a);
  vector_f32 post_b = simd_inst::vsel(v_025f, v_one, inf_b);

  vector_f32 qa0 = simd_inst::vmul(simd_inst::vmul(a0, inv_a, m32, MODE_ZEROING), post_a, m32, MODE_ZEROING);
  vector_f32 qa1 = simd_inst::vmul(simd_inst::vmul(a1, inv_a, m32, MODE_ZEROING), post_a, m32, MODE_ZEROING);
  vector_f32 ca0 = simd_inst::vmin(simd_inst::vmax(qa0, v_m448, m32, MODE_ZEROING), v_448, m32, MODE_ZEROING);
  vector_f32 ca1 = simd_inst::vmin(simd_inst::vmax(qa1, v_m448, m32, MODE_ZEROING), v_448, m32, MODE_ZEROING);
  qa0 = simd_inst::vsel(qa0, ca0, simd_inst::vcmp_ne(qa0, qa0, m32));
  qa1 = simd_inst::vsel(qa1, ca1, simd_inst::vcmp_ne(qa1, qa1, m32));
  vector_fp8_e4m3fn_t fa0 = asc_float2e4m3_rn_sat(qa0, m32, ASC_DISPERSE_FIRST_QUARTER);
  vector_fp8_e4m3fn_t fa1 = asc_float2e4m3_rn_sat(qa1, m32, ASC_DISPERSE_FIRST_QUARTER);
  asc_storealign_pack_quarter((__ubuf__ uint32_t*)q_dst, (vector_u32&)fa0, 0, m32);
  asc_storealign_pack_quarter((__ubuf__ uint32_t*)(q_dst + 64), (vector_u32&)fa1, 0, m32);

  vector_f32 qb0 = simd_inst::vmul(simd_inst::vmul(b0, inv_b, m32, MODE_ZEROING), post_b, m32, MODE_ZEROING);
  vector_f32 qb1 = simd_inst::vmul(simd_inst::vmul(b1, inv_b, m32, MODE_ZEROING), post_b, m32, MODE_ZEROING);
  vector_f32 cb0 = simd_inst::vmin(simd_inst::vmax(qb0, v_m448, m32, MODE_ZEROING), v_448, m32, MODE_ZEROING);
  vector_f32 cb1 = simd_inst::vmin(simd_inst::vmax(qb1, v_m448, m32, MODE_ZEROING), v_448, m32, MODE_ZEROING);
  qb0 = simd_inst::vsel(qb0, cb0, simd_inst::vcmp_ne(qb0, qb0, m32));
  qb1 = simd_inst::vsel(qb1, cb1, simd_inst::vcmp_ne(qb1, qb1, m32));
  vector_fp8_e4m3fn_t fb0 = asc_float2e4m3_rn_sat(qb0, m32, ASC_DISPERSE_FIRST_QUARTER);
  vector_fp8_e4m3fn_t fb1 = asc_float2e4m3_rn_sat(qb1, m32, ASC_DISPERSE_FIRST_QUARTER);
  asc_storealign_pack_quarter((__ubuf__ uint32_t*)(q_dst + 128), (vector_u32&)fb0, 0, m32);
  asc_storealign_pack_quarter((__ubuf__ uint32_t*)(q_dst + 192), (vector_u32&)fb1, 0, m32);
}

#define MX_DECLARE_QUANT_CONSTS()                                                        \
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);                                        \
  vector_u32 vzero_u = simd_inst::vdup<uint32_t>(0u, m32, MODE_ZEROING);                 \
  vector_s32 v_lane = simd_inst::vci((int32_t)0, INC_ORDER);                             \
  vector_u32 v_0x1fffff = simd_inst::vdup<uint32_t>(0x1FFFFFu, m32, MODE_ZEROING);       \
  vector_u32 v_inf_bits = simd_inst::vdup<uint32_t>(0x7F800000u, m32, MODE_ZEROING);     \
  vector_s32 v_255i = simd_inst::vdup<int32_t>(255, m32, MODE_ZEROING);                  \
  vector_u32 v_254u = simd_inst::vdup<uint32_t>(254u, m32, MODE_ZEROING);                \
  vector_u32 v_253u = simd_inst::vdup<uint32_t>(253u, m32, MODE_ZEROING);                \
  vector_f32 v_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);                    \
  vector_f32 v_025f = simd_inst::vdup<float>(0.25f, m32, MODE_ZEROING);                  \
  vector_f32 v_448 = simd_inst::vdup<float>(448.0f, m32, MODE_ZEROING);                  \
  vector_f32 v_m448 = simd_inst::vdup<float>(-448.0f, m32, MODE_ZEROING);                \
  vector_u32 v_0101 = simd_inst::vdup<uint32_t>(0x01010101u, m32, MODE_ZEROING)

#define MX_SCALE_PACK_INIT(s_base)                                                       \
  vector_u32 _mx_spack = vzero_u;                                                        \
  int32_t _mx_spos = 0;                                                                  \
  __ubuf__ uint32_t* _mx_scur = (s_base)

#define MX_SCALE_PACK_PUSH(e_vec)                                                        \
  do {                                                                                   \
    _mx_spack = simd_inst::vsel((e_vec), _mx_spack, simd_inst::vcmps_eq(v_lane, _mx_spos, m32)); \
    if (++_mx_spos == 64) {                                                              \
      simd_inst::vsts_norm<uint32_t>(                                                    \
          simd_inst::vmul(_mx_spack, v_0101, m32, MODE_ZEROING), _mx_scur, 0, m32);      \
      _mx_scur += 64;                                                                    \
      _mx_spos = 0;                                                                      \
    }                                                                                    \
  } while (0)

#define MX_SCALE_PACK_FLUSH()                                                            \
  do {                                                                                   \
    if (_mx_spos > 0) {                                                                  \
      vector_bool _mx_mrem = simd_inst::vcmps_lt(v_lane, _mx_spos, m32);                 \
      simd_inst::vsts_norm<uint32_t>(                                                    \
          simd_inst::vmul(_mx_spack, v_0101, m32, MODE_ZEROING), _mx_scur, 0, _mx_mrem); \
      _mx_spos = 0;                                                                      \
    }                                                                                    \
  } while (0)

#define MX_QUANT_GROUP128(q_dst, v0, v1)                                                 \
  do {                                                                                   \
    vector_u32 _mx_eg = _mx_quant_group128_ret(                                          \
        (q_dst), (v0), (v1), m32, v_0x1fffff, v_inf_bits, v_255i, v_254u, v_253u,        \
        v_one, v_025f, v_448, v_m448);                                                   \
    MX_SCALE_PACK_PUSH(_mx_eg);                                                          \
  } while (0)

#define MX_QUANT_2GROUPS256(q_dst, a0, a1, b0, b1)                                       \
  do {                                                                                   \
    vector_u32 _mx_ea, _mx_eb;                                                           \
    _mx_quant_2groups256_ret(                                                            \
        (q_dst), (a0), (a1), (b0), (b1), _mx_ea, _mx_eb, m32, v_0x1fffff, v_inf_bits,    \
        v_255i, v_254u, v_253u, v_one, v_025f, v_448, v_m448);                           \
    MX_SCALE_PACK_PUSH(_mx_ea);                                                          \
    MX_SCALE_PACK_PUSH(_mx_eb);                                                          \
  } while (0)

__simd_vf__ inline void _mx_zero_f32_128_vf(__ubuf__ float* dst) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_f32 zv = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  simd_inst::vsts_norm<float>(zv, dst, 0, m32);
  simd_inst::vsts_norm<float>(zv, dst + 64, 0, m32);
}

__simd_vf__ inline void _mx_zero_bf16_128_vf(__ubuf__ bfloat16_t* dst) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  vector_bf16 zv = simd_inst::vcvt<bfloat16_t>(
      simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING), m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
  simd_inst::vsts_pack_b32(zv, dst, 0, m16);
  simd_inst::vsts_pack_b32(zv, dst + 64, 0, m16);
}

}  // namespace
