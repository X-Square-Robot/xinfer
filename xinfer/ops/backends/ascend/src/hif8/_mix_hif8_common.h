#pragma once
#include <stdint.h>
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/gemm.h>

namespace {

static constexpr int HF8_MIX_ERR_BUF_SIZE = 1024;
static thread_local char hf8_mix_err_buf[HF8_MIX_ERR_BUF_SIZE];

static constexpr int64_t HF8_FLAG_AIV_GATE = 5;
static constexpr int64_t HF8_FLAG_AIV_INTER = 6;
static constexpr int64_t HF8_FLAG_AIC_INTER = 7;
static constexpr uint64_t HF8_SYNC_L0C_TO_UB = 0;
static constexpr uint64_t HF8_SYNC_AIV_TO_AIC = 4;
static constexpr uint64_t HF8_SYNC_AIC_TO_AIV = 5;

__simd_callee__ inline vector_hifloat8_t _mix_clamp_float2hif8(vector_f32 v, vector_bool m32) {
  vector_f32 c_hi = simd_inst::vdup<float>(32768.0f, m32, MODE_ZEROING);
  vector_f32 c_lo = simd_inst::vdup<float>(-32768.0f, m32, MODE_ZEROING);
  return asc_float2hif8_rna_sat(
      simd_inst::vmin(simd_inst::vmax(v, c_lo, m32, MODE_ZEROING), c_hi, m32, MODE_ZEROING),
      m32, ASC_DISPERSE_FIRST_QUARTER);
}

__aicore__ inline void _mix_safe_inv_scale(float s_val, float& pre_mul, float& inv_s) {
  if (s_val <= 0.0f) {
    pre_mul = 1.0f;
    inv_s = 0.0f;
  } else if (s_val < 0x1.0p-126f) {
    pre_mul = 0x1.0p64f;
    inv_s = 1.0f / (s_val * 0x1.0p64f);
  } else {
    pre_mul = 1.0f;
    inv_s = 1.0f / s_val;
  }
}

__simd_callee__ inline vector_f32 _mix_rsqrt_newton2_vec(vector_f32 x, vector_bool m32) {
  vector_f32 half_x = simd_inst::vmul(simd_inst::vdup<float>(0.5f, m32, MODE_ZEROING), x, m32, MODE_ZEROING);
  vector_f32 c_15 = simd_inst::vdup<float>(1.5f, m32, MODE_ZEROING);
  vector_f32 c_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 y = simd_inst::vdiv(c_one, simd_inst::vsqrt(x, m32, MODE_ZEROING), m32, MODE_ZEROING);
  vector_f32 yy = simd_inst::vmul(y, y, m32, MODE_ZEROING);
  y = simd_inst::vmul(
      y, simd_inst::vsub(c_15, simd_inst::vmul(half_x, yy, m32, MODE_ZEROING), m32, MODE_ZEROING),
      m32, MODE_ZEROING);
  yy = simd_inst::vmul(y, y, m32, MODE_ZEROING);
  y = simd_inst::vmul(
      y, simd_inst::vsub(c_15, simd_inst::vmul(half_x, yy, m32, MODE_ZEROING), m32, MODE_ZEROING),
      m32, MODE_ZEROING);
  return y;
}

__simd_callee__ inline void _mix_quant_f32_to_hf8_chunk(
    __ubuf__ hifloat8_t* dst, vector_f32 y, vector_f32 vinv, vector_f32 vpre, vector_bool m32) {
  vector_f32 ys = simd_inst::vmul(simd_inst::vmul(y, vinv, m32, MODE_ZEROING), vpre, m32, MODE_ZEROING);
  vector_hifloat8_t h = _mix_clamp_float2hif8(ys, m32);
  asc_storealign_pack_quarter((__ubuf__ uint32_t*)dst, (vector_u32&)h, 0, m32);
}

__simd_vf__ inline void _mix_quant_bf16_chunks_vf(
    __ubuf__ bfloat16_t* x_ub, __ubuf__ hifloat8_t* q_ub, int32_t chunks, float inv_s, float pre_mul) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  vector_f32 vinv = simd_inst::vdup<float>(inv_s, m32, MODE_ZEROING);
  vector_f32 vpre = simd_inst::vdup<float>(pre_mul, m32, MODE_ZEROING);
  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 xf = simd_inst::vcvt<float>(
        simd_inst::vlds_unpack<bfloat16_t>(x_ub + i * 64, 0), m16, PART_EVEN, MODE_ZEROING);
    _mix_quant_f32_to_hf8_chunk(q_ub + i * 64, xf, vinv, vpre, m32);
  }
}

// L0C->UB SwiGLU + asc_float2hif8_rna_sat: acc_ub[nr, 128] float ([gate_64 | up_64]) -> hid_ub[nr, 64] hifloat8_t.
__simd_vf__ inline void _mix_swiglu_l0c_to_hf8_64_vf(
    __ubuf__ float* acc_ub, __ubuf__ hifloat8_t* hid_ub, int32_t nr,
    float comb_gu_s, float inv_dn_s, float pre_dn_s) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_f32 c_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 c_max_g = simd_inst::vdup<float>(80.0f, m32, MODE_ZEROING);
  vector_f32 vcomb = simd_inst::vdup<float>(comb_gu_s, m32, MODE_ZEROING);
  vector_f32 vinv = simd_inst::vdup<float>(inv_dn_s, m32, MODE_ZEROING);
  vector_f32 vpre = simd_inst::vdup<float>(pre_dn_s, m32, MODE_ZEROING);
  for (int32_t r = 0; r < nr; ++r) {
    vector_f32 g = simd_inst::vmul(simd_inst::vlds_norm<float>(acc_ub + r * 128, 0), vcomb, m32, MODE_ZEROING);
    vector_f32 u = simd_inst::vmul(simd_inst::vlds_norm<float>(acc_ub + r * 128 + 64, 0), vcomb, m32, MODE_ZEROING);
    vector_f32 ag = simd_inst::vmin(simd_inst::vabs(g, m32, MODE_ZEROING), c_max_g, m32, MODE_ZEROING);
    vector_f32 e = simd_inst::vexp(simd_inst::vneg(ag, m32, MODE_ZEROING), m32, MODE_ZEROING);
    vector_f32 inv_denom = simd_inst::vdiv(c_one, simd_inst::vadd(c_one, e, m32, MODE_ZEROING), m32, MODE_ZEROING);
    vector_bool neg_g = simd_inst::vcmps_lt(g, 0.0f, m32);
    vector_f32 ge = simd_inst::vmul(g, e, m32, MODE_ZEROING);
    vector_f32 num;
    asc_select(num, ge, g, neg_g);
    vector_f32 act = simd_inst::vmul(simd_inst::vmul(num, inv_denom, m32, MODE_ZEROING), u, m32, MODE_ZEROING);
    _mix_quant_f32_to_hf8_chunk(hid_ub + r * 64, act, vinv, vpre, m32);
  }
}

// Layer-0 initial asymmetry: modulated_rms_norm(h, m0) -> gated_residual_modulated_rms_norm_quant(h, br, pg, m1).
__simd_vf__ inline void _mix_adarms_layer0_init_hf8_vf(
    __ubuf__ bfloat16_t* h_ub, __ubuf__ float* m0_ub, __ubuf__ float* m1_ub, __ubuf__ float* xf_ub,
    __ubuf__ bfloat16_t* rout_ub, __ubuf__ bfloat16_t* gout_ub, __ubuf__ hifloat8_t* q_ub,
    float eps, float inv_d, float inv_s, float pre_mul, int32_t write_gate) {
  constexpr int32_t cols = 1024;
  constexpr int32_t chunks = cols >> 6;
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  vector_f32 c_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 v_inv_n = simd_inst::vdup<float>(inv_d, m32, MODE_ZEROING);
  vector_f32 veps = simd_inst::vdup<float>(eps, m32, MODE_ZEROING);
  vector_f32 ss0 = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);

  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 hv = simd_inst::vcvt<float>(
        simd_inst::vlds_unpack<bfloat16_t>(h_ub + i * 64, 0), m16, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_norm<float>(hv, xf_ub + i * 64, 0, m32);
    ss0 = simd_inst::vadd(ss0, simd_inst::vmul(hv, hv, m32, MODE_ZEROING), m32, MODE_ZEROING);
  }
  vector_f32 msq0 = simd_inst::vmul(
      simd_inst::vdupv(simd_inst::vcadd(ss0, m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING),
      v_inv_n, m32, MODE_ZEROING);
  vector_f32 rstd0 = _mix_rsqrt_newton2_vec(simd_inst::vadd(msq0, veps, m32, MODE_ZEROING), m32);
  simd_inst::mem_bar(VST_VLD);

  __ubuf__ float* sc0_ub = m0_ub;
  __ubuf__ float* sh0_ub = m0_ub + cols;
  __ubuf__ float* gt0_ub = m0_ub + 2 * cols;
  vector_f32 ss1 = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 hf = simd_inst::vlds_norm<float>(xf_ub + i * 64, 0);
    vector_f32 sc0 = simd_inst::vlds_norm<float>(sc0_ub + i * 64, 0);
    vector_f32 sh0 = simd_inst::vlds_norm<float>(sh0_ub + i * 64, 0);
    vector_f32 gt0 = simd_inst::vlds_norm<float>(gt0_ub + i * 64, 0);
    vector_f32 n0 = simd_inst::vadd(
        simd_inst::vmul(simd_inst::vmul(hf, rstd0, m32, MODE_ZEROING),
                        simd_inst::vadd(c_one, sc0, m32, MODE_ZEROING), m32, MODE_ZEROING),
        sh0, m32, MODE_ZEROING);
    vector_bf16 n0_b = simd_inst::vcvt<bfloat16_t>(n0, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_bf16 g0_b = simd_inst::vcvt<bfloat16_t>(gt0, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_f32 n0_f = simd_inst::vcvt<float>(n0_b, m16, PART_EVEN, MODE_ZEROING);
    vector_f32 g0_f = simd_inst::vcvt<float>(g0_b, m16, PART_EVEN, MODE_ZEROING);
    vector_bf16 prod = simd_inst::vcvt<bfloat16_t>(
        simd_inst::vmul(n0_f, g0_f, m32, MODE_ZEROING), m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_f32 pf = simd_inst::vcvt<float>(prod, m16, PART_EVEN, MODE_ZEROING);
    vector_bf16 r1_b = simd_inst::vcvt<bfloat16_t>(
        simd_inst::vadd(hf, pf, m32, MODE_ZEROING), m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(r1_b, rout_ub + i * 64, 0, m16);
    vector_f32 r1_f = simd_inst::vcvt<float>(r1_b, m16, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_norm<float>(r1_f, xf_ub + i * 64, 0, m32);
    ss1 = simd_inst::vadd(ss1, simd_inst::vmul(r1_f, r1_f, m32, MODE_ZEROING), m32, MODE_ZEROING);
  }
  vector_f32 msq1 = simd_inst::vmul(
      simd_inst::vdupv(simd_inst::vcadd(ss1, m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING),
      v_inv_n, m32, MODE_ZEROING);
  vector_f32 rstd1 = _mix_rsqrt_newton2_vec(simd_inst::vadd(msq1, veps, m32, MODE_ZEROING), m32);
  simd_inst::mem_bar(VST_VLD);

  __ubuf__ float* sc1_ub = m1_ub;
  __ubuf__ float* sh1_ub = m1_ub + cols;
  __ubuf__ float* gt1_ub = m1_ub + 2 * cols;
  vector_f32 vinv = simd_inst::vdup<float>(inv_s, m32, MODE_ZEROING);
  vector_f32 vpre = simd_inst::vdup<float>(pre_mul, m32, MODE_ZEROING);
  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 r1_f = simd_inst::vlds_norm<float>(xf_ub + i * 64, 0);
    vector_f32 sc1 = simd_inst::vlds_norm<float>(sc1_ub + i * 64, 0);
    vector_f32 sh1 = simd_inst::vlds_norm<float>(sh1_ub + i * 64, 0);
    vector_f32 y = simd_inst::vadd(
        simd_inst::vmul(simd_inst::vmul(r1_f, rstd1, m32, MODE_ZEROING),
                        simd_inst::vadd(c_one, sc1, m32, MODE_ZEROING), m32, MODE_ZEROING),
        sh1, m32, MODE_ZEROING);
    vector_bf16 nb = simd_inst::vcvt<bfloat16_t>(y, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_f32 nf = simd_inst::vcvt<float>(nb, m16, PART_EVEN, MODE_ZEROING);
    _mix_quant_f32_to_hf8_chunk(q_ub + i * 64, nf, vinv, vpre, m32);
    if (write_gate) {
      vector_f32 gt1 = simd_inst::vlds_norm<float>(gt1_ub + i * 64, 0);
      vector_bf16 gb = simd_inst::vcvt<bfloat16_t>(gt1, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
      simd_inst::vsts_pack_b32(gb, gout_ub + i * 64, 0, m16);
    }
  }
}

__simd_vf__ inline void _mix_adarms_double_hf8_vf(
    __ubuf__ bfloat16_t* res_ub, __ubuf__ bfloat16_t* br_ub, __ubuf__ bfloat16_t* pg_ub,
    __ubuf__ float* m1_ub, __ubuf__ float* m2_ub, __ubuf__ float* xf_ub,
    __ubuf__ bfloat16_t* rout_ub, __ubuf__ bfloat16_t* gout_ub, __ubuf__ hifloat8_t* q_ub,
    float eps, float inv_d, float inv_s, float pre_mul, int32_t write_gate) {
  constexpr int32_t cols = 1024;
  constexpr int32_t chunks = cols >> 6;
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  __ubuf__ float* sc1_ub = m1_ub;
  __ubuf__ float* sh1_ub = m1_ub + cols;
  __ubuf__ float* gt1_ub = m1_ub + 2 * cols;
  __ubuf__ float* sc2_ub = m2_ub;
  __ubuf__ float* sh2_ub = m2_ub + cols;
  __ubuf__ float* gt2_ub = m2_ub + 2 * cols;
  vector_f32 c_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 v_inv_n = simd_inst::vdup<float>(inv_d, m32, MODE_ZEROING);
  vector_f32 veps = simd_inst::vdup<float>(eps, m32, MODE_ZEROING);
  vector_f32 ss1 = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);

  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 rv = simd_inst::vcvt<float>(
        simd_inst::vlds_unpack<bfloat16_t>(res_ub + i * 64, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_f32 bv = simd_inst::vcvt<float>(
        simd_inst::vlds_unpack<bfloat16_t>(br_ub + i * 64, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_f32 gv = simd_inst::vcvt<float>(
        simd_inst::vlds_unpack<bfloat16_t>(pg_ub + i * 64, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_bf16 prod = simd_inst::vcvt<bfloat16_t>(
        simd_inst::vmul(bv, gv, m32, MODE_ZEROING), m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_f32 pf = simd_inst::vcvt<float>(prod, m16, PART_EVEN, MODE_ZEROING);
    vector_bf16 r1_b = simd_inst::vcvt<bfloat16_t>(
        simd_inst::vadd(rv, pf, m32, MODE_ZEROING), m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_f32 r1_f = simd_inst::vcvt<float>(r1_b, m16, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_norm<float>(r1_f, xf_ub + i * 64, 0, m32);
    ss1 = simd_inst::vadd(ss1, simd_inst::vmul(r1_f, r1_f, m32, MODE_ZEROING), m32, MODE_ZEROING);
  }
  vector_f32 msq1 = simd_inst::vmul(
      simd_inst::vdupv(simd_inst::vcadd(ss1, m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING),
      v_inv_n, m32, MODE_ZEROING);
  vector_f32 rstd1 = _mix_rsqrt_newton2_vec(simd_inst::vadd(msq1, veps, m32, MODE_ZEROING), m32);
  simd_inst::mem_bar(VST_VLD);

  vector_f32 ss2 = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 r1_f = simd_inst::vlds_norm<float>(xf_ub + i * 64, 0);
    vector_f32 sc1 = simd_inst::vlds_norm<float>(sc1_ub + i * 64, 0);
    vector_f32 sh1 = simd_inst::vlds_norm<float>(sh1_ub + i * 64, 0);
    vector_f32 gt1 = simd_inst::vlds_norm<float>(gt1_ub + i * 64, 0);
    vector_f32 n1 = simd_inst::vadd(
        simd_inst::vmul(simd_inst::vmul(r1_f, rstd1, m32, MODE_ZEROING),
                        simd_inst::vadd(c_one, sc1, m32, MODE_ZEROING), m32, MODE_ZEROING),
        sh1, m32, MODE_ZEROING);
    vector_bf16 n1_b = simd_inst::vcvt<bfloat16_t>(n1, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_bf16 gt1_b = simd_inst::vcvt<bfloat16_t>(gt1, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_f32 n1_f = simd_inst::vcvt<float>(n1_b, m16, PART_EVEN, MODE_ZEROING);
    vector_f32 gt1_f = simd_inst::vcvt<float>(gt1_b, m16, PART_EVEN, MODE_ZEROING);
    vector_bf16 prod2 = simd_inst::vcvt<bfloat16_t>(
        simd_inst::vmul(n1_f, gt1_f, m32, MODE_ZEROING), m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_f32 prod2_f = simd_inst::vcvt<float>(prod2, m16, PART_EVEN, MODE_ZEROING);
    vector_bf16 r2_b = simd_inst::vcvt<bfloat16_t>(
        simd_inst::vadd(r1_f, prod2_f, m32, MODE_ZEROING), m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(r2_b, rout_ub + i * 64, 0, m16);
    vector_f32 r2_f = simd_inst::vcvt<float>(r2_b, m16, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_norm<float>(r2_f, xf_ub + i * 64, 0, m32);
    ss2 = simd_inst::vadd(ss2, simd_inst::vmul(r2_f, r2_f, m32, MODE_ZEROING), m32, MODE_ZEROING);
    if (write_gate) {
      vector_f32 gt2 = simd_inst::vlds_norm<float>(gt2_ub + i * 64, 0);
      vector_bf16 gt2_b = simd_inst::vcvt<bfloat16_t>(gt2, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
      simd_inst::vsts_pack_b32(gt2_b, gout_ub + i * 64, 0, m16);
    }
  }
  vector_f32 msq2 = simd_inst::vmul(
      simd_inst::vdupv(simd_inst::vcadd(ss2, m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING),
      v_inv_n, m32, MODE_ZEROING);
  vector_f32 rstd2 = _mix_rsqrt_newton2_vec(simd_inst::vadd(msq2, veps, m32, MODE_ZEROING), m32);
  simd_inst::mem_bar(VST_VLD);

  vector_f32 vinv = simd_inst::vdup<float>(inv_s, m32, MODE_ZEROING);
  vector_f32 vpre = simd_inst::vdup<float>(pre_mul, m32, MODE_ZEROING);
  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 r2_f = simd_inst::vlds_norm<float>(xf_ub + i * 64, 0);
    vector_f32 sc2 = simd_inst::vlds_norm<float>(sc2_ub + i * 64, 0);
    vector_f32 sh2 = simd_inst::vlds_norm<float>(sh2_ub + i * 64, 0);
    vector_f32 y = simd_inst::vadd(
        simd_inst::vmul(simd_inst::vmul(r2_f, rstd2, m32, MODE_ZEROING),
                        simd_inst::vadd(c_one, sc2, m32, MODE_ZEROING), m32, MODE_ZEROING),
        sh2, m32, MODE_ZEROING);
    vector_bf16 n2_b = simd_inst::vcvt<bfloat16_t>(y, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_f32 n2_f = simd_inst::vcvt<float>(n2_b, m16, PART_EVEN, MODE_ZEROING);
    _mix_quant_f32_to_hf8_chunk(q_ub + i * 64, n2_f, vinv, vpre, m32);
  }
}

__simd_vf__ inline void _mix_gated_adarms_quant_hf8_vf(
    __ubuf__ bfloat16_t* res_ub, __ubuf__ bfloat16_t* br_ub, __ubuf__ bfloat16_t* bg_ub,
    __ubuf__ float* mod_ub, __ubuf__ float* xf_ub,
    __ubuf__ bfloat16_t* rout_ub, __ubuf__ bfloat16_t* g_ub, __ubuf__ hifloat8_t* q_ub,
    float eps, float inv_d, float inv_s, float pre_mul, int32_t write_gate) {
  constexpr int32_t cols = 1024;
  constexpr int32_t chunks = cols >> 6;
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  __ubuf__ float* sc_ub = mod_ub;
  __ubuf__ float* sh_ub = mod_ub + cols;
  __ubuf__ float* gt_ub = mod_ub + 2 * cols;
  vector_f32 c_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 v_inv_n = simd_inst::vdup<float>(inv_d, m32, MODE_ZEROING);
  vector_f32 veps = simd_inst::vdup<float>(eps, m32, MODE_ZEROING);
  vector_f32 ss_v = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);

  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 rv = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(res_ub + i * 64, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_f32 bv = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(br_ub + i * 64, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_f32 gv = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(bg_ub + i * 64, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_bf16 prod = simd_inst::vcvt<bfloat16_t>(simd_inst::vmul(bv, gv, m32, MODE_ZEROING), m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_f32 pf = simd_inst::vcvt<float>(prod, m16, PART_EVEN, MODE_ZEROING);
    vector_bf16 s_bf16 = simd_inst::vcvt<bfloat16_t>(simd_inst::vadd(rv, pf, m32, MODE_ZEROING), m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(s_bf16, rout_ub + i * 64, 0, m16);
    vector_f32 sf = simd_inst::vcvt<float>(s_bf16, m16, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_norm<float>(sf, xf_ub + i * 64, 0, m32);
    ss_v = simd_inst::vadd(ss_v, simd_inst::vmul(sf, sf, m32, MODE_ZEROING), m32, MODE_ZEROING);
    if (write_gate) {
      vector_f32 gf = simd_inst::vlds_norm<float>(gt_ub + i * 64, 0);
      vector_bf16 gb = simd_inst::vcvt<bfloat16_t>(gf, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
      simd_inst::vsts_pack_b32(gb, g_ub + i * 64, 0, m16);
    }
  }
  vector_f32 msq = simd_inst::vmul(
      simd_inst::vdupv(simd_inst::vcadd(ss_v, m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING),
      v_inv_n, m32, MODE_ZEROING);
  vector_f32 rstd = _mix_rsqrt_newton2_vec(simd_inst::vadd(msq, veps, m32, MODE_ZEROING), m32);
  simd_inst::mem_bar(VST_VLD);

  vector_f32 vinv = simd_inst::vdup<float>(inv_s, m32, MODE_ZEROING);
  vector_f32 vpre = simd_inst::vdup<float>(pre_mul, m32, MODE_ZEROING);
  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 xf = simd_inst::vlds_norm<float>(xf_ub + i * 64, 0);
    vector_f32 sc = simd_inst::vlds_norm<float>(sc_ub + i * 64, 0);
    vector_f32 sh = simd_inst::vlds_norm<float>(sh_ub + i * 64, 0);
    vector_f32 y = simd_inst::vadd(
        simd_inst::vmul(simd_inst::vmul(xf, rstd, m32, MODE_ZEROING),
                        simd_inst::vadd(c_one, sc, m32, MODE_ZEROING), m32, MODE_ZEROING),
        sh, m32, MODE_ZEROING);
    vector_bf16 nb = simd_inst::vcvt<bfloat16_t>(y, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    vector_f32 nf = simd_inst::vcvt<float>(nb, m16, PART_EVEN, MODE_ZEROING);
    _mix_quant_f32_to_hf8_chunk(q_ub + i * 64, nf, vinv, vpre, m32);
  }
}

__simd_vf__ inline void _mix_add_rmsnorm_hf8_vf(
    __ubuf__ bfloat16_t* x_ub, __ubuf__ bfloat16_t* r_ub, __ubuf__ float* w_ub,
    __ubuf__ float* xf_ub, __ubuf__ bfloat16_t* sum_ub, __ubuf__ bfloat16_t* bf_ub,
    __ubuf__ hifloat8_t* q_ub, float eps, float inv_d, float inv_s, float pre_mul, int32_t emit_q) {
  constexpr int32_t cols = 1024;
  constexpr int32_t chunks = cols >> 6;
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  vector_f32 v_inv_n = simd_inst::vdup<float>(inv_d, m32, MODE_ZEROING);
  vector_f32 veps = simd_inst::vdup<float>(eps, m32, MODE_ZEROING);
  vector_f32 ss = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);

  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 av = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(x_ub + i * 64, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_f32 bv = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>(r_ub + i * 64, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_bf16 sb = simd_inst::vcvt<bfloat16_t>(simd_inst::vadd(av, bv, m32, MODE_ZEROING), m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_pack_b32(sb, sum_ub + i * 64, 0, m16);
    vector_f32 sf = simd_inst::vcvt<float>(sb, m16, PART_EVEN, MODE_ZEROING);
    simd_inst::vsts_norm<float>(sf, xf_ub + i * 64, 0, m32);
    ss = simd_inst::vadd(ss, simd_inst::vmul(sf, sf, m32, MODE_ZEROING), m32, MODE_ZEROING);
  }
  vector_f32 msq = simd_inst::vmul(
      simd_inst::vdupv(simd_inst::vcadd(ss, m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING),
      v_inv_n, m32, MODE_ZEROING);
  vector_f32 rstd = _mix_rsqrt_newton2_vec(simd_inst::vadd(msq, veps, m32, MODE_ZEROING), m32);
  simd_inst::mem_bar(VST_VLD);

  vector_f32 vinv = simd_inst::vdup<float>(inv_s, m32, MODE_ZEROING);
  vector_f32 vpre = simd_inst::vdup<float>(pre_mul, m32, MODE_ZEROING);
  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 sf = simd_inst::vlds_norm<float>(xf_ub + i * 64, 0);
    vector_f32 wv = simd_inst::vlds_norm<float>(w_ub + i * 64, 0);
    vector_f32 y = simd_inst::vmul(simd_inst::vmul(sf, rstd, m32, MODE_ZEROING), wv, m32, MODE_ZEROING);
    if (emit_q) {
      _mix_quant_f32_to_hf8_chunk(q_ub + i * 64, y, vinv, vpre, m32);
    } else {
      vector_bf16 yb = simd_inst::vcvt<bfloat16_t>(y, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
      simd_inst::vsts_pack_b32(yb, bf_ub + i * 64, 0, m16);
    }
  }
}

}  // namespace
