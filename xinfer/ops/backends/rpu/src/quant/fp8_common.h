// Copyright 2026 X-Square Robot. SPDX-License-Identifier: Apache-2.0
// Per-token / per-channel OCP FP8 E4M3FN quantization helpers for RPU W8A8.
//
// Silicon safety (board-verified 2026-12-07):
//   - RPU f16 -> f8e4m3 follows OCP FP8 E4M3FN (bias=7, 1.0=0x38, max=+/-448.0=0x7e/0xfe).
//   - CRITICAL: RPU f16 -> f8e4m3 emits 0x7f (NaN) for |x| >= 480.0 instead of
//     saturating to 448.0! Every quantizer MUST scale to kFp8SafeMax (440.0) AND
//     explicitly clamp to [-448.0, +448.0] before the narrow f8e4m3 write.
//   - Hardware VALU narrow-format leak guard: every kernel that writes or reads
//     8-bit vectors MUST end with an FP16->FP16 VALU op (fp8::reset_valu_fp16)
//     so subsequent kernels starting with valuRepeat never inherit narrow state.
//
// Dynamic range factorization (zero FP16 overflow / subnormal loss):
//   - VMAT runs native 2.00x F8E4M3 x F8E4M3 -> FP32 -> FP16 with hardware
//     scale_allch = 2^-12 (0x39800000 = 1/4096) applied in FP32 before rounding.
//   - Activation scale stored in SPM: s_a_stored = amax_a * (16.0 / 440.0) [FP16].
//   - Weight scale stored in DDR:     s_w_stored = amax_w * (256.0 / 440.0) [FP16].
//   - Exact identity: s_a_stored * s_w_stored * 2^-12 = (amax_a / 440) * (amax_w / 440).
#pragma once

#include "__clang_rpu_builtin_vars.h"

namespace fp8 {

typedef __attribute__((address_space(1))) f16v16 vf16;
typedef __attribute__((address_space(1))) f8e4m3v16 vf8;

// NOTE (hxcc 1.1.0 silicon bug, verified 2026-12-08): NEVER wrap
// reinterpret_cast<fp8::vf16*>(arr) inside a helper function taking vf8* p;
// hxcc loses the 16B->32B VLM base-offset scaling across function boundaries
// when arr is at non-zero VLM offset. Always write reinterpret_cast<fp8::vf16*>(arr)
// directly at the __local__ array declaration site.

constexpr float kSafeMax = 440.0f;
constexpr float kClampMax = 448.0f;
constexpr float kActScaleFactor = 16.0f / 440.0f;
constexpr float kWeightScaleFactor = 256.0f / 440.0f;
// Hardware VMAT FP32 output scale = 2^-12 (IEEE 754 float 0x39800000).
constexpr short kVmatScaleAllChLo = (short)0x0000;
constexpr short kVmatScaleAllChHi = (short)0x3980;
constexpr short kVmatScaleOneHi   = (short)0x3f80;

static __attribute__((always_inline)) half as_half(unsigned short bits) {
  return reinterpret_cast<half &>(bits);
}

// FP16 bit pattern of 2^k for k <= 15 (normal down to -14, subnormal to -24).
static __attribute__((always_inline)) unsigned short pow2_bits(short k) {
  if (k >= -14) return (unsigned short)((k + 15) << 10);
  if (k >= -24) return (unsigned short)(1u << (k + 24));
  return 0;
}

// Unbiased FP16 exponent f in [-24, 15] for nonzero magnitude bits (bits & 0x7fff).
static __attribute__((always_inline)) short extract_exp(unsigned short bits) {
  short exp = (short)(bits >> 10);
  if (exp) return (short)(exp - 15);
  const short msb = (short)(15 - (short)rpu::bfind(bits));
  return (short)(msb - 24);
}

// Reset hardware VALU narrow-format state back to FP16 on exit.
static __attribute__((always_inline)) void reset_valu_fp16(vf16 *scratch) {
  using namespace rpu;
  vcfg_set_valu(vcfg_valu_target::imm0, (half)1.0f);
  vcfg_set_valu(vcfg_valu_target::imm1, (half)1.0f);
  vcfg_set_valu(vcfg_valu_target::imm2, (half)1.0f);
  valuExecute(scratch, scratch, (half)0.0f, __ValuOpc::add);
}

// Update running elementwise max |v| into acc_abs. Assumes acc_abs initialized >= 0.
static __attribute__((always_inline)) void accum_abs_max(
    vf16 *acc_abs, vf16 *v, vf16 *tmp) {
  using namespace rpu;
  vcfg_set_valu(vcfg_valu_target::imm1, (half)-1.0f);
  valuExecute(tmp, v, v, __ValuOpc::max);  // max(v, -v) = |v|
  vcfg_set_valu(vcfg_valu_target::imm1, (half)1.0f);
  valuExecute(acc_abs, acc_abs, tmp, __ValuOpc::max);
}

// Reduce 16 lanes of acc_abs (non-negative) to a per-thread scalar amax.
static __attribute__((always_inline)) half reduce_lanes_max(vf16 *acc_abs,
                                                            vf16 *tmp) {
  using namespace rpu;
#pragma rpu_hwloop_ul
  for (short stage = 0; stage < 4; ++stage) {
    vsfuExecute(tmp, acc_abs, (short)(1 << stage), __ShuffleMode::Pselr);
    valuExecute(acc_abs, acc_abs, tmp, __ValuOpc::max);
  }
  half amax;
  vsfuScalar(amax, acc_abs, (short)0, __ShuffleMode::Psel);
  return amax;
}

struct RowScale {
  half p1;       // exact power of 2 in [2^-14, 2^14]
  half p2;       // exact power of 2 in [0.5, 2^10] (1.0 for all normal amax != 2^15)
  half inv_m;    // 440.0 / (amax * p1 * p2) in (220.0, 440.0], or 0.0 if amax==0
  half amax;
};

// Compute exact overflow-free two-power-of-two + mantissa reciprocal scale for
// any finite FP16 amax in [0, 65504]. Warp-uniform VALU execution; never divides by 0.
static __attribute__((always_inline)) RowScale make_row_scale(
    half amax, vf16 *t0, vf16 *t1) {
  using namespace rpu;
  RowScale s;
  s.amax = amax;
  const unsigned short bits = reinterpret_cast<unsigned short &>(amax) & 0x7fffu;
  short e1 = 0, e2 = 0;
  if (bits) {
    const short neg_f = (short)(-extract_exp(bits));  // in [-15, 24]
    e1 = neg_f > 14 ? (short)14 : (neg_f < -14 ? (short)-14 : neg_f);
    e2 = (short)(neg_f - e1);                         // in [-1, 10]
  }
  s.p1 = as_half(pow2_bits(e1));
  s.p2 = as_half(pow2_bits(e2));

  // Normalize amax into [1.0, 2.0) (or clamp to 1.0 when bits==0 so reciprocal
  // is always safe across all 16 threads in the warp).
  valuExecute(t0, amax, (half)0.0f, __ValuOpc::add);
  vcfg_set_valu(vcfg_valu_target::imm0, s.p2);
  vcfg_set_valu(vcfg_valu_target::imm2, s.p1);
  valuExecute(t0, t0, (half)0.0f, __ValuOpc::add);
  vcfg_set_valu(vcfg_valu_target::imm0, (half)1.0f);
  vcfg_set_valu(vcfg_valu_target::imm2, (half)1.0f);
  valuExecute(t0, t0, (half)1.0f, __ValuOpc::max);
  valuExecute(t1, t0, (half)0.0f, __ValuOpc::reciprocal);
  valuExecute(t1, t1, (half)kSafeMax, __ValuOpc::mul);
  half inv_m;
  vsfuScalar(inv_m, t1, (short)0, __ShuffleMode::Psel);
  s.inv_m = bits ? inv_m : (half)0.0f;
  return s;
}

// Quantize one f16v16 vector into f8e4m3v16 with strict [-448, +448] NaN guard.
static __attribute__((always_inline)) void quantize_vec(
    vf8 *q, vf16 *v, vf16 *tmp, const RowScale &s) {
  using namespace rpu;
  valuExecute(tmp, v, s.p2, __ValuOpc::mul);
  vcfg_set_valu(vcfg_valu_target::imm0, s.p1);
  vcfg_set_valu(vcfg_valu_target::imm2, s.inv_m);
  valuExecute(tmp, tmp, (half)0.0f, __ValuOpc::add);
  vcfg_set_valu(vcfg_valu_target::imm0, (half)1.0f);
  vcfg_set_valu(vcfg_valu_target::imm2, (half)1.0f);
  valuExecute(tmp, tmp, (half)kClampMax, __ValuOpc::min);
  valuExecute(tmp, tmp, (half)(-kClampMax), __ValuOpc::max);
  valuExecute(q, tmp, (half)0.0f, __ValuOpc::add);
}

// Broadcast per-thread stored activation scale s_a_stored = amax * (16 / 440)
// into all 16 lanes of dst.
static __attribute__((always_inline)) void make_act_scale_vec(
    vf16 *dst, half amax) {
  using namespace rpu;
  valuExecute(dst, amax, (half)0.0f, __ValuOpc::add);
  valuExecute(dst, dst, (half)kActScaleFactor, __ValuOpc::mul);
}

// Pack threadId's per-channel stored weight scale s_w_stored = amax * (256 / 440)
// into lane threadId of sw_out across all 16 threads via one exact 16x16 VMAT:
//   A[m, k] = (k==0 ? 1.0 : 0.0), B[n, k] = (k==0 ? sw[n] : 0.0)
//   => sw_out[m, n] = 1.0 * sw[n] for every m, n in 0..15.
static __attribute__((always_inline)) void pack_weight_scale_tile(
    vf16 *sw_out, half amax, vf16 *a_unit, vf16 *b_sw) {
  using namespace rpu;
  valuExecute(b_sw, amax, (half)0.0f, __ValuOpc::add);
  valuExecute(b_sw, b_sw, (half)kWeightScaleFactor, __ValuOpc::mul);
  half sw_val;
  vsfuScalar(sw_val, b_sw, (short)0, __ShuffleMode::Psel);

  valuExecute(a_unit, (half)0.0f, (half)0.0f, __ValuOpc::add);
  valuExecute(b_sw, (half)0.0f, (half)0.0f, __ValuOpc::add);
  LoopStrbInfo lane0((short)1);
  LoopStrbLPAttr only0(&lane0);
  valuExecute(a_unit, (half)1.0f, (half)0.0f, __ValuOpc::add, &only0);
  valuExecute(b_sw, sw_val, (half)0.0f, __ValuOpc::add, &only0);

  vcfg_set_vmat(vcfg_vmat_target::acc_init_fp32_l, (short)0);
  vcfg_set_vmat(vcfg_vmat_target::acc_init_fp32_h, (short)0);
  vcfg_set_vmat(vcfg_vmat_target::scale_allch_l, kVmatScaleAllChLo);
  vcfg_set_vmat(vcfg_vmat_target::scale_allch_h, kVmatScaleOneHi);
  vmatExecute(sw_out, a_unit, b_sw, __OutMode::outon, __ClrMode::clron);
}

}  // namespace fp8
