// Copyright 2026 X-Square Robot. SPDX-License-Identifier: Apache-2.0
// MXINT8 helpers shared by the quant kernels and the MXINT8 fused epilogues.
//
// Format (OCP MX v1.0 MXINT8): signed 8-bit integer elements, one E8M0
// power-of-two scale per 32 contiguous reduction (K) elements. Elements use
// the symmetric range [-127, 127] (-128 is never produced). A thread owns one
// row, so one MX block is two adjacent 16-lane vectors of that thread: 32 B
// as INT8, 64 B as FP16.
//
// Shared exponent: e = ceil(log2(amax / 127)), the smallest power of two that
// keeps every |x| / 2^e within 127, so nothing saturates. Every finite FP16
// amax gives e in [-30, 10]; an all-zero block uses e = -30, so 2^-e is two
// FP16 power-of-two factors. x / 2^e is exact in FP16, so the FP16 -> INT8
// round-to-nearest-even conversion is the only rounding. The FP16
// dequantization factor 2^e is exact down to 2^-24 and flushes to zero below
// it; q * 2^e (q at most 7 bits) is exact in FP16 whenever 2^e is.
//
// Every VALU sequence here is warp-uniform; only scalar operands (immediates
// taken from per-thread scalars) differ between threads. RPU int is 16-bit:
// keep offsets below 32768 or use pointer arithmetic.
#pragma once

#include "__clang_rpu_builtin_vars.h"

namespace mx {

typedef __attribute__((address_space(1))) f16v16 vf16;
typedef __attribute__((address_space(1))) i8v16 vi8;

typedef __attribute__((address_space(1))) u8v16 vu8;

// 16-byte views of 32-byte VLM entries (for staging inside an FP16 pool).
// hxcc keeps the FP16 entry index when a reinterpreted pointer reaches
// FragVData unchanged (board, 2026-10-15: unit 216 instead of 432); pointer
// arithmetic after the cast converts correctly, so offset through it.
static __attribute__((always_inline)) vi8 *as_i8(vf16 *entry) {
  return reinterpret_cast<vi8 *>(entry - 1) + 2;
}
static __attribute__((always_inline)) vu8 *as_u8(vf16 *entry) {
  return reinterpret_cast<vu8 *>(entry - 1) + 2;
}

constexpr short kInt8Emax = 6;       // 127 = 1.984375 * 2^6
constexpr short kE8m0Bias = 127;
// Stored scale byte: the OCP MXINT8 element q reads as q * 2^-6, so a block
// with value q * 2^e carries the scale X = 2^(e + 6), E8M0 byte e + 133.
constexpr short kScaleByteBias = kE8m0Bias + kInt8Emax;
constexpr short kMinExponent = -30;

static __attribute__((always_inline)) half as_half(unsigned short bits) {
  return reinterpret_cast<half&>(bits);
}

// FP16 bits of 2^k for k <= 15 (subnormal down to 2^-24, zero below).
static __attribute__((always_inline)) unsigned short pow2_bits(short k) {
  if (k >= -14) return (unsigned short)((k + 15) << 10);
  if (k >= -24) return (unsigned short)(1u << (k + 24));
  return 0;
}

// ceil(log2(a / 127)) for a positive FP16 bit pattern a = m * 2^f, m in
// [1, 2): f - 6, plus one when m > 1.984375 (10-bit fraction above 0x3f0).
static __attribute__((always_inline)) short ceil_exponent(unsigned short bits) {
  short f = (short)(bits >> 10);
  unsigned short fraction = bits & 0x3ff;
  if (f) {
    f = (short)(f - 15);
  } else {  // subnormal: normalize the highest set bit to bit 10. RPU bfind
            // counts leading zeros of the 16-bit value (board: bfind(1) = 15).
    const short msb = (short)(15 - (short)rpu::bfind(bits));
    f = (short)(msb - 24);
    fraction = (unsigned short)((bits << (10 - msb)) & 0x3ff);
  }
  return (short)(f - kInt8Emax + (fraction > 0x3f0 ? 1 : 0));
}

// One block's scale. quantize() multiplies by 2^-e = factor_a * factor_r,
// each a power of two within FP16 range.
struct BlockScale {
  short exponent;    // e in [-30, 10]; E8M0 byte = e + 133
  half dequant;      // 2^e as FP16 (0 below 2^-24)
  half factor_a;     // 2^min(-e, 15)
  half factor_r;     // 2^(-e - a), at most 2^15
};

static __attribute__((always_inline)) BlockScale block_scale(half amax) {
  BlockScale s;
  const unsigned short bits = reinterpret_cast<unsigned short&>(amax) & 0x7fff;
  const short e = bits ? ceil_exponent(bits) : kMinExponent;
  s.exponent = e;
  s.dequant = as_half(pow2_bits(e));
  const short total = (short)-e;                    // in [-10, 30]
  const short a = total < 15 ? total : (short)15;
  s.factor_a = as_half(pow2_bits(a));
  s.factor_r = as_half(pow2_bits((short)(total - a)));
  return s;
}

// Max |x| over one block (v0, v1) of this thread, as a scalar. t0, t1 are
// scratch vectors. |x| = max(x, -x) with scale_b = -1; a rotate-and-max over
// the 16 lanes leaves the maximum in every lane.
static __attribute__((always_inline)) half block_amax(vf16 *v0, vf16 *v1,
                                                      vf16 *t0, vf16 *t1) {
  using namespace rpu;
  vcfg_set_valu(vcfg_valu_target::imm1, (half)-1.0f);
  valuExecute(t0, v0, v0, __ValuOpc::max);
  valuExecute(t1, v1, v1, __ValuOpc::max);
  vcfg_set_valu(vcfg_valu_target::imm1, (half)1.0f);
  valuExecute(t0, t0, t1, __ValuOpc::max);
#pragma rpu_hwloop_ul
  for (short stage = 0; stage < 4; ++stage) {
    vsfuExecute(t1, t0, (short)(1 << stage), __ShuffleMode::Pselr);
    valuExecute(t0, t0, t1, __ValuOpc::max);
  }
  half amax;
  vsfuScalar(amax, t0, (short)0, __ShuffleMode::Psel);
  return amax;
}

// q = INT8(v * 2^-e) for one 16-lane vector: r * (a * v + 0), whose two
// power-of-two products are exact (|a * v| < 2^7 whenever r > 1, and the
// result is within 127 by the choice of e), converted on write.
static __attribute__((always_inline)) void quantize(vi8 *q, vf16 *v,
                                                    const BlockScale &s) {
  using namespace rpu;
  vcfg_set_valu(vcfg_valu_target::imm0, s.factor_a);
  vcfg_set_valu(vcfg_valu_target::imm2, s.factor_r);
  valuExecute(q, v, (half)0.0f, __ValuOpc::add);
  vcfg_set_valu(vcfg_valu_target::imm0, (half)1.0f);
  vcfg_set_valu(vcfg_valu_target::imm2, (half)1.0f);
}

// Quantize one block (v0, v1) into (q0, q1); returns its scale. t0, t1 are
// scratch vectors.
static __attribute__((always_inline)) BlockScale quantize_block(
    vi8 *q0, vi8 *q1, vf16 *v0, vf16 *v1, vf16 *t0, vf16 *t1) {
  const BlockScale s = block_scale(block_amax(v0, v1, t0, t1));
  quantize(q0, v0, s);
  quantize(q1, v1, s);
  return s;
}

// Broadcast a per-thread scalar into all 16 lanes of v.
static __attribute__((always_inline)) void broadcast(vf16 *v, half value) {
  using namespace rpu;
  valuExecute(v, value, (half)0.0f, __ValuOpc::add);
}

// a = q * 2^e for one INT8 vector with a per-thread FP16 factor (exact while
// 2^e is an FP16 value).
static __attribute__((always_inline)) void dequantize(vf16 *a, vi8 *q,
                                                      half factor) {
  using namespace rpu;
  vcfg_set_valu(vcfg_valu_target::imm2, factor);
  valuExecute(a, q, (half)0.0f, __ValuOpc::add);       // factor * (q + 0)
  vcfg_set_valu(vcfg_valu_target::imm2, (half)1.0f);
}

// a = q * scale with a 16-lane FP16 factor vector (an activation scale slot).
static __attribute__((always_inline)) void dequantize(vf16 *a, vi8 *q,
                                                      vf16 *scale) {
  using namespace rpu;
  valuExecute(a, q, scale, __ValuOpc::mul);
}

}  // namespace mx
