// Copyright 2026 X-Square Robot
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Host launch plans for the native 2x VMAT per-token x per-channel
// FP8 E4M3FN W8A8 device programs in src/quant/, src/gemm/ and src/fusion/.

#include "common/rpu/denoise_abi.hpp"
#include "common/rpu/fp16.hpp"
#include "common/rpu/kernel_abi.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace xinfer::rpu::fp8_w8a8 {

using Plan = xinfer::rpu::denoise::Plan;

namespace detail {
using xinfer::rpu::abi::detail::disjoint;
using xinfer::rpu::abi::detail::require;
using xinfer::rpu::abi::detail::span;
using xinfer::rpu::denoise::detail::ddr_units;
inline void u32(Plan& p, unsigned reg, std::uint32_t v) {
  p.regs[reg] = static_cast<std::uint16_t>(v);
  p.regs[reg + 1] = static_cast<std::uint16_t>(v >> 16);
}
inline std::uint16_t ceil_div16(std::uint32_t n) {
  return static_cast<std::uint16_t>((n + 15u) / 16u);
}
}  // namespace detail

inline constexpr std::uint64_t col_weight_scale_bytes(std::uint32_t n_total) {
  return static_cast<std::uint64_t>(n_total / 128u) * 8ULL * 512ULL;
}
inline constexpr std::uint64_t row_weight_scale_bytes(std::uint32_t n_total) {
  return static_cast<std::uint64_t>(n_total / 16u) * 8ULL * 512ULL;
}
inline constexpr std::uint64_t act_fp8_bytes(std::uint32_t rows, std::uint32_t k) {
  return static_cast<std::uint64_t>(rows) * k;
}
inline constexpr std::uint64_t act_scale_bytes(std::uint32_t rows) {
  return static_cast<std::uint64_t>(rows) * 16ULL * 2ULL;
}

// 1. Online per-token activation quantizer (LocalSPM -> LocalSPM).
struct QuantRowsArgs {
  std::uint32_t x, q, a_scale;
  std::uint32_t rows, k;
};
inline Plan quant_rows(const QuantRowsArgs& a) {
  using namespace detail;
  require(a.rows > 0 && a.rows <= 868, "FP8 quant_rows: rows must be in [1, 868]");
  require(a.k > 0 && a.k % 16 == 0 && a.k <= 4096, "FP8 quant_rows: K must be multiple of 16 <= 4096");
  const std::uint64_t xb = 2ULL * a.rows * a.k;
  const std::uint64_t qb = act_fp8_bytes(a.rows, a.k);
  const std::uint64_t sb = act_scale_bytes(a.rows);
  span(a.x, xb);
  span(a.q, qb);
  span(a.a_scale, sb);
  disjoint(a.q, qb, a.x, xb);
  disjoint(a.a_scale, sb, a.x, xb);
  disjoint(a.q, qb, a.a_scale, sb);
  Plan p;
  p.name = "fp8_quant_rows_f16";
  u32(p, 0, a.x);
  u32(p, 2, a.q);
  u32(p, 4, a.a_scale);
  p.regs[6] = static_cast<std::uint16_t>(a.rows);
  p.regs[7] = static_cast<std::uint16_t>(a.k);
  p.register_count = 8;
  p.grid = {ceil_div16(a.rows), 1, 1};
  return p;
}

// 2. Setup-time DDR -> DDR FP8 weight quantizers.
struct QuantWeightArgs {
  std::uint64_t src, q, w_scale;
  std::uint32_t blocks;
};
namespace detail {
inline Plan quant_weight(const QuantWeightArgs& a, const char* name,
                         std::uint64_t rows_per_block, std::uint64_t k,
                         std::uint64_t scale_bytes) {
  require(a.blocks > 0 && a.blocks <= 4096, "FP8 weight quantizer block count out of range");
  const std::uint64_t qb = static_cast<std::uint64_t>(a.blocks) * rows_per_block * k;
  const std::uint64_t sb = 2ULL * qb;
  const std::uint32_t su = ddr_units(a.src, sb);
  const std::uint32_t qu = ddr_units(a.q, qb);
  const std::uint32_t wsu = ddr_units(a.w_scale, scale_bytes);
  require(!xinfer::rpu::abi::detail::ddr_overlap(a.src, sb, a.q, qb), "FP8 quantized weight aliases source");
  require(!xinfer::rpu::abi::detail::ddr_overlap(a.src, sb, a.w_scale, scale_bytes),
          "FP8 weight scale aliases source");
  require(!xinfer::rpu::abi::detail::ddr_overlap(a.q, qb, a.w_scale, scale_bytes),
          "FP8 weight scale aliases quantized weight");
  Plan p;
  p.name = name;
  u32(p, 0, su);
  u32(p, 2, qu);
  u32(p, 4, wsu);
  p.register_count = 6;
  p.grid = {static_cast<std::uint16_t>(a.blocks), 1, 1};
  return p;
}
}  // namespace detail

inline Plan quant_col_weight_k1024(const QuantWeightArgs& a) {
  return detail::quant_weight(a, "fp8_quant_col_weight_k1024_f16", 128, 1024,
                              col_weight_scale_bytes(a.blocks * 128u));
}
inline Plan quant_col_weight_k2048(const QuantWeightArgs& a) {
  return detail::quant_weight(a, "fp8_quant_col_weight_k2048_f16", 128, 2048,
                              col_weight_scale_bytes(a.blocks * 128u));
}
inline Plan quant_col_weight_k4096(const QuantWeightArgs& a) {
  return detail::quant_weight(a, "fp8_quant_col_weight_k4096_f16", 128, 4096,
                              col_weight_scale_bytes(a.blocks * 128u));
}
inline Plan quant_row_weight_k1024(const QuantWeightArgs& a) {
  return detail::quant_weight(a, "fp8_quant_row_weight_k1024_f16", 16, 1024,
                              row_weight_scale_bytes(a.blocks * 16u));
}
inline Plan quant_row_weight_k2048(const QuantWeightArgs& a) {
  return detail::quant_weight(a, "fp8_quant_row_weight_k2048_f16", 16, 2048,
                              row_weight_scale_bytes(a.blocks * 16u));
}
inline Plan quant_row_weight_k4096(const QuantWeightArgs& a) {
  return detail::quant_weight(a, "fp8_quant_row_weight_k4096_f16", 16, 4096,
                              row_weight_scale_bytes(a.blocks * 16u));
}
inline Plan quant_row_weight_k6144(const QuantWeightArgs& a) {
  return detail::quant_weight(a, "fp8_quant_row_weight_k6144_f16", 16, 6144,
                              row_weight_scale_bytes(a.blocks * 16u));
}

// 3. Language Prefill FP8 W8A8 GEMMs (M=1..512).
struct LangQkvArgs {
  std::uint32_t av, a_scale;
  std::uint64_t wv, wsv;
  std::uint32_t qv, qgatev, kv, vv;
  std::uint32_t rows;
};
inline Plan lang_qkv(const LangQkvArgs& a) {
  using namespace detail;
  require(a.rows > 0 && a.rows <= 512, "lang_qkv_fp8_w8a8 rows out of range [1, 512]");
  const std::uint64_t ab = act_fp8_bytes(a.rows, 2048);
  const std::uint64_t sab = act_scale_bytes(a.rows);
  const std::uint64_t ob = 2ULL * a.rows * 256;
  span(a.av, ab);
  span(a.a_scale, sab);
  span(a.qv, ob);
  span(a.qgatev, ob);
  span(a.kv, ob);
  span(a.vv, ob);
  for (const auto o : {a.qv, a.qgatev, a.kv, a.vv}) {
    disjoint(o, ob, a.av, ab);
    disjoint(o, ob, a.a_scale, sab);
  }
  Plan p;
  p.name = "lang_qkv_fp8_w8a8";
  u32(p, 0, a.av);
  u32(p, 2, a.a_scale);
  u32(p, 4, ddr_units(a.wv, 8192ULL * 2048ULL));
  u32(p, 6, ddr_units(a.wsv, col_weight_scale_bytes(8192)));
  u32(p, 8, a.qv);
  u32(p, 10, a.qgatev);
  u32(p, 12, a.kv);
  u32(p, 14, a.vv);
  p.regs[16] = static_cast<std::uint16_t>(a.rows);
  p.register_count = 17;
  p.grid = {16, 1, 1};
  return p;
}

struct LangQkvZbaArgs {
  std::uint32_t av, a_scale;
  std::uint64_t wv, wsv;
  std::uint32_t qv, kv, vv, zv, bv, av_out;
  std::uint32_t rows;
};
inline Plan lang_qkv_zba(const LangQkvZbaArgs& a) {
  using namespace detail;
  require(a.rows > 0 && a.rows <= 512, "lang_qkv_zba_fp8_w8a8 rows out of range [1, 512]");
  const std::uint64_t ab = act_fp8_bytes(a.rows, 2048);
  const std::uint64_t sab = act_scale_bytes(a.rows);
  const std::uint64_t ob = 2ULL * a.rows * 256;
  const std::uint64_t sb = 2ULL * a.rows * 16;
  span(a.av, ab);
  span(a.a_scale, sab);
  span(a.qv, ob);
  span(a.kv, ob);
  span(a.vv, ob);
  span(a.zv, ob);
  span(a.bv, sb);
  span(a.av_out, sb);
  for (const auto o : {a.qv, a.kv, a.vv, a.zv}) {
    disjoint(o, ob, a.av, ab);
    disjoint(o, ob, a.a_scale, sab);
  }
  for (const auto o : {a.bv, a.av_out}) {
    disjoint(o, sb, a.av, ab);
    disjoint(o, sb, a.a_scale, sab);
  }
  Plan p;
  p.name = "lang_qkv_zba_fp8_w8a8";
  u32(p, 0, a.av);
  u32(p, 2, a.a_scale);
  u32(p, 4, ddr_units(a.wv, 8448ULL * 2048ULL));
  u32(p, 6, ddr_units(a.wsv, col_weight_scale_bytes(8448)));
  u32(p, 8, a.qv);
  u32(p, 10, a.kv);
  u32(p, 12, a.vv);
  u32(p, 14, a.zv);
  u32(p, 16, a.bv);
  u32(p, 18, a.av_out);
  p.regs[20] = static_cast<std::uint16_t>(a.rows);
  p.register_count = 21;
  p.grid = {17, 1, 1};
  return p;
}

struct LangGateUpArgs {
  std::uint32_t av, a_scale;
  std::uint64_t wv, wsv;
  std::uint32_t gatev, upv;
  std::uint32_t rows;
};
inline Plan lang_gateup(const LangGateUpArgs& a) {
  using namespace detail;
  require(a.rows > 0 && a.rows <= 512, "lang_gateup_fp8_w8a8 rows out of range [1, 512]");
  const std::uint64_t ab = act_fp8_bytes(a.rows, 2048);
  const std::uint64_t sab = act_scale_bytes(a.rows);
  const std::uint64_t ob = 2ULL * a.rows * 768;
  span(a.av, ab);
  span(a.a_scale, sab);
  span(a.gatev, ob);
  span(a.upv, ob);
  disjoint(a.gatev, ob, a.upv, ob);
  for (const auto o : {a.gatev, a.upv}) {
    disjoint(o, ob, a.av, ab);
    disjoint(o, ob, a.a_scale, sab);
  }
  Plan p;
  p.name = "lang_gateup_fp8_w8a8";
  u32(p, 0, a.av);
  u32(p, 2, a.a_scale);
  u32(p, 4, ddr_units(a.wv, 12288ULL * 2048ULL));
  u32(p, 6, ddr_units(a.wsv, col_weight_scale_bytes(12288)));
  u32(p, 8, a.gatev);
  u32(p, 10, a.upv);
  p.regs[12] = static_cast<std::uint16_t>(a.rows);
  p.register_count = 13;
  p.grid = {24, 1, 1};
  return p;
}

struct LangRowArgs {
  std::uint32_t av, a_scale;
  std::uint64_t wv, wsv;
  std::uint32_t rv;
  std::uint32_t rows;
};
inline Plan lang_o(const LangRowArgs& a) {
  using namespace detail;
  require(a.rows > 0 && a.rows <= 512, "lang_o_fp8_w8a8 rows out of range [1, 512]");
  const std::uint64_t ab = act_fp8_bytes(a.rows, 256);
  const std::uint64_t sab = act_scale_bytes(a.rows);
  const std::uint64_t rb = 2ULL * a.rows * 2048;
  span(a.av, ab);
  span(a.a_scale, sab);
  span(a.rv, rb);
  disjoint(a.rv, rb, a.av, ab);
  disjoint(a.rv, rb, a.a_scale, sab);
  Plan p;
  p.name = "lang_o_fp8_w8a8";
  u32(p, 0, a.av);
  u32(p, 2, a.a_scale);
  u32(p, 4, ddr_units(a.wv, 2048ULL * 2048ULL));
  u32(p, 6, ddr_units(a.wsv, row_weight_scale_bytes(2048)));
  u32(p, 8, a.rv);
  p.regs[10] = static_cast<std::uint16_t>(a.rows);
  p.register_count = 11;
  p.grid = {8, 1, 1};
  return p;
}
inline Plan lang_down(const LangRowArgs& a) {
  using namespace detail;
  require(a.rows > 0 && a.rows <= 512, "lang_down_fp8_w8a8 rows out of range [1, 512]");
  const std::uint64_t ab = act_fp8_bytes(a.rows, 768);
  const std::uint64_t sab = act_scale_bytes(a.rows);
  const std::uint64_t rb = 2ULL * a.rows * 2048;
  span(a.av, ab);
  span(a.a_scale, sab);
  span(a.rv, rb);
  disjoint(a.rv, rb, a.av, ab);
  disjoint(a.rv, rb, a.a_scale, sab);
  Plan p;
  p.name = "lang_down_fp8_w8a8";
  u32(p, 0, a.av);
  u32(p, 2, a.a_scale);
  u32(p, 4, ddr_units(a.wv, 2048ULL * 6144ULL));
  u32(p, 6, ddr_units(a.wsv, row_weight_scale_bytes(2048)));
  u32(p, 8, a.rv);
  p.regs[10] = static_cast<std::uint16_t>(a.rows);
  p.register_count = 11;
  p.grid = {16, 1, 1};
  return p;
}

// 4. Vision Tower + Merger FP8 W8A8 GEMMs.
struct VisionQkvRopeArgs {
  std::uint32_t av, a_scale;
  std::uint64_t wv, wsv;
  std::uint32_t qv, bias, kv, vv, cos_table, sin_table;
  std::uint32_t rows;
};
inline Plan vision_qkv_rope(const VisionQkvRopeArgs& a) {
  using namespace detail;
  require(a.rows > 0 && a.rows <= 868, "vision_qkv_rope_fp8_w8a8 rows out of range [1, 868]");
  const std::uint64_t ab = act_fp8_bytes(a.rows, 1024);
  const std::uint64_t sab = act_scale_bytes(a.rows);
  const std::uint64_t ob = 2ULL * a.rows * 128;
  span(a.av, ab);
  span(a.a_scale, sab);
  span(a.bias, 2ULL * 384);
  span(a.qv, ob);
  span(a.kv, ob);
  span(a.vv, ob);
  span(a.cos_table, 2ULL * a.rows * 32);
  span(a.sin_table, 2ULL * a.rows * 32);
  for (const auto o : {a.qv, a.kv, a.vv}) {
    disjoint(o, ob, a.av, ab);
    disjoint(o, ob, a.a_scale, sab);
  }
  Plan p;
  p.name = "vision_qkv_rope_fp8_w8a8";
  u32(p, 0, a.av);
  u32(p, 2, a.a_scale);
  u32(p, 4, ddr_units(a.wv, 3072ULL * 1024ULL));
  u32(p, 6, ddr_units(a.wsv, col_weight_scale_bytes(3072)));
  u32(p, 8, a.qv);
  u32(p, 10, a.bias);
  u32(p, 12, a.kv);
  u32(p, 14, a.vv);
  u32(p, 16, a.cos_table);
  u32(p, 18, a.sin_table);
  p.regs[20] = static_cast<std::uint16_t>(a.rows);
  p.register_count = 21;
  p.grid = {6, 1, 1};
  return p;
}

struct VisionBiasGemmArgs {
  std::uint32_t av, a_scale;
  std::uint64_t wv, wsv;
  std::uint32_t rv, bias;
  std::uint32_t rows;
};
namespace detail {
inline Plan vision_bias_gemm(const VisionBiasGemmArgs& a, const char* name,
                             std::uint32_t max_rows, std::uint32_t k,
                             std::uint32_t n, std::uint16_t grid_x,
                             std::uint64_t w_bytes, std::uint64_t ws_bytes) {
  require(a.rows > 0 && a.rows <= max_rows, "vision fp8 gemm rows out of range");
  const std::uint64_t ab = act_fp8_bytes(a.rows, k);
  const std::uint64_t sab = act_scale_bytes(a.rows);
  const std::uint64_t rb = 2ULL * a.rows * n;
  span(a.av, ab);
  span(a.a_scale, sab);
  span(a.rv, rb);
  span(a.bias, 2ULL * n);
  disjoint(a.rv, rb, a.av, ab);
  disjoint(a.rv, rb, a.a_scale, sab);
  Plan p;
  p.name = name;
  u32(p, 0, a.av);
  u32(p, 2, a.a_scale);
  u32(p, 4, ddr_units(a.wv, w_bytes));
  u32(p, 6, ddr_units(a.wsv, ws_bytes));
  u32(p, 8, a.rv);
  u32(p, 10, a.bias);
  p.regs[12] = static_cast<std::uint16_t>(a.rows);
  p.register_count = 13;
  p.grid = {grid_x, 1, 1};
  return p;
}
}  // namespace detail

inline Plan vision_up_gelu(const VisionBiasGemmArgs& a) {
  return detail::vision_bias_gemm(a, "vision_up_gelu_fp8_w8a8", 868, 1024, 512, 8,
                                  4096ULL * 1024ULL, col_weight_scale_bytes(4096));
}
inline Plan vision_o(const VisionBiasGemmArgs& a) {
  return detail::vision_bias_gemm(a, "vision_o_fp8_w8a8", 868, 128, 1024, 8,
                                  1024ULL * 1024ULL, row_weight_scale_bytes(1024));
}
inline Plan vision_down(const VisionBiasGemmArgs& a) {
  return detail::vision_bias_gemm(a, "vision_down_fp8_w8a8", 868, 512, 1024, 8,
                                  1024ULL * 4096ULL, row_weight_scale_bytes(1024));
}
inline Plan merger_fc1_gelu(const VisionBiasGemmArgs& a) {
  return detail::vision_bias_gemm(a, "merger_fc1_gelu_fp8_w8a8", 217, 4096, 512, 32,
                                  4096ULL * 4096ULL, col_weight_scale_bytes(4096));
}
inline Plan merger_fc2(const VisionBiasGemmArgs& a) {
  return detail::vision_bias_gemm(a, "merger_fc2_fp8_w8a8", 217, 512, 2048, 16,
                                  2048ULL * 4096ULL, row_weight_scale_bytes(2048));
}

// 5. Fused Vision All-Reduce + LayerNorm + FP8 Quant + Half-BW All-Gather.
struct VisionAllReduceLayerNormFp8Args {
  std::uint32_t x, partial, residual, q, sa, gamma, beta, rows;
  float epsilon = 1.0e-6F;
  unsigned sync_epoch = 0;
};
inline Plan vision_all_reduce_layernorm_fp8(const VisionAllReduceLayerNormFp8Args& a) {
  using namespace detail;
  require(a.rows >= 128 && a.rows <= 868 && a.rows % 4 == 0,
          "Vision FP8 all-reduce LayerNorm needs rows % 4 == 0 in [128, 868]");
  require(a.sync_epoch <= 47, "all-reduce sync epoch exceeds counter pool envelope");
  const std::uint64_t f16_bytes = 2048ULL * a.rows;
  const std::uint64_t q_bytes = act_fp8_bytes(a.rows, 1024);
  const std::uint64_t sa_bytes = act_scale_bytes(a.rows);
  const std::uint64_t affine = 2048;
  span(a.x, f16_bytes);
  span(a.partial, f16_bytes);
  span(a.residual, f16_bytes);
  span(a.q, q_bytes);
  span(a.sa, sa_bytes);
  span(a.gamma, affine);
  span(a.beta, affine);
  disjoint(a.x, f16_bytes, a.partial, f16_bytes);
  disjoint(a.x, f16_bytes, a.residual, f16_bytes);
  disjoint(a.partial, f16_bytes, a.residual, f16_bytes);
  disjoint(a.q, q_bytes, a.sa, sa_bytes);
  for (const auto r : {a.x, a.partial, a.residual}) {
    disjoint(a.q, q_bytes, r, f16_bytes);
    disjoint(a.sa, sa_bytes, r, f16_bytes);
  }
  for (const auto aff : {a.gamma, a.beta}) {
    disjoint(aff, affine, a.x, f16_bytes);
    disjoint(aff, affine, a.q, q_bytes);
    disjoint(aff, affine, a.sa, sa_bytes);
  }
  const auto eps = xinfer::rpu::fp32_to_fp16(a.epsilon);
  require(std::isfinite(a.epsilon) && a.epsilon > 0 &&
              xinfer::rpu::fp16_to_fp32(eps) > 0 &&
              std::isfinite(xinfer::rpu::fp16_to_fp32(eps)),
          "LayerNorm epsilon must be positive finite FP16");
  Plan p;
  p.name = "vision_all_reduce_layernorm_fp8";
  u32(p, 0, xinfer::rpu::abi::global_spm_base + a.x);
  u32(p, 2, xinfer::rpu::abi::global_spm_base + a.partial);
  u32(p, 4, a.residual);
  p.regs[6] = static_cast<std::uint16_t>(a.rows);
  p.regs[7] = static_cast<std::uint16_t>(xinfer::rpu::abi::core_stride_bytes >> 16);
  p.regs[8] = 8;
  p.regs[9] = static_cast<std::uint16_t>(50 - a.sync_epoch);
  u32(p, 10, xinfer::rpu::abi::global_spm_base + a.q);
  u32(p, 12, a.x);
  u32(p, 14, a.partial);
  u32(p, 16, a.q);
  u32(p, 18, a.gamma);
  u32(p, 20, a.beta);
  const float scale = 1.0F / 1024.0F;
  std::uint32_t scale_bits = 0;
  std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
  u32(p, 22, scale_bits);
  p.regs[24] = eps;
  p.regs[25] = 0;
  u32(p, 26, xinfer::rpu::abi::global_spm_base + a.sa);
  u32(p, 28, a.sa);
  p.register_count = 30;
  p.grid = {8, 1, 1};
  return p;
}

// 6. Fused Language All-Reduce + RMSNorm + FP8 Quant + Half-BW All-Gather.
struct LangAllReduceRmsnormFp8Args {
  std::uint32_t x, partial, residual, q, sa, gamma, rows;
  float epsilon = 1.0e-6F;
  unsigned sync_epoch = 0;
};
inline Plan lang_all_reduce_rmsnorm_fp8(const LangAllReduceRmsnormFp8Args& a) {
  using namespace detail;
  require(a.rows >= 64 && a.rows <= 512 && a.rows % 16 == 0,
          "Language FP8 all-reduce RMSNorm needs rows % 16 == 0 in [64, 512]");
  require(a.sync_epoch <= 47, "all-reduce sync epoch exceeds counter pool envelope");
  const std::uint64_t f16_bytes = 4096ULL * a.rows;
  const std::uint64_t q_bytes = act_fp8_bytes(a.rows, 2048);
  const std::uint64_t sa_bytes = act_scale_bytes(a.rows);
  const std::uint64_t gamma_bytes = 4096;
  span(a.x, f16_bytes);
  span(a.partial, f16_bytes);
  span(a.residual, f16_bytes);
  span(a.q, q_bytes);
  span(a.sa, sa_bytes);
  span(a.gamma, gamma_bytes);
  disjoint(a.x, f16_bytes, a.partial, f16_bytes);
  disjoint(a.x, f16_bytes, a.residual, f16_bytes);
  disjoint(a.partial, f16_bytes, a.residual, f16_bytes);
  disjoint(a.q, q_bytes, a.sa, sa_bytes);
  // x must be disjoint from q/sa; q/sa may alias residual or partial (consumed before barrier<8,2>).
  disjoint(a.x, f16_bytes, a.q, q_bytes);
  disjoint(a.x, f16_bytes, a.sa, sa_bytes);
  disjoint(a.gamma, gamma_bytes, a.x, f16_bytes);
  disjoint(a.gamma, gamma_bytes, a.q, q_bytes);
  disjoint(a.gamma, gamma_bytes, a.sa, sa_bytes);
  const auto eps = xinfer::rpu::fp32_to_fp16(a.epsilon);
  require(std::isfinite(a.epsilon) && a.epsilon > 0 &&
              xinfer::rpu::fp16_to_fp32(eps) > 0 &&
              std::isfinite(xinfer::rpu::fp16_to_fp32(eps)),
          "RMSNorm epsilon must be positive finite FP16");
  Plan p;
  p.name = "lang_all_reduce_rmsnorm_fp8";
  u32(p, 0, xinfer::rpu::abi::global_spm_base + a.x);
  u32(p, 2, xinfer::rpu::abi::global_spm_base + a.partial);
  u32(p, 4, a.residual);
  p.regs[6] = static_cast<std::uint16_t>(a.rows);
  p.regs[7] = static_cast<std::uint16_t>(xinfer::rpu::abi::core_stride_bytes >> 16);
  p.regs[8] = 8;
  p.regs[9] = static_cast<std::uint16_t>(50 - a.sync_epoch);
  u32(p, 10, xinfer::rpu::abi::global_spm_base + a.q);
  u32(p, 12, a.x);
  u32(p, 14, a.partial);
  u32(p, 16, a.q);
  u32(p, 18, a.gamma);
  const float scale = 1.0F / 2048.0F;
  std::uint32_t scale_bits = 0;
  std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
  u32(p, 20, scale_bits);
  p.regs[22] = eps;
  p.regs[23] = 0;
  u32(p, 24, xinfer::rpu::abi::global_spm_base + a.sa);
  u32(p, 26, a.sa);
  p.register_count = 28;
  p.grid = {8, 1, 1};
  return p;
}

// 7. Fused Language SiLU-Mul + Per-Row FP8 Quant (K=768 per core).
struct LangSiluMulFp8Args {
  std::uint32_t gate, up, q_out, sa_out, rows;
};
inline Plan lang_silu_mul_fp8_k768(const LangSiluMulFp8Args& a) {
  using namespace detail;
  require(a.rows >= 64 && a.rows <= 512 && a.rows % 16 == 0,
          "lang_silu_mul_fp8_k768 needs rows % 16 == 0 in [64, 512]");
  const std::uint64_t in_bytes = 1536ULL * a.rows;
  const std::uint64_t q_bytes = act_fp8_bytes(a.rows, 768);
  const std::uint64_t sa_bytes = act_scale_bytes(a.rows);
  span(a.gate, in_bytes);
  span(a.up, in_bytes);
  span(a.q_out, q_bytes);
  span(a.sa_out, sa_bytes);
  disjoint(a.q_out, q_bytes, a.sa_out, sa_bytes);
  disjoint(a.q_out, q_bytes, a.gate, in_bytes);
  disjoint(a.q_out, q_bytes, a.up, in_bytes);
  disjoint(a.sa_out, sa_bytes, a.gate, in_bytes);
  disjoint(a.sa_out, sa_bytes, a.up, in_bytes);
  Plan p;
  p.name = "lang_silu_mul_fp8_k768";
  u32(p, 0, a.gate);
  u32(p, 2, a.up);
  u32(p, 4, a.q_out);
  u32(p, 6, a.sa_out);
  u32(p, 8, a.rows);
  p.register_count = 10;
  p.grid = {static_cast<std::uint16_t>(a.rows / 16u), 1, 1};
  return p;
}

}  // namespace xinfer::rpu::fp8_w8a8
