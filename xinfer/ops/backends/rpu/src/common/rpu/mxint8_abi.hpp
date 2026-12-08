// Copyright 2026 X-Square Robot
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Host launch plans for the fused Action MXINT8 W8A16 programs (DDR and
// per-core LocalSPM weight residency variants).

#include "common/rpu/denoise_abi.hpp"
#include "common/rpu/fp16.hpp"
#include "common/rpu/kernel_abi.hpp"

#include <cstdint>
#include <initializer_list>

namespace xinfer::rpu::mxint8 {

using Plan = xinfer::rpu::denoise::Plan;

inline constexpr std::uint32_t kBlock = 32;
inline constexpr std::uint64_t kAct1024 = 2ULL * 16 * 1024;
inline constexpr std::uint64_t kAct256 = 2ULL * 16 * 256;
inline constexpr std::uint64_t kWeight = 1024ULL * 2048;
inline constexpr std::uint64_t kWeightScales = kWeight / kBlock;
inline constexpr std::uint64_t kWeightShard = kWeight / 8;
inline constexpr std::uint64_t kWeightScalesShard = kWeightScales / 8;

namespace detail {
using xinfer::rpu::abi::detail::disjoint;
using xinfer::rpu::abi::detail::require;
using xinfer::rpu::abi::detail::span;
using xinfer::rpu::denoise::detail::ddr_units;
using xinfer::rpu::denoise::detail::fp32_bits;
using xinfer::rpu::denoise::detail::global_spm;
using xinfer::rpu::denoise::detail::u32;

struct Region {
  std::uint32_t offset;
  std::uint64_t bytes;
};
inline void disjoint_all(std::initializer_list<Region> regions) {
  for (auto i = regions.begin(); i != regions.end(); ++i) {
    span(i->offset, i->bytes);
    for (auto j = i + 1; j != regions.end(); ++j)
      disjoint(i->offset, i->bytes, j->offset, j->bytes);
  }
}

struct DownBaseArgs {
  std::uint32_t a, partial, residual, stream, norm_out;
  std::uint64_t gate_row, next_row;
  float epsilon;
  unsigned global_counter;
  std::uint64_t next2_row;
  std::uint32_t w_out;
  float normalization_scale;
  std::uint32_t rtc_rows;
};

inline Plan down_base(const DownBaseArgs& x, std::uint32_t weight_reg, std::uint32_t scale_reg,
                      const char* name) {
  xinfer::rpu::abi::detail::compact_row_bucket_rows(16);
  xinfer::rpu::abi::detail::row_bucket_normalization_scale(16, x.normalization_scale);
  require(x.global_counter >= 3 && x.global_counter <= 50,
          "fused all-reduce global counter must be in 3..50");
  const auto eps_bits = xinfer::rpu::fp32_to_fp16(x.epsilon);
  require(x.epsilon > 0.0F && xinfer::rpu::fp16_to_fp32(eps_bits) > 0.0F,
          "adaptive RMSNorm requires a positive FP16 epsilon");
  span(x.a, kAct256);
  span(x.partial, kAct1024);
  span(x.residual, kAct1024);
  span(x.stream, kAct1024);
  span(x.norm_out, kAct1024);
  disjoint(x.a, kAct256, x.partial, kAct1024);
  disjoint(x.partial, kAct1024, x.residual, kAct1024);
  disjoint(x.partial, kAct1024, x.stream, kAct1024);
  disjoint(x.partial, kAct1024, x.norm_out, kAct1024);
  disjoint(x.stream, kAct1024, x.residual, kAct1024);
  disjoint(x.stream, kAct1024, x.norm_out, kAct1024);
  disjoint(x.a, kAct256, x.stream, kAct1024);
  require(x.norm_out == x.residual ||
              (x.norm_out + kAct1024 <= x.residual || x.residual + kAct1024 <= x.norm_out),
          "norm_out must equal or be disjoint from residual");
  require(x.rtc_rows <= xinfer::rpu::denoise::kRtcMaxRows,
          "fused RTC split requires at most 8 clean rows");
  const std::uint64_t row_bytes = 2ULL * 3 * 1024 * (x.rtc_rows ? 2 : 1);
  Plan p;
  p.name = name;
  u32(p, 0, x.a);
  u32(p, 2, weight_reg);
  u32(p, 4, x.partial);
  u32(p, 6, global_spm(x.partial));
  u32(p, 8, x.residual);
  u32(p, 10, ddr_units(x.gate_row, row_bytes));
  u32(p, 12, ddr_units(x.next_row, row_bytes));
  u32(p, 14, x.stream);
  u32(p, 16, global_spm(x.stream));
  u32(p, 18, x.norm_out);
  p.regs[20] = static_cast<std::uint16_t>(xinfer::rpu::abi::core_stride_bytes >> 16);
  u32(p, 21, fp32_bits(x.normalization_scale * x.normalization_scale / 1024.0F));
  p.regs[23] = eps_bits;
  p.regs[24] = static_cast<std::uint16_t>(x.global_counter);
  if (x.next2_row != 0) {
    span(x.w_out, kAct1024);
    for (const auto other : {x.a, x.partial, x.residual, x.stream, x.norm_out}) {
      const std::uint64_t bytes = other == x.a ? kAct256 : kAct1024;
      disjoint(x.w_out, kAct1024, other, bytes);
    }
    p.regs[25] = 1;
    u32(p, 26, ddr_units(x.next2_row, row_bytes));
    u32(p, 28, x.w_out);
  }
  p.regs[30] = xinfer::rpu::fp32_to_fp16(x.normalization_scale);
  if (x.rtc_rows != 0) {
    p.regs[31] = static_cast<std::uint16_t>(x.rtc_rows);
    p.regs[32] = static_cast<std::uint16_t>(xinfer::rpu::denoise::kRtcNoisyOffset);
  }
  p.regs[33] = 0;  // ABI alignment pad before 32-bit scale register pair
  u32(p, 34, scale_reg);
  p.register_count = 36;
  p.zero_counters = {0, 1, x.global_counter};
  return p;
}
}  // namespace detail

struct GateUpSiluArgs {
  std::uint32_t a;
  std::uint64_t gate_weight, up_weight;
  std::uint64_t gate_scale, up_scale;
  std::uint32_t out;
};
inline Plan gate_up_silu(const GateUpSiluArgs& x) {
  using namespace detail;
  disjoint_all({{x.a, kAct1024}, {x.out, kAct256}});
  Plan p;
  p.name = "action_gate_up_silu_mxint8_m16n256k1024";
  u32(p, 0, x.a);
  u32(p, 2, ddr_units(x.gate_weight, kWeight));
  u32(p, 4, ddr_units(x.up_weight, kWeight));
  u32(p, 6, ddr_units(x.gate_scale, kWeightScales));
  u32(p, 8, ddr_units(x.up_scale, kWeightScales));
  u32(p, 10, x.out);
  p.register_count = 12;
  return p;
}

struct QkvRopeArgs {
  std::uint32_t a, planes, qk_weight;
  std::uint64_t weights, weight_scales, cosine, sine;
  std::uint32_t table_rows, position_offset = 0;
  float epsilon = 1.0e-6F;
};
inline Plan qkv_rope(const QkvRopeArgs& x) {
  using namespace detail;
  constexpr std::uint64_t kPlanes = 4ULL * 2 * 16 * 256;
  require(x.table_rows >= 16 && x.position_offset <= x.table_rows - 16 &&
              x.position_offset <= 65535,
          "qkv_rope M-RoPE table does not cover action rows");
  require(x.epsilon == 1.0e-6F, "Action QK RMSNorm requires epsilon=1e-6");
  span(x.qk_weight, 2 * 256 * 2);
  disjoint_all({{x.a, kAct1024}, {x.planes, kPlanes}});
  disjoint(x.planes, kPlanes, x.qk_weight, 2 * 256 * 2);
  const std::uint64_t table_bytes = 2ULL * x.table_rows * 32;
  Plan p;
  p.name = "action_qkv_rope_mxint8_m16k1024";
  u32(p, 0, x.a);
  u32(p, 2, ddr_units(x.weights, 4 * kWeight));
  u32(p, 4, x.planes);
  u32(p, 6, x.qk_weight);
  u32(p, 8, ddr_units(x.cosine, table_bytes));
  u32(p, 10, ddr_units(x.sine, table_bytes));
  p.regs[12] = static_cast<std::uint16_t>(x.position_offset);
  u32(p, 13, fp32_bits(1.0F / 256.0F));
  p.regs[15] = xinfer::rpu::fp32_to_fp16(x.epsilon);
  u32(p, 16, ddr_units(x.weight_scales, 4 * kWeightScales));
  p.register_count = 18;
  p.zero_counters = {0, 1};
  return p;
}

struct DownAllReduceNormArgs {
  std::uint32_t a, partial, residual, stream, norm_out;
  std::uint64_t weight, weight_scale, gate_row, next_row;
  float epsilon;
  unsigned global_counter;
  std::uint64_t next2_row = 0;
  std::uint32_t w_out = 0;
  float normalization_scale = 1.0F;
  std::uint32_t rtc_rows = 0;
};
inline Plan down_allreduce_rmsnorm(const DownAllReduceNormArgs& x) {
  using namespace detail;
  return down_base(
      {x.a, x.partial, x.residual, x.stream, x.norm_out, x.gate_row, x.next_row,
       x.epsilon, x.global_counter, x.next2_row, x.w_out, x.normalization_scale,
       x.rtc_rows},
      ddr_units(x.weight, kWeight), ddr_units(x.weight_scale, kWeightScales),
      "action_down_allreduce_rmsnorm_mxint8_m16n1024k256");
}

struct GateUpSiluSpmArgs {
  std::uint32_t a, gate_weight, up_weight, gate_scale, up_scale, out;
};
inline Plan gate_up_silu_spm(const GateUpSiluSpmArgs& x) {
  using namespace detail;
  disjoint_all({{x.a, kAct1024}, {x.out, kAct256},
                {x.gate_weight, kWeightShard}, {x.up_weight, kWeightShard},
                {x.gate_scale, kWeightScalesShard}, {x.up_scale, kWeightScalesShard}});
  Plan p;
  p.name = "action_gate_up_silu_mxint8_m16n256k1024_spm";
  u32(p, 0, x.a);
  u32(p, 2, x.gate_weight);
  u32(p, 4, x.up_weight);
  u32(p, 6, x.gate_scale);
  u32(p, 8, x.up_scale);
  u32(p, 10, x.out);
  p.register_count = 12;
  return p;
}

struct QkvRopeSpmArgs {
  std::uint32_t a, planes, qk_weight, weights, weight_scales;
  std::uint64_t cosine, sine;
  std::uint32_t table_rows, position_offset = 0;
  float epsilon = 1.0e-6F;
};
inline Plan qkv_rope_spm(const QkvRopeSpmArgs& x) {
  using namespace detail;
  constexpr std::uint64_t kPlanes = 4ULL * 2 * 16 * 256;
  require(x.table_rows >= 16 && x.position_offset <= x.table_rows - 16 &&
              x.position_offset <= 65535,
          "qkv_rope M-RoPE table does not cover action rows");
  require(x.epsilon == 1.0e-6F, "Action QK RMSNorm requires epsilon=1e-6");
  span(x.qk_weight, 2 * 256 * 2);
  disjoint_all({{x.a, kAct1024}, {x.planes, kPlanes},
                {x.weights, 4 * kWeightShard}, {x.weight_scales, 4 * kWeightScalesShard}});
  disjoint(x.planes, kPlanes, x.qk_weight, 2 * 256 * 2);
  const std::uint64_t table_bytes = 2ULL * x.table_rows * 32;
  Plan p;
  p.name = "action_qkv_rope_mxint8_m16k1024_spm";
  u32(p, 0, x.a);
  u32(p, 2, x.weights);
  u32(p, 4, x.planes);
  u32(p, 6, x.qk_weight);
  u32(p, 8, ddr_units(x.cosine, table_bytes));
  u32(p, 10, ddr_units(x.sine, table_bytes));
  p.regs[12] = static_cast<std::uint16_t>(x.position_offset);
  u32(p, 13, fp32_bits(1.0F / 256.0F));
  p.regs[15] = xinfer::rpu::fp32_to_fp16(x.epsilon);
  u32(p, 16, x.weight_scales);
  p.register_count = 18;
  p.zero_counters = {0, 1};
  return p;
}

struct DownAllReduceNormSpmArgs {
  std::uint32_t a, partial, residual, stream, norm_out;
  std::uint32_t weight, weight_scale;
  std::uint64_t gate_row, next_row;
  float epsilon;
  unsigned global_counter;
  std::uint64_t next2_row = 0;
  std::uint32_t w_out = 0;
  float normalization_scale = 1.0F;
  std::uint32_t rtc_rows = 0;
};
inline Plan down_allreduce_rmsnorm_spm(const DownAllReduceNormSpmArgs& x) {
  using namespace detail;
  span(x.weight, kWeightShard);
  span(x.weight_scale, kWeightScalesShard);
  disjoint(x.weight, kWeightShard, x.weight_scale, kWeightScalesShard);
  for (const auto r : {x.a, x.partial, x.residual, x.stream, x.norm_out}) {
    const std::uint64_t bytes = r == x.a ? kAct256 : kAct1024;
    disjoint(x.weight, kWeightShard, r, bytes);
    disjoint(x.weight_scale, kWeightScalesShard, r, bytes);
  }
  return down_base(
      {x.a, x.partial, x.residual, x.stream, x.norm_out, x.gate_row, x.next_row,
       x.epsilon, x.global_counter, x.next2_row, x.w_out, x.normalization_scale,
       x.rtc_rows},
      x.weight, x.weight_scale,
      "action_down_allreduce_rmsnorm_mxint8_m16n1024k256_spm");
}

}  // namespace xinfer::rpu::mxint8
