// Copyright 2026 X-Square Robot
// SPDX-License-Identifier: Apache-2.0
// Validate and lower FP8 quantization requests to native launch plans.
#include "common/rpu/tp_lowering.hpp"
#include "common/rpu/tp_tensor_validation.hpp"

namespace xinfer::rpu::tp::detail {
namespace {

bool lower_tensor_validation(const Request& r, Lowered& out) {
  using namespace tensor_validation;
  const auto& op = r.op;

  if (op == "fp8_quant_rows_f16") {
    const auto& x = tensor(r, "x", "spm", "row_major", "float16");
    check_tensor(x.shape.size() == 2, "fp8_quant_rows_f16 requires rank-2 x");
    const auto m = u32(x.shape[0], "rows");
    const auto k = u32(x.shape[1], "cols");
    check_tensor(x.distribution == "replicated" || x.distribution == "sharded" ||
                     x.distribution == "local",
                 "fp8_quant_rows_f16 x must be replicated, sharded or local");
    const auto& q = tensor(r, "q", "spm", "row_major", "uint8");
    shape(q, {m, k}, "q");
    same_distribution(q, x, true);
    const auto& a_scale = tensor(r, "a_scale", "spm", "row_major", "float16");
    shape(a_scale, {m, 16}, "a_scale");
    if (x.distribution == "sharded") {
      check_tensor(a_scale.distribution == "local" ||
                       (a_scale.distribution == "sharded" && a_scale.shard_axis == x.shard_axis),
                   "fp8_quant_rows_f16 a_scale must be local or match sharded x");
    } else {
      distribution(a_scale, x.distribution.c_str(), "a_scale");
    }
    const auto p = fp8_w8a8::quant_rows({address(x), address(q), address(a_scale), m, k});
    return done(r, out, convert(p, entry(p.name)));
  }

  if (op == "fp8_quant_col_weight_k1024_f16" ||
      op == "fp8_quant_col_weight_k2048_f16" ||
      op == "fp8_quant_col_weight_k4096_f16") {
    const std::int64_t k = op == "fp8_quant_col_weight_k1024_f16" ? 1024
                         : op == "fp8_quant_col_weight_k2048_f16" ? 2048 : 4096;
    const auto& src = tensor(r, "src", "ddr", "tp8_nk16", "float16");
    check_tensor(src.shape.size() == 3 && src.shape[0] == 8 && src.shape[2] == k &&
                     src.shape[1] > 0 && src.shape[1] % 16 == 0,
                 op + " requires tp8_nk16 src [8,N_local,K] with N_local % 16 == 0");
    check_tensor(src.immutable, "weight quantizer src must be prepared immutable storage");
    distribution(src, "shared", "src");
    const auto n_local = src.shape[1];
    const auto blocks = u32(n_local / 16, "blocks");
    const auto& q = tensor(r, "q", "ddr", "tp8_fp8_col", "uint8");
    shape(q, {8, n_local, k}, "q");
    distribution(q, "shared", "q");
    const auto& ws = tensor(r, "w_scale", "ddr", "tp8_fp8_col_scale", "float16");
    shape(ws, {n_local / 16, 8, 16, 16}, "w_scale");
    distribution(ws, "shared", "w_scale");
    const fp8_w8a8::QuantWeightArgs args{src.address, q.address, ws.address, blocks};
    const auto p = k == 1024 ? fp8_w8a8::quant_col_weight_k1024(args)
                 : k == 2048 ? fp8_w8a8::quant_col_weight_k2048(args)
                             : fp8_w8a8::quant_col_weight_k4096(args);
    return done(r, out, convert(p, entry(p.name)));
  }

  if (op == "fp8_quant_row_weight_k1024_f16" ||
      op == "fp8_quant_row_weight_k2048_f16" ||
      op == "fp8_quant_row_weight_k4096_f16" ||
      op == "fp8_quant_row_weight_k6144_f16") {
    const std::int64_t k_total = op == "fp8_quant_row_weight_k1024_f16" ? 1024
                               : op == "fp8_quant_row_weight_k2048_f16" ? 2048
                               : op == "fp8_quant_row_weight_k4096_f16" ? 4096 : 6144;
    const std::int64_t k_local = k_total / 8;
    const auto& src = tensor(r, "src", "ddr", "tp8_nk16", "float16");
    check_tensor(src.shape.size() == 3 && src.shape[0] == 8 && src.shape[2] == k_local &&
                     src.shape[1] > 0 && src.shape[1] % 16 == 0,
                 op + " requires tp8_nk16 src [8,N,K/8] with N % 16 == 0");
    check_tensor(src.immutable, "weight quantizer src must be prepared immutable storage");
    distribution(src, "shared", "src");
    const auto n = src.shape[1];
    const auto blocks = u32(n / 16, "blocks");
    const auto& q = tensor(r, "q", "ddr", "tp8_fp8_row", "uint8");
    shape(q, {8, n, k_local}, "q");
    distribution(q, "shared", "q");
    const auto& ws = tensor(r, "w_scale", "ddr", "tp8_fp8_row_scale", "float16");
    shape(ws, {n / 16, 8, 16, 16}, "w_scale");
    distribution(ws, "shared", "w_scale");
    const fp8_w8a8::QuantWeightArgs args{src.address, q.address, ws.address, blocks};
    const auto p = k_total == 1024 ? fp8_w8a8::quant_row_weight_k1024(args)
                 : k_total == 2048 ? fp8_w8a8::quant_row_weight_k2048(args)
                 : k_total == 4096 ? fp8_w8a8::quant_row_weight_k4096(args)
                                   : fp8_w8a8::quant_row_weight_k6144(args);
    return done(r, out, convert(p, entry(p.name)));
  }

  return false;
}

}  // namespace

bool lower_quant(const Request& r, Lowered& out) {
  return lower_tensor_validation(r, out);
}
}  // namespace xinfer::rpu::tp::detail
