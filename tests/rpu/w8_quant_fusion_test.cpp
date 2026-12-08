// Copyright 2026 X-Square Robot
// SPDX-License-Identifier: Apache-2.0
// Host contract tests for RPU W8 (P0/P1/P2/P3) FP8 W8A8 and Action MXINT8
// family resolution, tensor validation, and native launch-plan lowering.

#include "common/rpu/kernel_abi.hpp"
#include "common/rpu/tp_family.hpp"
#include "common/rpu/tp_lowering.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace abi = xinfer::rpu::abi;
namespace tp = xinfer::rpu::tp;

unsigned checks = 0;
void check(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error(msg);
  ++checks;
}

template <class Fn>
void rejects(Fn&& fn, const std::string& expected_sub = "") {
  try {
    fn();
  } catch (const std::exception& e) {
    if (!expected_sub.empty() && std::string(e.what()).find(expected_sub) == std::string::npos) {
      throw std::runtime_error("unexpected rejection '" + std::string(e.what()) +
                               "' expected substring '" + expected_sub + "'");
    }
    ++checks;
    return;
  }
  throw std::runtime_error("expected rejection did not throw: " + expected_sub);
}

struct Arena {
  std::uint64_t spm_cursor = 0x10000;
  std::uint64_t ddr_cursor = 0x1000000;

  static std::size_t elem_bytes(const std::string& dtype) {
    if (dtype == "uint8" || dtype == "int8") return 1;
    if (dtype == "float16") return 2;
    return 4;
  }

  tp::Tensor spm(const std::vector<std::int64_t>& shape,
                     const std::string& dist = "replicated",
                     std::int64_t axis = -1,
                     const std::string& dtype = "float16",
                     const std::string& layout = "row_major") {
    std::uint64_t count = 1;
    for (auto d : shape) count *= static_cast<std::uint64_t>(d);
    const std::uint64_t bytes = count * elem_bytes(dtype);
    tp::Tensor t;
    t.shape = shape;
    t.dtype = dtype;
    t.storage = "spm";
    t.layout = layout;
    t.distribution = dist;
    t.shard_axis = axis;
    t.address = spm_cursor;
    t.bytes = bytes;
    spm_cursor += (bytes + 255) & ~std::uint64_t(255);
    return t;
  }

  tp::Tensor ddr(const std::vector<std::int64_t>& shape,
                     const std::string& layout,
                     const std::string& dtype = "float16",
                     bool immutable = true) {
    std::uint64_t count = 1;
    for (auto d : shape) count *= static_cast<std::uint64_t>(d);
    const std::uint64_t bytes = count * elem_bytes(dtype);
    tp::Tensor t;
    t.shape = shape;
    t.dtype = dtype;
    t.storage = "ddr";
    t.layout = layout;
    t.distribution = "shared";
    t.shard_axis = -1;
    t.immutable = immutable;
    t.address = ddr_cursor;
    t.bytes = bytes;
    ddr_cursor += (bytes + 4095) & ~std::uint64_t(4095);
    return t;
  }
};

tp::Lowered resolve_and_lower(tp::Request r, const std::string& expected_op) {
  check(tp::resolve_family(r), "family did not resolve: " + r.op);
  check(r.op == expected_op, "expected op " + expected_op + ", got " + r.op);
  tp::Lowered out;
  check(tp::lower_operator(r, out), "lower_operator returned false for " + expected_op);
  check(abi::names[static_cast<std::size_t>(out.plan.entry)] == expected_op,
        "entry name mismatch for " + expected_op);
  return out;
}

void test_catalog_and_budget() {
  check(abi::working_bytes == 7680U * 1024U, "working_bytes must be 7.5 MiB");
  check(abi::names.size() == 141U, "expected 141 ABI entries");
  check(tp::is_family("fp8_quantize") && tp::is_family("fp8_quantize_weight"),
        "FP8 quantize families missing");
}

void test_fp8_quantizers() {
  Arena a;
  // Activation quantizer (replicated and sharded)
  {
    tp::Request r;
    r.op = "fp8_quantize";
    r.tensors["x"] = a.spm({868, 1024}, "replicated");
    r.tensors["q"] = a.spm({868, 1024}, "replicated", -1, "uint8");
    r.tensors["a_scale"] = a.spm({868, 16}, "replicated");
    auto out = resolve_and_lower(r, "fp8_quant_rows_f16");
    check(out.plan.grid[0] == 55, "868 rows needs ceil(868/16)=55 blocks");
    // Alias rejection: q overlaps x
    r.tensors["q"].address = r.tensors["x"].address;
    rejects([&] { resolve_and_lower(r, "fp8_quant_rows_f16"); });
  }
  {
    tp::Request r;
    r.op = "fp8_quantize";
    r.tensors["x"] = a.spm({320, 256}, "sharded", 1);
    r.tensors["q"] = a.spm({320, 256}, "sharded", 1, "uint8");
    r.tensors["a_scale"] = a.spm({320, 16}, "local");
    auto out = resolve_and_lower(r, "fp8_quant_rows_f16");
    check(out.plan.grid[0] == 20, "320 rows needs 20 blocks");
  }
  // All 7 weight quantizer shapes
  struct WCase { std::int64_t n, k; int par; const char* op; };
  const WCase cases[] = {
      {384, 1024, 0, "fp8_quant_col_weight_k1024_f16"},
      {1536, 2048, 0, "fp8_quant_col_weight_k2048_f16"},
      {512, 4096, 0, "fp8_quant_col_weight_k4096_f16"},
      {1024, 128, 1, "fp8_quant_row_weight_k1024_f16"},
      {2048, 256, 1, "fp8_quant_row_weight_k2048_f16"},
      {2048, 512, 1, "fp8_quant_row_weight_k4096_f16"},
      {2048, 768, 1, "fp8_quant_row_weight_k6144_f16"},
  };
  for (const auto& c : cases) {
    tp::Request r;
    r.op = "fp8_quantize_weight";
    r.integers["parallel"] = c.par;
    const std::string ql = c.par == 0 ? "tp8_fp8_col" : "tp8_fp8_row";
    r.tensors["src"] = a.ddr({8, c.n, c.k}, "tp8_nk16", "float16", true);
    r.tensors["q"] = a.ddr({8, c.n, c.k}, ql, "uint8", false);
    r.tensors["w_scale"] = a.ddr({c.n / 16, 8, 16, 16}, ql + "_scale", "float16", false);
    auto out = resolve_and_lower(r, c.op);
    check(out.plan.grid[0] == static_cast<std::uint16_t>(c.n / 16), "weight quantizer grid mismatch");
  }
}

void test_vision_and_lang_fp8_ops() {
  // Vision QKV + RoPE FP8
  {
    Arena a;
    tp::Request r;
    r.op = "qkv_proj";
    r.tensors["x"] = a.spm({868, 1024}, "replicated", -1, "uint8");
    r.tensors["a_scale"] = a.spm({868, 16}, "replicated");
    r.tensors["w"] = a.ddr({8, 384, 1024}, "tp8_fp8_col", "uint8", false);
    r.tensors["w_scale"] = a.ddr({24, 8, 16, 16}, "tp8_fp8_col_scale", "float16", false);
    r.tensors["bias"] = a.spm({384}, "local");
    r.tensors["out_q"] = a.spm({868, 128}, "sharded", 1);
    r.tensors["out_k"] = a.spm({868, 128}, "sharded", 1);
    r.tensors["out_v"] = a.spm({868, 128}, "sharded", 1);
    r.tensors["cos"] = a.spm({868, 32}, "replicated");
    r.tensors["sin"] = a.spm({868, 32}, "replicated");
    resolve_and_lower(r, "vision_qkv_rope_fp8_w8a8");
  }
  // Vision & Merger FP8 bias GEMMs
  {
    Arena a;
    tp::Request r;
    r.op = "gemm";
    r.integers["activation"] = 1;  // gelu
    r.tensors["x"] = a.spm({868, 1024}, "replicated", -1, "uint8");
    r.tensors["a_scale"] = a.spm({868, 16}, "replicated");
    r.tensors["w"] = a.ddr({8, 512, 1024}, "tp8_fp8_col", "uint8", false);
    r.tensors["w_scale"] = a.ddr({32, 8, 16, 16}, "tp8_fp8_col_scale", "float16", false);
    r.tensors["bias"] = a.spm({512}, "sharded", 0);
    r.tensors["out"] = a.spm({868, 512}, "sharded", 1);
    resolve_and_lower(r, "vision_up_gelu_fp8_w8a8");
  }
  {
    Arena a;
    tp::Request r;
    r.op = "gemm";
    r.integers["activation"] = 1;
    r.tensors["x"] = a.spm({217, 4096}, "replicated", -1, "uint8");
    r.tensors["a_scale"] = a.spm({217, 16}, "replicated");
    r.tensors["w"] = a.ddr({8, 512, 4096}, "tp8_fp8_col", "uint8", false);
    r.tensors["w_scale"] = a.ddr({32, 8, 16, 16}, "tp8_fp8_col_scale", "float16", false);
    r.tensors["bias"] = a.spm({512}, "sharded", 0);
    r.tensors["out"] = a.spm({217, 512}, "sharded", 1);
    resolve_and_lower(r, "merger_fc1_gelu_fp8_w8a8");
  }
  {
    Arena a;
    tp::Request r;
    r.op = "gemm";
    r.integers["parallel"] = 1;
    r.tensors["x"] = a.spm({868, 128}, "sharded", 1, "uint8");
    r.tensors["a_scale"] = a.spm({868, 16}, "local");
    r.tensors["w"] = a.ddr({8, 1024, 128}, "tp8_fp8_row", "uint8", false);
    r.tensors["w_scale"] = a.ddr({64, 8, 16, 16}, "tp8_fp8_row_scale", "float16", false);
    r.tensors["bias"] = a.spm({1024}, "owner0");
    r.tensors["out"] = a.spm({868, 1024}, "partial");
    resolve_and_lower(r, "vision_o_fp8_w8a8");
  }
  {
    Arena a;
    tp::Request r;
    r.op = "gemm";
    r.integers["parallel"] = 1;
    r.tensors["x"] = a.spm({868, 512}, "sharded", 1, "uint8");
    r.tensors["a_scale"] = a.spm({868, 16}, "local");
    r.tensors["w"] = a.ddr({8, 1024, 512}, "tp8_fp8_row", "uint8", false);
    r.tensors["w_scale"] = a.ddr({64, 8, 16, 16}, "tp8_fp8_row_scale", "float16", false);
    r.tensors["bias"] = a.spm({1024}, "owner0");
    r.tensors["out"] = a.spm({868, 1024}, "partial");
    resolve_and_lower(r, "vision_down_fp8_w8a8");
  }
  {
    Arena a;
    tp::Request r;
    r.op = "gemm";
    r.integers["parallel"] = 1;
    r.tensors["x"] = a.spm({217, 512}, "sharded", 1, "uint8");
    r.tensors["a_scale"] = a.spm({217, 16}, "local");
    r.tensors["w"] = a.ddr({8, 2048, 512}, "tp8_fp8_row", "uint8", false);
    r.tensors["w_scale"] = a.ddr({128, 8, 16, 16}, "tp8_fp8_row_scale", "float16", false);
    r.tensors["bias"] = a.spm({2048}, "owner0");
    r.tensors["out"] = a.spm({217, 2048}, "partial");
    resolve_and_lower(r, "merger_fc2_fp8_w8a8");
  }
  // Fused Vision All-Reduce + LayerNorm + FP8
  {
    Arena va;
    tp::Request r;
    r.op = "all_reduce";
    r.integers["counter"] = 49;
    r.scalars["epsilon"] = 1.0e-6;
    r.tensors["x"] = va.spm({868, 1024}, "partial");
    r.tensors["residual"] = va.spm({868, 1024}, "sequence_shard", 0);
    r.tensors["out"] = va.spm({868, 1024}, "sequence_shard", 0);
    r.tensors["q"] = va.spm({868, 1024}, "replicated", -1, "uint8");
    r.tensors["a_scale"] = va.spm({868, 16}, "replicated");
    r.tensors["gamma"] = va.spm({1024}, "replicated");
    r.tensors["beta"] = va.spm({1024}, "replicated");
    auto out = resolve_and_lower(r, "vision_all_reduce_layernorm_fp8");
    check(out.collective && out.plan.regs[9] == 49, "vision FP8 collective counter mismatch");
  }
  // P3 Fused Language All-Reduce + RMSNorm + FP8 (q/a_scale aliasing dead residual!)
  {
    Arena la;
    tp::Request r;
    r.op = "all_reduce";
    r.integers["counter"] = 47;
    r.scalars["epsilon"] = 1.0e-6;
    auto res = la.spm({320, 2048}, "sequence_shard", 0);
    auto q = res;
    q.dtype = "uint8";
    q.distribution = "replicated";
    q.shard_axis = -1;
    q.bytes = 320ULL * 2048ULL;
    auto sa = q;
    sa.shape = {320, 16};
    sa.dtype = "float16";
    sa.address = res.address + q.bytes;
    sa.bytes = 320ULL * 32ULL;
    r.tensors["x"] = la.spm({320, 2048}, "partial");
    r.tensors["residual"] = res;
    r.tensors["out"] = la.spm({320, 2048}, "sequence_shard", 0);
    r.tensors["q"] = q;
    r.tensors["a_scale"] = sa;
    r.tensors["gamma"] = la.spm({2048}, "replicated");
    auto out = resolve_and_lower(r, "lang_all_reduce_rmsnorm_fp8");
    check(out.collective && out.plan.regs[9] == 47, "lang FP8 collective counter mismatch");
    // Final H=2048 all_reduce_residual with sequence_shard residual
    tp::Request fin;
    fin.op = "all_reduce";
    fin.integers["with_residual"] = 1;
    fin.integers["counter"] = 3;
    fin.tensors["x"] = r.tensors["x"];
    fin.tensors["residual"] = res;
    fin.tensors["out"] = la.spm({320, 2048}, "replicated");
    auto fin_out = resolve_and_lower(fin, "all_reduce_residual");
    check(fin_out.collective && fin_out.plan.regs[12] == 3, "final H=2048 sequence_shard AR mismatch");
  }
  // P3 Fused Language SiLU-Mul + FP8
  {
    Arena sa;
    tp::Request r;
    r.op = "silu_and_mul";
    r.tensors["x"] = sa.spm({320, 768}, "sharded", 1);
    r.tensors["y"] = sa.spm({320, 768}, "sharded", 1);
    r.tensors["q"] = sa.spm({320, 768}, "sharded", 1, "uint8");
    r.tensors["a_scale"] = sa.spm({320, 16}, "local");
    auto out = resolve_and_lower(r, "lang_silu_mul_fp8_k768");
    check(out.plan.grid[0] == 20, "lang_silu_mul_fp8_k768 grid mismatch");
  }
  // Language FP8 GEMMs: qkv, qkv_zba, gateup, o, down
  {
    Arena la;
    tp::Request r;
    r.op = "qkv_proj";
    r.tensors["x"] = la.spm({320, 2048}, "replicated", -1, "uint8");
    r.tensors["a_scale"] = la.spm({320, 16}, "replicated");
    r.tensors["w"] = la.ddr({8, 1024, 2048}, "tp8_fp8_col", "uint8", false);
    r.tensors["w_scale"] = la.ddr({64, 8, 16, 16}, "tp8_fp8_col_scale", "float16", false);
    r.tensors["out_q"] = la.spm({320, 256}, "sharded", 1);
    r.tensors["out_qgate"] = la.spm({320, 256}, "sharded", 1);
    r.tensors["out_k"] = la.spm({320, 256}, "local");
    r.tensors["out_v"] = la.spm({320, 256}, "local");
    resolve_and_lower(r, "lang_qkv_fp8_w8a8");
  }
  {
    Arena la;
    tp::Request r;
    r.op = "qkv_proj";
    r.tensors["x"] = la.spm({320, 2048}, "replicated", -1, "uint8");
    r.tensors["a_scale"] = la.spm({320, 16}, "replicated");
    r.tensors["w"] = la.ddr({8, 1056, 2048}, "tp8_fp8_col", "uint8", false);
    r.tensors["w_scale"] = la.ddr({66, 8, 16, 16}, "tp8_fp8_col_scale", "float16", false);
    r.tensors["out_q"] = la.spm({320, 256}, "sharded", 1);
    r.tensors["out_k"] = la.spm({320, 256}, "sharded", 1);
    r.tensors["out_v"] = la.spm({320, 256}, "sharded", 1);
    r.tensors["out_z"] = la.spm({320, 256}, "sharded", 1);
    r.tensors["out_b"] = la.spm({320, 16}, "sharded", 1);
    r.tensors["out_a"] = la.spm({320, 16}, "sharded", 1);
    resolve_and_lower(r, "lang_qkv_zba_fp8_w8a8");
  }
  {
    Arena la;
    tp::Request r;
    r.op = "gemm_glu";
    r.integers["activation"] = 0;
    r.tensors["x"] = la.spm({320, 2048}, "replicated", -1, "uint8");
    r.tensors["a_scale"] = la.spm({320, 16}, "replicated");
    r.tensors["w"] = la.ddr({8, 1536, 2048}, "tp8_fp8_col", "uint8", false);
    r.tensors["w_scale"] = la.ddr({96, 8, 16, 16}, "tp8_fp8_col_scale", "float16", false);
    r.tensors["out_gate"] = la.spm({320, 768}, "sharded", 1);
    r.tensors["out_up"] = la.spm({320, 768}, "sharded", 1);
    resolve_and_lower(r, "lang_gateup_fp8_w8a8");
  }
  for (const auto k : {256, 768}) {
    Arena la;
    tp::Request r;
    r.op = "gemm";
    r.integers["parallel"] = 1;
    r.tensors["x"] = la.spm({320, k}, "sharded", 1, "uint8");
    r.tensors["a_scale"] = la.spm({320, 16}, "local");
    r.tensors["w"] = la.ddr({8, 2048, k}, "tp8_fp8_row", "uint8", false);
    r.tensors["w_scale"] = la.ddr({128, 8, 16, 16}, "tp8_fp8_row_scale", "float16", false);
    r.tensors["out"] = la.spm({320, 2048}, "partial");
    resolve_and_lower(r, k == 256 ? "lang_o_fp8_w8a8" : "lang_down_fp8_w8a8");
  }
}

void test_action_mxint8_ddr_and_spm() {
  for (const bool spm_w : {false, true}) {
    Arena a;
    // QKV + RoPE
    {
      tp::Request r;
      r.op = "qkv_proj";
      r.integers["position_offset"] = 0;
      r.scalars["epsilon"] = 1.0e-6;
      r.tensors["x"] = a.spm({16, 1024}, "replicated");
      r.tensors["planes"] = a.spm({4, 16, 256}, "local");
      r.tensors["qk_weight"] = a.spm({2, 256}, "replicated");
      r.tensors["cos"] = a.ddr({16, 32}, "row_major", "float16", false);
      r.tensors["sin"] = a.ddr({16, 32}, "row_major", "float16", false);
      if (spm_w) {
        r.tensors["w"] = a.spm({4, 256, 1024}, "local", -1, "uint8", "spm_mxint8_col");
        r.tensors["w_scale"] = a.spm({4, 256, 32}, "local", -1, "uint8", "spm_mxint8_col_scale");
      } else {
        r.tensors["w"] = a.ddr({4, 8, 256, 1024}, "tp8_mxint8_col", "uint8", true);
        r.tensors["w_scale"] = a.ddr({4, 8, 256, 32}, "tp8_mxint8_col_scale", "uint8", true);
      }
      resolve_and_lower(r, spm_w ? "action_qkv_rope_mxint8_m16k1024_spm"
                                 : "action_qkv_rope_mxint8_m16k1024");
    }
    // Gate + Up + SiLU
    {
      Arena ga;
      tp::Request r;
      r.op = "gemm_glu";
      r.tensors["x"] = ga.spm({16, 1024}, "replicated");
      r.tensors["out"] = ga.spm({16, 256}, "sharded", 1);
      if (spm_w) {
        r.tensors["w_gate"] = ga.spm({256, 1024}, "local", -1, "uint8", "spm_mxint8_col");
        r.tensors["w_up"] = ga.spm({256, 1024}, "local", -1, "uint8", "spm_mxint8_col");
        r.tensors["w_gate_scale"] = ga.spm({256, 32}, "local", -1, "uint8", "spm_mxint8_col_scale");
        r.tensors["w_up_scale"] = ga.spm({256, 32}, "local", -1, "uint8", "spm_mxint8_col_scale");
      } else {
        r.tensors["w_gate"] = ga.ddr({8, 256, 1024}, "tp8_mxint8_col", "uint8", true);
        r.tensors["w_up"] = ga.ddr({8, 256, 1024}, "tp8_mxint8_col", "uint8", true);
        r.tensors["w_gate_scale"] = ga.ddr({8, 256, 32}, "tp8_mxint8_col_scale", "uint8", true);
        r.tensors["w_up_scale"] = ga.ddr({8, 256, 32}, "tp8_mxint8_col_scale", "uint8", true);
      }
      resolve_and_lower(r, spm_w ? "action_gate_up_silu_mxint8_m16n256k1024_spm"
                                 : "action_gate_up_silu_mxint8_m16n256k1024");
    }
    // Down + AllReduce + Adaptive RMSNorm (with identity-next epilogue)
    {
      Arena da;
      tp::Request r;
      r.op = "down_allreduce_norm";
      r.integers["counter"] = 17;
      r.scalars["epsilon"] = 1.0e-6 / 16.0;
      r.scalars["normalization_scale"] = 64.0;
      r.tensors["x"] = da.spm({16, 256}, "sharded", 1);
      r.tensors["partial"] = da.spm({16, 1024}, "partial");
      r.tensors["residual"] = da.spm({16, 1024}, "replicated");
      r.tensors["stream"] = da.spm({16, 1024}, "replicated");
      r.tensors["norm"] = da.spm({16, 1024}, "replicated");
      r.tensors["w_out"] = da.spm({16, 1024}, "replicated");
      r.tensors["gate_row"] = da.ddr({3, 1024}, "row_major", "float16", true);
      r.tensors["next_row"] = da.ddr({3, 1024}, "row_major", "float16", true);
      r.tensors["next2_row"] = da.ddr({3, 1024}, "row_major", "float16", true);
      if (spm_w) {
        r.tensors["w"] = da.spm({1024, 256}, "local", -1, "uint8", "spm_mxint8_row");
        r.tensors["w_scale"] = da.spm({1024, 8}, "local", -1, "uint8", "spm_mxint8_row_scale");
      } else {
        r.tensors["w"] = da.ddr({8, 1024, 256}, "tp8_mxint8_row", "uint8", true);
        r.tensors["w_scale"] = da.ddr({8, 1024, 8}, "tp8_mxint8_row_scale", "uint8", true);
      }
      auto out = resolve_and_lower(
          r, spm_w ? "action_down_allreduce_rmsnorm_mxint8_m16n1024k256_spm"
                   : "action_down_allreduce_rmsnorm_mxint8_m16n1024k256");
      check(out.collective && out.plan.regs[24] == 17, "MXINT8 action down counter mismatch");
    }
  }
}
}  // namespace

int main() {
  try {
    test_catalog_and_budget();
    test_fp8_quantizers();
    test_vision_and_lang_fp8_ops();
    test_action_mxint8_ddr_and_spm();
    std::cout << "w8_quant_fusion_test: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "w8_quant_fusion_test failed: " << e.what() << "\n";
    return 1;
  }
}
