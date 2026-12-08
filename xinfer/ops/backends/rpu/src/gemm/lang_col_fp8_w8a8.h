// Copyright 2026 X-Square Robot. SPDX-License-Identifier: Apache-2.0
// Native 2.00x VMAT Per-Token x Per-Channel FP8 E4M3FN W8A8 column-parallel
// Language Prefill GEMM (K=2048, dynamic M in [1, 512]).
// 32B-paired DDR weights [N/128][64][core 8][16 n][32 k] + double-buffered A
// (a8[2*128]) + 2D vmatRepeat_async(128, n_count) + valuRepeat_async epilogue.
// VLM: b8[4*128=512] + a8[2*128=256] + r[2*4 f16=16] + sw[4 f16=8] + sa[1 f16=2] = 794/800.
#pragma once

#include "__clang_rpu_builtin_vars.h"
#include "../quant/fp8_common.h"

#if LANG_K != 2048 || (LANG_N != 1536 && LANG_N != 1024 && LANG_N != 1056)
#error "lang_col_fp8_w8a8 requires K=2048 and N in {1024, 1056, 1536}"
#endif
#if defined(LANG_OUTPUT_GATEUP) + defined(LANG_OUTPUT_QKV) + \
    defined(LANG_OUTPUT_QKV_ZBA) != 1
#error "lang_col_fp8_w8a8 requires exactly one LANG_OUTPUT_* routing"
#endif

#if defined(LANG_OUTPUT_GATEUP)
#define LANG_FP8_OUT_PARAMS half *gatev, half *upv
#define LANG_FP8_OUT_ARGS gatev, upv
#elif defined(LANG_OUTPUT_QKV)
#define LANG_FP8_OUT_PARAMS half *qv, half *qgatev, half *kv, half *vv
#define LANG_FP8_OUT_ARGS qv, qgatev, kv, vv
#else
#define LANG_FP8_OUT_PARAMS \
  half *qv, half *kv, half *vv, half *zv, half *bv, half *av_out
#define LANG_FP8_OUT_ARGS qv, kv, vv, zv, bv, av_out
#endif

constexpr short LFP8_AK = LANG_K / 16;    // 128
constexpr short LFP8_AK32 = LANG_K / 32;  // 64
constexpr short LFP8_AN = 4;              // TN = 64

__attribute__((always_inline)) inline void lang_fp8_store_vec(
    __local__ f16v16 *rv, half *dst, short dst_vec, short dst_cols,
    short m_idx, short live) {
  half *row_dst = dst + ((int)m_idx * 16 + (int)threadId) * (int)dst_cols +
                  (int)dst_vec * 16;
  for (short e = 0; e < live; ++e)
    rpu::vstExecute_async(rv, row_dst, (short)0);
}

__attribute__((always_inline)) inline void lang_fp8_store_planar(
    __local__ f16v16 *r, short n_base, short n_count, short m_idx,
    unsigned short rows, LANG_FP8_OUT_PARAMS) {
  const unsigned short block_row0 = (unsigned short)(m_idx * 16);
  const unsigned short row = block_row0 + threadId;
  const bool full_warp = (unsigned short)(block_row0 + 15) < rows;
  const short live = row < rows ? (short)1 : (short)0;

#if defined(LANG_OUTPUT_GATEUP)
  if (full_warp) {
    half *plane = n_base < 48 ? gatev : upv;
    const short local_n = n_base < 48 ? n_base : (short)(n_base - 48);
    half *dst = plane + (int)row * 768 + (int)local_n * 16;
    rpu::vstSetTsize32B(n_count, 1);
    rpu::vstSetTstep32B_0((short)1, (int)16);
    rpu::vstSetTstep32B_1((short)0, (int)0);
    rpu::vstRepeat_async(r, dst, (short)0);
    return;
  }
#elif defined(LANG_OUTPUT_QKV)
  if (full_warp) {
    half *plane = n_base < 16 ? qv : (n_base < 32 ? qgatev : (n_base < 48 ? kv : vv));
    const short local_n = (short)(n_base & 15);
    half *dst = plane + (int)row * 256 + (int)local_n * 16;
    rpu::vstSetTsize32B(n_count, 1);
    rpu::vstSetTstep32B_0((short)1, (int)16);
    rpu::vstSetTstep32B_1((short)0, (int)0);
    rpu::vstRepeat_async(r, dst, (short)0);
    return;
  }
#else
  if (full_warp && n_base < 64) {
    half *plane = n_base < 16 ? qv : (n_base < 32 ? kv : (n_base < 48 ? vv : zv));
    const short local_n = (short)(n_base & 15);
    half *dst = plane + (int)row * 256 + (int)local_n * 16;
    rpu::vstSetTsize32B(n_count, 1);
    rpu::vstSetTstep32B_0((short)1, (int)16);
    rpu::vstSetTstep32B_1((short)0, (int)0);
    rpu::vstRepeat_async(r, dst, (short)0);
    return;
  }
#endif

  for (short t = 0; t < n_count; ++t) {
    const short g = (short)(n_base + t);
#if defined(LANG_OUTPUT_GATEUP)
    if (g < 48)
      lang_fp8_store_vec(r + t, gatev, g, 768, m_idx, live);
    else
      lang_fp8_store_vec(r + t, upv, (short)(g - 48), 768, m_idx, live);
#elif defined(LANG_OUTPUT_QKV)
    if (g < 16)
      lang_fp8_store_vec(r + t, qv, g, 256, m_idx, live);
    else if (g < 32)
      lang_fp8_store_vec(r + t, qgatev, (short)(g - 16), 256, m_idx, live);
    else if (g < 48)
      lang_fp8_store_vec(r + t, kv, (short)(g - 32), 256, m_idx, live);
    else
      lang_fp8_store_vec(r + t, vv, (short)(g - 48), 256, m_idx, live);
#else
    if (g < 16)
      lang_fp8_store_vec(r + t, qv, g, 256, m_idx, live);
    else if (g < 32)
      lang_fp8_store_vec(r + t, kv, (short)(g - 16), 256, m_idx, live);
    else if (g < 48)
      lang_fp8_store_vec(r + t, vv, (short)(g - 32), 256, m_idx, live);
    else if (g < 64)
      lang_fp8_store_vec(r + t, zv, (short)(g - 48), 256, m_idx, live);
    else if (g == 64)
      lang_fp8_store_vec(r + t, bv, 0, 16, m_idx, live);
    else
      lang_fp8_store_vec(r + t, av_out, 0, 16, m_idx, live);
#endif
  }
}

__rprog__ void LANG_ENTRY(char *av, half *a_scale, DDR_large wv, DDR_large wsv,
                          LANG_FP8_OUT_PARAMS, unsigned short rows) {
  __local__ f8e4m3v16 b8[LFP8_AN * LFP8_AK];
  __local__ f8e4m3v16 a8[2 * LFP8_AK];
  __local__ f16v16 r[2 * LFP8_AN];
  __local__ f16v16 sw[LFP8_AN];
  __local__ f16v16 sa[1];
  short lp[2];
  fp8::vf16 *b_raw = reinterpret_cast<fp8::vf16 *>(b8);
  fp8::vf16 *a_raw = reinterpret_cast<fp8::vf16 *>(a8);

  const short total_nt = LANG_N / 16;
  const short n_base = (short)blockIdx.x * LFP8_AN;
  if (n_base >= total_nt) return;
  const short n_count = (total_nt - n_base) < LFP8_AN
                            ? (short)(total_nt - n_base)
                            : LFP8_AN;
  const short mt = (short)((rows + 15) / 16);

  rpu::vcfg_set_valu(rpu::vcfg_valu_target::imm0, (half)1.0f);
  rpu::vcfg_set_valu(rpu::vcfg_valu_target::imm1, (half)1.0f);
  rpu::vcfg_set_valu(rpu::vcfg_valu_target::imm2, (half)1.0f);

  {
    DDR_large bg = wv + (long)n_base * LFP8_AK32 * 16 + (long)coreId_u * 2;
    LoopStepInfo bd[2] = {{&lp[1], LFP8_AK32}, {&lp[0], (short)1}};
    FragVData bv(b_raw, bd);
    LoopStepInfo bs[2] = {
        {&lp[1], (int)LFP8_AK32 * (int)4096, rpu::__AGran::a_g1B},
        {&lp[0], (int)4096, rpu::__AGran::a_g1B}};
    FragSData bw(bg, bs);
#pragma rpu_hwloop_ul
    for (lp[1] = 0; lp[1] < n_count; ++lp[1]) {
#pragma rpu_hwloop_ul
      for (lp[0] = 0; lp[0] < LFP8_AK32; ++lp[0])
        rpu::vldExecute_async(bv, bw, (short)(threadId * 32));
    }
    DDR_large sg = wsv + ((long)n_base * 8 + (long)coreId_u) * 2;
    LoopStepInfo sd[1] = {{&lp[0], (short)1}};
    FragVData sv(sw, sd);
    LoopStepInfo ss[1] = {{&lp[0], (int)4096, rpu::__AGran::a_g1B}};
    FragSData ssrc(sg, ss);
#pragma rpu_hwloop_ul
    for (lp[0] = 0; lp[0] < n_count; ++lp[0])
      rpu::vldExecute_async(sv, ssrc, (short)(threadId * 32));
  }

  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_l, (short)0);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_h, (short)0);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::scale_allch_l, fp8::kVmatScaleAllChLo);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::scale_allch_h, fp8::kVmatScaleAllChHi);
  constexpr short fmt_f8_to_f16 =
      rpu::acc_format::acc_fp32 | rpu::dst_format::dst_fp16 |
      rpu::rs0_format::rs0_fp8_e4m3 | rpu::rs1_format::rs1_fp8_e4m3;
  __builtin_rhvm_vmat_set_tsize(LFP8_AK, n_count, fmt_f8_to_f16);
  __builtin_rhvm_vmat_set_tstep0(0, 1, 1, fmt_f8_to_f16);
  __builtin_rhvm_vmat_set_tstep1(1, 0, LFP8_AK, fmt_f8_to_f16);
  LoopOutInfo oi[1] = {{(short)0}};
  LoopClrInfo ci[1] = {{(short)0}};
  LoopOutLPAttr oa(oi);
  LoopClrLPAttr ca(ci);

  half *av_h = reinterpret_cast<half *>(av);
  auto load_a = [&](short m_idx, short slot) {
    const unsigned short row = (unsigned short)(m_idx * 16) + threadId;
    const unsigned short row_safe = row < rows ? row : (unsigned short)(rows - 1);
    rpu::vldSetTsize32B(LFP8_AK32, 1);
    rpu::vldSetTstep32B_0((short)1, (int)16);
    rpu::vldSetTstep32B_1((short)0, (int)0);
    rpu::vldRepeat_async(a_raw + slot * LFP8_AK32, av_h + (int)row_safe * (LANG_K / 2), (short)0);
  };

  auto epilogue_store = [&](short m_idx, short slot) {
    auto *rt = r + slot * LFP8_AN;
    const unsigned short row = (unsigned short)(m_idx * 16) + threadId;
    const unsigned short row_safe = row < rows ? row : (unsigned short)(rows - 1);
    rpu::vldExecute(sa, a_scale + (int)row_safe * 16, (short)0);
    rpu::valuSetTsize(n_count, 1);
    rpu::valuSetTstep0((short)1, (short)1, (short)1);
    rpu::valuSetTstep1((short)0, (short)0, (short)0);
    rpu::valuRepeat_async(rt, rt, sw, rpu::__ValuOpc::mul);
    rpu::fenceValu(0);
    rpu::valuSetTstep0((short)1, (short)1, (short)0);
    rpu::valuRepeat_async(rt, rt, sa, rpu::__ValuOpc::mul);
    rpu::fenceValu(0);
    lang_fp8_store_planar(rt, n_base, n_count, m_idx, rows, LANG_FP8_OUT_ARGS);
  };

  load_a(0, 0);
  rpu::fenceVld(0);

  for (short m = 0; m < mt; ++m) {
    const short cur = (short)(m & 1);
    const short nxt = (short)(cur ^ 1);
    rpu::vmatRepeat_async(r + cur * LFP8_AN, a8 + cur * LFP8_AK, b8, &oa, &ca);
    if (m > 0) epilogue_store((short)(m - 1), nxt);
    if (m + 1 < mt) load_a((short)(m + 1), nxt);
    rpu::fenceVmat(0);
    if (m + 1 < mt) rpu::fenceVld(0);
    if (m > 0) rpu::fenceVst(0);
  }
  epilogue_store((short)(mt - 1), (short)((mt - 1) & 1));
  rpu::fenceVst(0);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::scale_allch_h, fp8::kVmatScaleOneHi);
}
