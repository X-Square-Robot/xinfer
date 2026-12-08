// Copyright 2026 X-Square Robot. SPDX-License-Identifier: Apache-2.0
// Native 2.00x VMAT Per-Token x Per-Channel FP8 E4M3FN W8A8 kernels for
// Vision Tower & Merger (32B-paired DDR weights + 2D vmatRepeat + valuRepeat):
//   - Col-parallel pipelined full-K (vision_qkv_rope_fp8_w8a8, vision_up_gelu_fp8_w8a8)
//   - Row-parallel full-K (vision_o_fp8_w8a8, vision_down_fp8_w8a8, merger_fc2_fp8_w8a8)
#pragma once

#include "__clang_rpu_builtin_vars.h"
#include "../quant/fp8_common.h"

#ifndef VFP8_EXTRA_PARAMS
#define VFP8_EXTRA_PARAMS
#define VFP8_EXTRA_ARGS
#endif
#ifndef VFP8_PROLOGUE
#define VFP8_PROLOGUE
#endif
#ifndef VFP8_EPILOGUE
#define VFP8_EPILOGUE(r, sc, n_base, m_idx, rows)
#endif

#if defined(VFP8_COL_PIPELINED)
#if VFP8_SPLIT_QKV
#define VFP8_OUT_PARAMS , half *kv, half *vv VFP8_EXTRA_PARAMS
#else
#define VFP8_OUT_PARAMS VFP8_EXTRA_PARAMS
#endif

__rprog__ void VFP8_ENTRY(char *av, half *a_scale, DDR_large wv, DDR_large wsv,
                          half *rv, half *bias VFP8_OUT_PARAMS,
                          unsigned short rows) {
  constexpr short AK = VFP8_K / 16;    // 64
  constexpr short AK32 = VFP8_K / 32;  // 32
  constexpr short AN = 4;              // TN = 64
  __local__ f8e4m3v16 b8[AN * AK];
  __local__ f8e4m3v16 a8[2 * AK];
  __local__ f16v16 r[2 * AN];
  __local__ f16v16 biasv[AN];
  __local__ f16v16 sw[AN];
  __local__ f16v16 sa[1];
  __local__ f16v16 sc[4];
  short lp[2];
  fp8::vf16 *b_raw = reinterpret_cast<fp8::vf16 *>(b8);
  fp8::vf16 *a_raw = reinterpret_cast<fp8::vf16 *>(a8);

  const short total_nt = VFP8_N / 16;
  const short n_base = (short)blockIdx.x * AN;
  if (n_base >= total_nt) return;
  const short n_count = (total_nt - n_base) < AN ? (short)(total_nt - n_base) : AN;
  const short mt = (short)((rows + 15) / 16);

  rpu::vcfg_set_valu(rpu::vcfg_valu_target::imm0, (half)1.0f);
  rpu::vcfg_set_valu(rpu::vcfg_valu_target::imm1, (half)1.0f);
  rpu::vcfg_set_valu(rpu::vcfg_valu_target::imm2, (half)1.0f);
  VFP8_PROLOGUE

  {
    DDR_large bg = wv + (long)n_base * AK32 * 16 + (long)coreId_u * 2;
    LoopStepInfo bd[2] = {{&lp[1], AK32}, {&lp[0], (short)1}};
    FragVData bv(b_raw, bd);
    LoopStepInfo bs[2] = {
        {&lp[1], (int)AK32 * (int)4096, rpu::__AGran::a_g1B},
        {&lp[0], (int)4096, rpu::__AGran::a_g1B}};
    FragSData bw(bg, bs);
#pragma rpu_hwloop_ul
    for (lp[1] = 0; lp[1] < n_count; ++lp[1]) {
#pragma rpu_hwloop_ul
      for (lp[0] = 0; lp[0] < AK32; ++lp[0])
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
    for (short t = 0; t < n_count; ++t)
      rpu::vldExecute_async(biasv + t, bias, (short)((n_base + t) * 16));
  }

  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_l, (short)0);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_h, (short)0);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::scale_allch_l, fp8::kVmatScaleAllChLo);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::scale_allch_h, fp8::kVmatScaleAllChHi);
  constexpr short fmt_f8_to_f16 =
      rpu::acc_format::acc_fp32 | rpu::dst_format::dst_fp16 |
      rpu::rs0_format::rs0_fp8_e4m3 | rpu::rs1_format::rs1_fp8_e4m3;
  __builtin_rhvm_vmat_set_tsize(AK, n_count, fmt_f8_to_f16);
  __builtin_rhvm_vmat_set_tstep0(0, 1, 1, fmt_f8_to_f16);
  __builtin_rhvm_vmat_set_tstep1(1, 0, AK, fmt_f8_to_f16);
  LoopOutInfo oi[1] = {{(short)0}};
  LoopClrInfo ci[1] = {{(short)0}};
  LoopOutLPAttr oa(oi);
  LoopClrLPAttr ca(ci);

  half *av_h = reinterpret_cast<half *>(av);
  auto load_a_tile = [&](short m_idx, short slot) {
    const unsigned short row = (unsigned short)(m_idx * 16) + threadId;
    const unsigned short row_safe = row < rows ? row : (unsigned short)(rows - 1);
    rpu::vldSetTsize32B(AK32, 1);
    rpu::vldSetTstep32B_0((short)1, (int)16);
    rpu::vldSetTstep32B_1((short)0, (int)0);
    rpu::vldRepeat_async(a_raw + slot * AK32, av_h + (int)row_safe * (VFP8_K / 2), (short)0);
  };

  auto epilogue_store = [&](short m_idx, short slot) {
    auto *rt = r + slot * AN;
    const unsigned short block_row0 = (unsigned short)(m_idx * 16);
    const unsigned short row = block_row0 + threadId;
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
    rpu::valuSetTstep0((short)1, (short)1, (short)1);
    rpu::valuRepeat_async(rt, rt, biasv, rpu::__ValuOpc::add);
    rpu::fenceValu(0);
    VFP8_EPILOGUE(rt, sc, n_base, m_idx, rows)

#if VFP8_SPLIT_QKV
    half *plane = n_base < 8 ? rv : (n_base < 16 ? kv : vv);
    const short local_col = (short)((n_base & 7) * 16);
    half *dst = plane + (int)row * 128 + (int)local_col;
#else
    half *dst = rv + (int)row * VFP8_N + (int)n_base * 16;
#endif
    if ((unsigned short)(block_row0 + 15) < rows) {
      rpu::vstSetTsize32B(n_count, 1);
      rpu::vstSetTstep32B_0((short)1, (int)16);
      rpu::vstSetTstep32B_1((short)0, (int)0);
      rpu::vstRepeat_async(rt, dst, (short)0);
    } else {
      const short live = row < rows ? (short)1 : (short)0;
      for (short e = 0; e < live; ++e) {
        for (short t = 0; t < n_count; ++t)
          rpu::vstExecute_async(rt + t, dst, (short)(t * 16));
      }
    }
  };

  load_a_tile(0, 0);
  rpu::fenceVld(0);

  for (short m = 0; m < mt; ++m) {
    const short cur = (short)(m & 1);
    const short nxt = (short)(cur ^ 1);
    rpu::vmatRepeat_async(r + cur * AN, a8 + cur * AK, b8, &oa, &ca);
    if (m > 0) epilogue_store((short)(m - 1), nxt);
    if (m + 1 < mt) load_a_tile((short)(m + 1), nxt);
    rpu::fenceVmat(0);
    if (m + 1 < mt) rpu::fenceVld(0);
    if (m > 0) rpu::fenceVst(0);
  }
  epilogue_store((short)(mt - 1), (short)((mt - 1) & 1));
  rpu::fenceVst(0);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::scale_allch_h, fp8::kVmatScaleOneHi);
}

#else
__rprog__ void VFP8_ENTRY(char *av, half *a_scale, DDR_large wv, DDR_large wsv,
                          half *rv, half *bias, unsigned short rows) {
  constexpr short AK = VFP8_K / 16;
  constexpr short AK32 = VFP8_K / 32;
  constexpr short AN = VFP8_TN / 16;
  constexpr short AM = VFP8_TM / 16;
  __local__ f8e4m3v16 b8[AN * AK];
  __local__ f8e4m3v16 a8[AM * AK];
  __local__ f16v16 r[AM * AN];
  __local__ f16v16 biasv[AN];
  __local__ f16v16 sw[AN];
  __local__ f16v16 sa[AM];
  short lp[2];
  fp8::vf16 *b_raw = reinterpret_cast<fp8::vf16 *>(b8);
  fp8::vf16 *a_raw = reinterpret_cast<fp8::vf16 *>(a8);

  const short total_nt = VFP8_N / 16;
  const short n_base = (short)blockIdx.x * AN;
  if (n_base >= total_nt) return;
  const short n_count = (total_nt - n_base) < AN ? (short)(total_nt - n_base) : AN;
  const short mt = (short)((rows + 15) / 16);

  rpu::vcfg_set_valu(rpu::vcfg_valu_target::imm0, (half)1.0f);
  rpu::vcfg_set_valu(rpu::vcfg_valu_target::imm1, (half)1.0f);
  rpu::vcfg_set_valu(rpu::vcfg_valu_target::imm2, (half)1.0f);

  {
    DDR_large bg = wv + (long)n_base * AK32 * 16 + (long)coreId_u * 2;
    LoopStepInfo bd[2] = {{&lp[1], AK32}, {&lp[0], (short)1}};
    FragVData bv(b_raw, bd);
    LoopStepInfo bs[2] = {
        {&lp[1], (int)AK32 * (int)4096, rpu::__AGran::a_g1B},
        {&lp[0], (int)4096, rpu::__AGran::a_g1B}};
    FragSData bw(bg, bs);
#pragma rpu_hwloop_ul
    for (lp[1] = 0; lp[1] < n_count; ++lp[1]) {
#pragma rpu_hwloop_ul
      for (lp[0] = 0; lp[0] < AK32; ++lp[0])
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
    for (short t = 0; t < n_count; ++t)
      rpu::vldExecute_async(biasv + t, bias, (short)((n_base + t) * 16));
  }

  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_l, (short)0);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_h, (short)0);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::scale_allch_l, fp8::kVmatScaleAllChLo);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::scale_allch_h, fp8::kVmatScaleAllChHi);
  constexpr short fmt_f8_to_f16 =
      rpu::acc_format::acc_fp32 | rpu::dst_format::dst_fp16 |
      rpu::rs0_format::rs0_fp8_e4m3 | rpu::rs1_format::rs1_fp8_e4m3;
  __builtin_rhvm_vmat_set_tsize(AK, n_count, fmt_f8_to_f16);
  __builtin_rhvm_vmat_set_tstep0(0, 1, 1, fmt_f8_to_f16);
  __builtin_rhvm_vmat_set_tstep1(1, 0, AK, fmt_f8_to_f16);
  LoopOutInfo oi[1] = {{(short)0}};
  LoopClrInfo ci[1] = {{(short)0}};
  LoopOutLPAttr oa(oi);
  LoopClrLPAttr ca(ci);

  half *av_h = reinterpret_cast<half *>(av);
  for (short m0 = 0; m0 < mt; m0 += AM) {
    const short m_count = (mt - m0) < AM ? (short)(mt - m0) : AM;
    rpu::vldSetTsize32B(AK32, 1);
    rpu::vldSetTstep32B_0((short)1, (int)16);
    rpu::vldSetTstep32B_1((short)0, (int)0);
    for (short mi = 0; mi < m_count; ++mi) {
      const unsigned short row = (unsigned short)((m0 + mi) * 16) + threadId;
      const unsigned short row_safe = row < rows ? row : (unsigned short)(rows - 1);
      rpu::vldRepeat_async(a_raw + mi * AK32, av_h + (int)row_safe * (VFP8_K / 2), (short)0);
      rpu::vldExecute_async(sa + mi, a_scale + (int)row_safe * 16, (short)0);
    }
    rpu::fenceVld(0);
    if (m0 > 0) rpu::fenceVst(0);

    for (short mi = 0; mi < m_count; ++mi)
      rpu::vmatRepeat_async(r + mi * AN, a8 + mi * AK, b8, &oa, &ca);
    rpu::fenceVmat(0);

    rpu::valuSetTsize(n_count, m_count);
    rpu::valuSetTstep0((short)1, (short)1, (short)1);
    rpu::valuSetTstep1((short)AN, (short)AN, (short)0);
    rpu::valuRepeat_async(r, r, sw, rpu::__ValuOpc::mul);
    rpu::fenceValu(0);
    rpu::valuSetTstep0((short)1, (short)1, (short)0);
    rpu::valuSetTstep1((short)AN, (short)AN, (short)1);
    rpu::valuRepeat_async(r, r, sa, rpu::__ValuOpc::mul);
    rpu::fenceValu(0);
    rpu::valuSetTstep0((short)1, (short)1, (short)1);
    rpu::valuSetTstep1((short)AN, (short)AN, (short)0);
    rpu::valuRepeat_async(r, r, biasv, rpu::__ValuOpc::add);
    rpu::fenceValu(0);

    rpu::vstSetTsize32B(n_count, 1);
    rpu::vstSetTstep32B_0((short)1, (int)16);
    rpu::vstSetTstep32B_1((short)0, (int)0);
    for (short mi = 0; mi < m_count; ++mi) {
      const unsigned short block_row0 = (unsigned short)((m0 + mi) * 16);
      const unsigned short row = block_row0 + threadId;
      half *cr = rv + (int)row * VFP8_N + (int)n_base * 16;
      if ((unsigned short)(block_row0 + 15) < rows) {
        rpu::vstRepeat_async(r + mi * AN, cr, (short)0);
      } else {
        const short live = row < rows ? (short)1 : (short)0;
        for (short e = 0; e < live; ++e) {
          for (short t = 0; t < n_count; ++t)
            rpu::vstExecute_async(r + mi * AN + t, cr, (short)(t * 16));
        }
      }
    }
  }
  rpu::fenceVst(0);
  rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::scale_allch_h, fp8::kVmatScaleOneHi);
}
#endif
