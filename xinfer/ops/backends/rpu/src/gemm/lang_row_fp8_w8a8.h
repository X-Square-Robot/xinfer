// Copyright 2026 X-Square Robot. SPDX-License-Identifier: Apache-2.0
// Native 2.00x VMAT Per-Token x Per-(Core, Channel) FP8 E4M3FN W8A8 row-parallel
// Language Prefill GEMM (lang_o K_core=256, lang_down K_core=768, N=2048, M=1..512).
// Uses 32B-paired DDR weight layout [N/16][K_core/32][core 8][16 n][32 k] for full
// DDR burst bandwidth + 2D vmatRepeat_async + 2D valuRepeat_async + 32B vstRepeat.
// ABI (32-bit slots): av [0:1], a_scale [2:3], wv/256 [4:5], wsv/256 [6:7],
//   rv [8:9], rows [10].
#pragma once

#include "__clang_rpu_builtin_vars.h"
#include "../quant/fp8_common.h"

#if LANG_K <= 0 || LANG_N <= 0 || LANG_TN <= 0 || LANG_TM <= 0 || \
    LANG_K % 32 || LANG_N % 16 || LANG_TN % 16 || LANG_TM % 16
#error "lang_row_fp8_w8a8 requires K multiple of 32 and N/TN/TM multiples of 16"
#endif

__rprog__ void LANG_ENTRY(char *av, half *a_scale, DDR_large wv, DDR_large wsv,
                          half *rv, unsigned short rows) {
  constexpr short AK = LANG_K / 16;
  constexpr short AK32 = LANG_K / 32;
  constexpr short AN = LANG_TN / 16;
  constexpr short AM = LANG_TM / 16;
  __local__ f8e4m3v16 b8[AN * AK];
  __local__ f8e4m3v16 a8[AM * AK];
  __local__ f16v16 r[AM * AN];
  __local__ f16v16 sw[AN];
  __local__ f16v16 sa[AM];
  short lp[2];
  fp8::vf16 *b_raw = reinterpret_cast<fp8::vf16 *>(b8);
  fp8::vf16 *a_raw = reinterpret_cast<fp8::vf16 *>(a8);

  const short total_nt = LANG_N / 16;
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
      rpu::vldRepeat_async(a_raw + mi * AK32, av_h + (int)row_safe * (LANG_K / 2), (short)0);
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

    rpu::vstSetTsize32B(n_count, 1);
    rpu::vstSetTstep32B_0((short)1, (int)16);
    rpu::vstSetTstep32B_1((short)0, (int)0);
    for (short mi = 0; mi < m_count; ++mi) {
      const unsigned short block_row0 = (unsigned short)((m0 + mi) * 16);
      const unsigned short row = block_row0 + threadId;
      half *cr = rv + (int)row * LANG_N + (int)n_base * 16;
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
