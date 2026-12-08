// Copyright 2026 X-Square Robot. SPDX-License-Identifier: Apache-2.0
// Install-time per-(core, channel) FP8 E4M3FN quantization of a row-parallel
// FP16 weight already in DDR (production TP8 tiles) into 32B-paired FP8 W8A8 DDR layout.
//
// Input  src: FP16 [N/16][KC][core 8][16 n][16 k]   (512 B/tile, stride 4 KiB/kc)
// Output q:   FP8  [N/16][KC/2][core 8][16 n][32 k] (512 B/tile, stride 4 KiB/kc32)
// Output ws:  FP16 [N/16][core 8][16 rep][16 n]     (512 B per (nb, core))
// Grid: N/16 blocks per core.
// Callers define FP8Q_NAME and FP8Q_KC (K_core/16: 8, 16, 32, or 48; must be even).
// ABI (32-bit slots, DDR address>>8): src [0:1], q [2:3], w_scale [4:5].
#pragma once

#include "__clang_rpu_builtin_vars.h"
#include "fp8_common.h"
using namespace rpu;

__rprog__ void FP8Q_NAME(DDR_large src, DDR_large q, DDR_large w_scale) {
  constexpr short KC = FP8Q_KC;
  constexpr short KC32 = KC / 2;
  constexpr short kAbsChunk = KC < 32 ? KC : 32;
  __local__ f16v16 v[KC];
  __local__ f8e4m3v16 q8[KC];
  __local__ f16v16 tmp[kAbsChunk];
  __local__ f16v16 acc_abs[1], t0[1], t1[1], sw_out[1];
  short loop[1];
  const long nb = (long)blockIdx.x;
  const long core = (long)coreId_u;

  vcfg_set_valu(vcfg_valu_target::imm0, (half)1.0f);
  vcfg_set_valu(vcfg_valu_target::imm1, (half)1.0f);
  vcfg_set_valu(vcfg_valu_target::imm2, (half)1.0f);
  valuExecute(acc_abs, (half)0.0f, (half)0.0f, __ValuOpc::add);

  DDR_large in = src + (nb * KC * 8 + core) * 2;
  LoopStepInfo vd_s[1] = {{&loop[0], (short)1}};
  FragVData vd(v, vd_s);
  LoopStepInfo vs_s[1] = {{&loop[0], (int)4096, __AGran::a_g1B}};
  FragSData vs(in, vs_s);
#pragma rpu_hwloop_ul
  for (loop[0] = 0; loop[0] < KC; ++loop[0])
    vldExecute_async(vd, vs, (short)(threadId * 32));
  fenceVld((short)0);

  for (short c = 0; c < KC; c += kAbsChunk) {
    const short n = (KC - c) < kAbsChunk ? (short)(KC - c) : kAbsChunk;
    vcfg_set_valu(vcfg_valu_target::imm1, (half)-1.0f);
    valuSetTsize(n, 1);
    valuSetTstep0((short)1, (short)1, (short)1);
    valuSetTstep1((short)0, (short)0, (short)0);
    valuRepeat(tmp, v + c, v + c, __ValuOpc::max);
    vcfg_set_valu(vcfg_valu_target::imm1, (half)1.0f);
    vcfg_set_valu(vcfg_valu_target::acc_init_fp16, (half)0.0f);
    valuSetTsize(n, 1);
    valuSetTstep0((short)0, (short)1, (short)0);
    valuRepeat(t0, tmp, (half)0.0f, __ValuOpc::max_pool);
    valuExecute(acc_abs, acc_abs, t0, __ValuOpc::max);
  }
  const half amax = fp8::reduce_lanes_max(acc_abs, t0);
  const fp8::RowScale rs = fp8::make_row_scale(amax, t0, t1);

  valuSetTsize(KC, 1);
  valuSetTstep0((short)1, (short)1, (short)0);
  valuSetTstep1((short)0, (short)0, (short)0);
  vcfg_set_valu(vcfg_valu_target::imm0, rs.p2);
  valuRepeat(v, v, (half)0.0f, __ValuOpc::add);
  vcfg_set_valu(vcfg_valu_target::imm0, rs.p1);
  vcfg_set_valu(vcfg_valu_target::imm2, rs.inv_m);
  valuRepeat(v, v, (half)0.0f, __ValuOpc::add);
  vcfg_set_valu(vcfg_valu_target::imm0, (half)1.0f);
  vcfg_set_valu(vcfg_valu_target::imm2, (half)1.0f);
  valuRepeat(v, v, (half)fp8::kClampMax, __ValuOpc::min);
  valuRepeat(v, v, (half)(-fp8::kClampMax), __ValuOpc::max);
#pragma rpu_hwloop_ul
  for (short i = 0; i < KC; ++i)
    valuExecute(q8 + i, v + i, (half)0.0f, __ValuOpc::add);

  fp8::vf16 *q32 = reinterpret_cast<fp8::vf16 *>(q8);
  DDR_large out = q + (nb * KC32 * 8 + core) * 2;
  LoopStepInfo qd_s[1] = {{&loop[0], (short)1}};
  FragVData qd(q32, qd_s);
  LoopStepInfo qs_s[1] = {{&loop[0], (int)4096, __AGran::a_g1B}};
  FragSData qs(out, qs_s);
#pragma rpu_hwloop_ul
  for (loop[0] = 0; loop[0] < KC32; ++loop[0])
    vstExecute_async(qd, qs, (short)(threadId * 32));

  fp8::pack_weight_scale_tile(sw_out, amax, t0, t1);
  fp8::reset_valu_fp16(t0);
  DDR_large s_out = w_scale + (nb * 8 + core) * 2;
  vstExecute_async(sw_out, s_out, (short)(threadId * 32));
  fenceVst((short)0);
}
