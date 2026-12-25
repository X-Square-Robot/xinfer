# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""TileLang HiFloat8 static quantization and CANN QuantParam kernels for Ascend 950DT.

Kernels:
- ``hf8_static_quant``: static per-tensor BF16 -> HiFloat8 quantization over flat ``rows * cols``
  elements (``cols % 32 == 0``), compiled from runtime-shape-generic ``hf8_static_quant.asc``.
- ``hf8_scale_to_qparam`` / ``hf8_scale_to_qparam_bias``: single-core graph-safe FP32 scale
  to ``uint64`` CANN QuantParam (and optional pre-divided FP32 bias) conversion for cold capture.
"""

from pathlib import Path

import tilelang.ascend.language as T

from hifp8._common import safe_scale_factors

_HERE = Path(__file__).resolve().parent

COMPILE_OPTIONS = (f"-I{_HERE}",)

STATIC_ASCENDC = {
    "hf8_static_quant": str(_HERE / "hf8_static_quant.asc"),
}


def hf8_scale_to_qparam():
    """Single-core FP32 ``a_scale * w_scale`` -> ``uint64`` CANN QuantParam."""

    @T.prim_func
    def main(qh: T.handle, ah: T.handle, wh: T.handle):
        qparam = T.match_buffer(qh, (2,), "uint32")
        a_s = T.match_buffer(ah, (1,), "float32")
        w_s = T.match_buffer(wh, (1,), "float32")
        with T.Kernel(1) as _:
            a_ub = T.alloc_shared((64,), "float32")
            w_ub = T.alloc_shared((64,), "float32")
            q_ub = T.alloc_shared((64,), "uint32")
            T.copy(a_s[0:1], a_ub[0:1])
            T.copy(w_s[0:1], w_ub[0:1])
            prod = a_ub[0] * w_ub[0]
            q_ub[0] = T.reinterpret("uint32", prod) & T.uint32(0xFFFFE000)
            q_ub[1] = T.uint32(0x00004000)
            T.copy(q_ub[0:2], qparam[0:2])

    return main


def hf8_scale_to_qparam_bias(tile_elems=2048):
    """Single-core ``uint64`` CANN QuantParam + pre-divided FP32 bias ``bias / combined_scale``."""

    @T.prim_func
    def main(qh: T.handle, boh: T.handle, ah: T.handle, wh: T.handle, bh: T.handle, n_elems: T.int64):
        qparam = T.match_buffer(qh, (2,), "uint32")
        bias_out = T.match_buffer(boh, (n_elems,), "float32")
        a_s = T.match_buffer(ah, (1,), "float32")
        w_s = T.match_buffer(wh, (1,), "float32")
        bias_in = T.match_buffer(bh, (n_elems,), "float32")
        with T.Kernel(1) as _:
            a_ub = T.alloc_shared((64,), "float32")
            w_ub = T.alloc_shared((64,), "float32")
            q_ub = T.alloc_shared((64,), "uint32")
            f_ub = T.alloc_shared((tile_elems + 64,), "float32")
            o_ub = T.alloc_shared((tile_elems + 64,), "float32")

            T.copy(a_s[0:1], a_ub[0:1])
            T.copy(w_s[0:1], w_ub[0:1])
            prod = a_ub[0] * w_ub[0]
            eff = T.if_then_else(prod > T.float32(0.0), prod, T.float32(1.0))
            pre_mul, inv_prod = safe_scale_factors(eff)
            a_ub[1] = pre_mul
            a_ub[2] = inv_prod
            pm_val = a_ub[1]
            iv_val = a_ub[2]
            q_ub[0] = T.reinterpret("uint32", eff) & T.uint32(0xFFFFE000)
            q_ub[1] = T.uint32(0x00004000)
            T.copy(q_ub[0:2], qparam[0:2])

            n_tiles = T.cast((n_elems + tile_elems - 1) // tile_elems, "int32")
            for ti in T.serial(n_tiles):
                off = T.cast(ti, "int64") * tile_elems
                rem = n_elems - off
                take = T.if_then_else(rem < tile_elems, rem, T.int64(tile_elems))
                n_vec = T.cast((take + 63) // 64, "int32")
                T.copy(bias_in[off : off + take], f_ub[0 : take])
                with T.SimdVF():
                    m32 = T.simd.pset(32, "PAT_ALL")
                    vpre = T.simd.vdup(pm_val, "float32")
                    vinv = T.simd.vdup(iv_val, "float32")
                    for vi in T.serial(n_vec):
                        vo = vi * 64
                        v = T.simd.vmul(T.simd.vmul(T.simd.vld(f_ub[vo]), vpre, m32), vinv, m32)
                        T.simd.vsts(o_ub[vo], v, m32, dist="NORM_B32")
                T.copy(o_ub[0 : take], bias_out[off : off + take])

    return main


def build_programs():
    yield "hf8_scale_to_qparam", hf8_scale_to_qparam()
    yield "hf8_scale_to_qparam_bias", hf8_scale_to_qparam_bias()
