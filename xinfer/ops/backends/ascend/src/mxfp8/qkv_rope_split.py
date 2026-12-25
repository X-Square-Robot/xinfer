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

"""General fused MXFP8 QKV bias + partial rotate-half RoPE + BF16 split kernel (static AscendC SIMD)."""

from pathlib import Path

_HERE = Path(__file__).resolve().parent

MAX_HEAD_DIM = 512
MAX_SEC = 4096

# Round FP32 products separately (no FMA contraction) to match PyTorch rope_qk_heads bit-for-bit.
COMPILE_OPTIONS = (f"-I{_HERE}", "-ffp-contract=off")

STATIC_ASCENDC = {
    "qkv_rope_split_bf16": str(_HERE / "mx_qkv_rope_split.asc"),
}


def build_programs():
    return ()
