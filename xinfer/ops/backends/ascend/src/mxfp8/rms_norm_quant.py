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

"""Zero-centered (add-)RMSNorm and 1x128 MXFP8 shared-scale quantization (static AscendC SIMD)."""

from pathlib import Path

_HERE = Path(__file__).resolve().parent

MAX_K = 8192

COMPILE_OPTIONS = (f"-I{_HERE}",)

STATIC_ASCENDC = {
    "zc_rmsnorm_mx_quant": str(_HERE / "mx_rmsnorm_quant.asc"),
}


def build_programs():
    return ()
