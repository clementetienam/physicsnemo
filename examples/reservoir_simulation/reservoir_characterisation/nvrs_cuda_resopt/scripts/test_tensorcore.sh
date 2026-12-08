#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Clement Etienam

# Build and run NVRS-CUDA's Tensor Core Jacobian check (README: "Test the factorisation").
#   bash scripts/test_tensorcore.sh            -> runs tf32 and fp32 on GPU 0
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/nvrs_env.sh"
cd "$NVRS_CUDA_DIR"
make -j"$(nproc)" TENSORCORE=1 CUTLASS_DIR="$NVRS_CUDA_DIR/../../cutlass" test_tc_jacobian > /tmp/tctest_build.log 2>&1 \
  || { echo "BUILD FAILED"; tail -20 /tmp/tctest_build.log; exit 1; }
for p in tf32 fp32; do
  echo "=== test_tc_jacobian $p"
  CUDA_VISIBLE_DEVICES="${GPU:-0}" ./test_tc_jacobian "$p" 2>&1 | tail -15
done
