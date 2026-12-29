#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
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

# Norne precision regression through reservoir_simulator/run_compar_tensor_core.sh, in the Linux build copy.
#   bash scripts/run_regression.sh [DECK] [REPEATS] [GPU]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/nvrs_env.sh"
DECK="${1:-NORNE}"; REPEATS="${2:-1}"; GPU="${3:-0}"
OUT="$HERE/../runs/regression"; mkdir -p "$OUT"
cd "$NVRS_BUILD_DIR"
CUDA_VISIBLE_DEVICES="$GPU" NVRS_IN_CONTAINER=1 REPEATS="$REPEATS" bash ./run_compar_tensor_core.sh "$DECK"
rc=$?
cp -f "$NVRS_CUDA_DIR/benchmark/runs/amgx_compare/summary_${DECK}.txt" "$OUT/" 2>/dev/null
cp -f "$NVRS_CUDA_DIR/benchmark/runs/amgx_compare/${DECK}"_*.log "$OUT/" 2>/dev/null
exit $rc
