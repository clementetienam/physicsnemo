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

# build_container.sh -- the NVIDIA HPC SDK container, with this folder mounted.
#
#   ./build_container.sh            # build the image (first time), then a shell in /workspace/project
#   ./build_container.sh check      # prove MPI can send a GPU buffer
#   ./build_container.sh help       # every option (simulator/build_container.sh)
#
# The image is the simulator's (simulator/Dockerfile): nvcc, the CUDA libraries, NCCL and a
# CUDA-aware Open MPI matched to the CUDA version this machine's driver reports.  This
# wrapper mounts the folder above nvrs_cuda_resopt (the three folders) instead of simulator/, and publishes
# the app on port 8770 of this machine (RESOPT_PORT to change it).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# export MOUNT="${MOUNT:-$HERE}"
# the folder that holds norne/, nvrs_cuda_resopt/ and reservoir_simulator/ is mounted, so the shell opens
# in /workspace/project with the three folders; then: cd nvrs_cuda_resopt (README, 2026-12-14)
export MOUNT="${MOUNT:-$(dirname "$HERE")}"
export NAME="${NAME:-resopt}"
export NVRS_GUI_PORT="${RESOPT_PORT:-8770}"
exec bash "$HERE/simulator/build_container.sh" "$@"
