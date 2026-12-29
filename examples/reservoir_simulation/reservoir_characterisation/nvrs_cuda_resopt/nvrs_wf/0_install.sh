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
#
# 0_install.sh -- everything, once: Python + PyTorch, PhysicsNeMo and the surrogate's packages,
# NVRS-CUDA with HYPRE/AmgX/Ginkgo (built for the GPU it finds: sm_100 on GB200), the Norne data, and
# the surrogate's Norne deck and tensors from ../norne (scripts/get_surrogate_data.sh, Git LFS).
# Only what is missing is installed, so run it again after a failure.
#
#   bash nvrs_wf/0_install.sh
set -eo pipefail
cd "$(dirname "$0")/.."
echo "== install $(date)"
echo "  \$ ./install.sh"; bash ./install.sh
echo "  \$ bash scripts/get_surrogate_data.sh"; bash scripts/get_surrogate_data.sh   # Norne deck + tensors from ../norne (Git LFS)
echo "  \$ ./install.sh check"; bash ./install.sh check
