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

"""Generic autoregressive surrogate for any NVRS-CUDA case (see README section 'Generic surrogate').

eclio    readers for EGRID / INIT / UNRST / SMSPEC / UNSMRY and the deck's COMPDAT
dataset  NVRS runs -> scaled states, control maps, pair lists
model    FlowMap (grid-agnostic FNO increment map, no absolute time) and WellHead
train    python -m generic_ar.train --runs ... --deck ...
infer    python -m generic_ar.infer --model ... --run ... --deck ... [--times ...]
"""
