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
# Folders holding the MPSlib programs (mps_snesim_tree, ...), one per line, for the app's
# custom.geostats.mps.exe_folder menu.
for d in /root/mpslib_src /opt/mpslib "$HOME/mpslib" \
         /root/*venv*/lib/python3*/site-packages/mpslib/bin \
         "$HOME"/.local/lib/python3*/site-packages/mpslib/bin \
         "$(dirname "$(command -v mps_snesim_tree 2>/dev/null)" 2>/dev/null)"; do
  [[ -x "$d/mps_snesim_tree" ]] && echo "$d"
done | awk '!s[$0]++'
exit 0
