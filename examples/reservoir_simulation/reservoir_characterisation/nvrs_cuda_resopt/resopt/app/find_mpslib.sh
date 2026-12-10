#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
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
