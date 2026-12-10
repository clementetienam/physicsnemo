#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: Clement Etienam
#
# The Norne steps running on this machine, one line each: "PID COMMAND [NORNE_ALL_STEPS]".
# The GUI calls it to show steps started outside the page (norne110.sh, post_train.sh).
for p in $(pgrep -f '(extract_data|train|moe_ccr|inference|run_inverse|make_true_data)\.py'); do
  [[ "$p" == "$$" ]] && continue
  a=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null) || continue
  case "$a" in *pgrep*|*torchrun*|*norne_ps.sh*|"") continue ;; esac
  e=""
  tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -q '^NORNE_ALL_STEPS=1' && e=" NORNE_ALL_STEPS"
  echo "$p $a$e" | cut -c1-200
done
exit 0
