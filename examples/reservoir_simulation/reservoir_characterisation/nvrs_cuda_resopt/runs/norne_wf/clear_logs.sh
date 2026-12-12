#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: Clement Etienam
#
# Clear the GUI log panels of the given steps before a restart: marks the chain log
# (norne110.log) so the GUI shows nothing of the earlier run, and moves inference reruns
# started by hand (inference_*.log) into stale_logs/.  Nothing is deleted.
#   bash clear_logs.sh compare allsteps hm place      (steps: train metrics ccr compare allsteps truedata hm place)
cd "$(dirname "$0")"
mkdir -p stale_logs
for s in "$@"; do
  echo "== log cleared: $s ($(date))" >> norne110.log
  case "$s" in
    compare)  for f in inference_*.log; do [[ -e "$f" && "$f" != *allsteps* ]] && mv "$f" stale_logs/; done ;;
    allsteps) for f in inference_allsteps*.log; do [[ -e "$f" ]] && mv "$f" stale_logs/; done ;;
  esac
done
exit 0
