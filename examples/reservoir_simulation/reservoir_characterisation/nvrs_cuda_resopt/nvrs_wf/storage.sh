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
# storage.sh -- where the large files go, and a check for room BEFORE a long step (sourced by env.sh).
#
# Labelling writes about RUN_GB per simulation into surrogate/RUNS (Norne: 110 x 0.8 = 88 GB) and
# deletes them when the training data are packed.  They go to the node's own disk when it has room, so
# they neither fill the project folder's quota nor wait for a network drive.
#
#   NVRS_RUNS_DIR=auto|project|<folder>   where the simulations write (default auto)
#   NVRS_WORK=<folder>                    also keep the training data, the held-out runs and the trained
#                                         networks there (about 20 GB), for a small project quota.  A
#                                         folder under /tmp is lost when the session on the node ends.
#   NVRS_SPACE_CHECK=0                    skip the check for room
RUN_GB=${RUN_GB:-0.8}

put_at() {      # put_at PATH TARGET: PATH becomes a link to TARGET; what it holds moves there
  local p="$1" t="$2"; [[ -L "$p" ]] && return 0
  mkdir -p "$(dirname "$p")" "$t"
  if [[ -d "$p" ]]; then
    if [[ -n "$(ls -A "$p")" ]]; then
      [[ -z "$(ls -A "$t")" ]] || { say "STOPPED: both $p and $t hold files; move one away"; exit 1; }
      say "  moving $p to $t"; cp -a "$p/." "$t/" || { say "STOPPED: could not copy $p to $t"; exit 1; }
      rm -rf "$p"
    else rmdir "$p"; fi
  fi
  ln -s "$t" "$p"
}
revive() {      # a link whose folder is gone (/tmp was emptied): make the folder again
  if [[ -L "$1" && ! -e "$1" ]]; then say "  $1 pointed to a folder that is gone: made again, empty"; mkdir -p "$(readlink "$1")"; fi
}
free_gb() {     # free_gb DIR: free GB there; for a disk kept in memory, no more than a third of the free memory
  local f m; f=$(df -Pk "$1" 2>/dev/null | awk 'NR==2 {print int($4/1e6)}')
  if [[ "$(stat -f -c %T "$1" 2>/dev/null)" == tmpfs ]]; then
    m=$(awk '/MemAvailable/ {print int($2/3e6)}' /proc/meminfo); (( m < ${f:-0} )) && f=$m
  fi
  echo "${f:-0}"
}
need_gb() {     # need_gb DIR GB WHAT: stop now if GB cannot be written in DIR (a quota does not show in df)
  [[ "${NVRS_SPACE_CHECK:-1}" == 0 ]] && return 0
  local d="$1" gb="$2" what="$3" t e f
  (( gb > 0 )) || return 0
  t="$d/.space_test_$$"; f=$(free_gb "$d")
  if (( f < gb )); then e="No space left on device ($f GB free)"
  elif [[ "$(stat -f -c %T "$d" 2>/dev/null)" =~ ^(ext|xfs|btrfs|zfs|tmpfs|overlayfs|v9fs) ]]; then   # local disk: df is enough
    say "  room for $what: $gb GB, $f GB free in $d"; return 0
  # network drive: a quota shows only when writing
  elif e=$(LC_ALL=C fallocate -l "${gb}G" "$t" 2>&1); then rm -f "$t"; say "  room for $what: $gb GB, checked in $d"; return 0; fi
  if ! grep -qiE "quota|no space|too large" <<< "$e"; then      # no fallocate on this file system: write it
    say "  checking that $gb GB can be written in $d ..."
    if e=$(LC_ALL=C dd if=/dev/zero of="$t" bs=64M count=$((gb * 16)) 2>&1); then
      rm -f "$t"; say "  room for $what: $gb GB, checked in $d"; return 0; fi
  fi
  rm -f "$t"
  say ""
  say "STOPPED before starting: $what needs $gb GB in $d, and it does not fit."
  say "  reason: $(grep -iE 'quota|space|large|denied|error' <<< "$e" | tail -1)"
  say "  Either free some space there, or put the large files on another disk by running the same"
  say "  command with NVRS_WORK in front, for example:"
  say "      NVRS_WORK=/tmp/nvrs_$(id -un) bash nvrs_wf.sh ..."
  say "  (/tmp is lost when the session on this node ends; use a permanent disk to keep the results)"
  exit 1
}
storage_setup() {   # called by the label and train steps
  local r=$R/surrogate p
  for p in "$r/RUNS" "$r/data" "$r/MODELS/PINO" "$r/MODELS/PHYSICS_ONLY" "$H/val_runs"; do revive "$p"; done
  if [[ -n "${NVRS_WORK:-}" ]]; then
    mkdir -p "$NVRS_WORK"; NVRS_WORK=$(cd "$NVRS_WORK" && pwd)
    put_at "$r/data" "$NVRS_WORK/data"; put_at "$r/MODELS/PINO" "$NVRS_WORK/PINO"; put_at "$r/MODELS/PHYSICS_ONLY" "$NVRS_WORK/PHYSICS_ONLY"; put_at "$H/val_runs" "$NVRS_WORK/val_runs"
    say "  large files : $NVRS_WORK"
  fi
}
runs_setup() {      # the simulations' folder, then the checks for room
  local r=$R/surrogate need have=0 t
  need=$(awk "BEGIN {print int($NTRAIN * $RUN_GB + 1)}")
  if [[ ! -L "$r/RUNS" ]] && [[ ! -d "$r/RUNS" || -z "$(ls -A "$r/RUNS")" ]]; then
    case "${NVRS_RUNS_DIR:-auto}" in
      project) ;;
      auto) if [[ -n "${NVRS_WORK:-}" ]]; then put_at "$r/RUNS" "$NVRS_WORK/RUNS"
            else
              t=${TMPDIR:-/tmp}
              if (( $(free_gb "$t") > need + need / 5 )); then
                put_at "$r/RUNS" "$t/nvrs_runs_$(id -un)_$(cksum <<< "$R" | cut -d' ' -f1)"; fi
            fi ;;
      *) put_at "$r/RUNS" "$NVRS_RUNS_DIR" ;;
    esac
  fi
  mkdir -p "$r/RUNS" "$r/data" "$H/val_runs"
  t=$(cd "$r/RUNS" && pwd -P); say "  simulations : $t (deleted once the training data are packed)"
  have=$(du -sk "$t" 2>/dev/null | awk '{print int($1/1e6)}')    # an earlier attempt's files are written over
  need_gb "$t" $((need - ${have:-0})) "$NTRAIN simulations"
  need_gb "$(cd "$r/data" && pwd -P)" "$(awk "BEGIN {print int($NVAL * $RUN_GB + 3)}")" "the training data and held-out runs"
}
