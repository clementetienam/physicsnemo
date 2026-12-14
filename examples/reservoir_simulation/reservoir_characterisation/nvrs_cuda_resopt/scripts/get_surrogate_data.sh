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
# get_surrogate_data.sh -- the Norne surrogate's training tensors (surrogate/data) and corner-point
# deck (surrogate/simulator_data).  They are too large for a plain git push and are already tracked,
# through Git LFS, in the sibling folder examples/reservoir_simulation/norne; this copies them here.
#
#   bash scripts/get_surrogate_data.sh            # pull the LFS objects if needed, then copy
#   bash scripts/get_surrogate_data.sh --check    # report what is present, copy nothing
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NORNE="$(cd "$HERE/../norne" 2>/dev/null && pwd || true)"
if [[ -z "$NORNE" ]]; then
  echo "get_surrogate_data: ../norne not found beside $HERE" >&2
  echo "  clone with: git sparse-checkout add examples/reservoir_simulation/norne" >&2
  exit 1
fi
check_only=0
[[ "${1:-}" == "--check" ]] && check_only=1
for d in data simulator_data; do
  src="$NORNE/$d"
  dst="$HERE/surrogate/$d"
  if [[ ! -d "$src" ]]; then
    echo "get_surrogate_data: $src missing" >&2
    exit 1
  fi
  # an LFS pointer is a ~130-byte text file starting with "version https://git-lfs"
  if grep -rlq "^version https://git-lfs" "$src" 2>/dev/null; then
    if (( check_only )); then
      echo "  $d: LFS pointers only (run without --check to pull)"
      continue
    fi
    echo "  $d: pulling the LFS objects"
    # (cd "$NORNE/../../.." && git lfs pull --include="examples/reservoir_simulation/norne/$d/**")
    # the path of norne/ inside whichever repository holds it (GitLab: norne/, GitHub: .../reservoir_characterisation/norne)
    _top="$(git -C "$NORNE" rev-parse --show-toplevel)"; _rel="$(realpath --relative-to="$_top" "$NORNE")"
    (cd "$_top" && git lfs pull --include="$_rel/$d/**")
  fi
  if (( check_only )); then
    echo "  $d: $(du -sh "$src" | cut -f1) in norne, $( [[ -d "$dst" ]] && du -sh "$dst" | cut -f1 || echo none) here"
    continue
  fi
  mkdir -p "$dst"
  cp -ru "$src/." "$dst/"
  echo "  $d: $(du -sh "$dst" | cut -f1) in surrogate/$d"
done
