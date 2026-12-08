#!/usr/bin/env bash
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

# Authors: Clement Etienam, Tsubasa Onishi, Oleg Ovcharenko,
#          Nick Luiken, Issam Said
#
# spe10_hypre_screen.sh -- the SPE10 run of hypre_screen.sh.
#
#   ./scripts/spe10_hypre_screen.sh                  # every candidate
#   ./scripts/spe10_hypre_screen.sh fast0_reuse10    # just these
#
# First 100 days of decks/SPE10_MATCHED.DATA, one GB200 (16 Sep 2026):
#   amgx           16.2 s  Krylov  4626  Newton 173
#   fast1_reuse0   49.5 s  Krylov 14532  Newton 257   (the deck, HYPRE)
#   fast1_reuse10  56.1 s  Krylov 20944  Newton 343
#   fast0_reuse0   28.6 s  Krylov  3603  Newton 193
#   fast0_reuse10  23.4 s  Krylov  5656  Newton 171   (the HYPRE arm now)
exec env CASE=SPE10 "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/hypre_screen.sh" "$@"
