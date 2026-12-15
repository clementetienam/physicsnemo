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
# Norne well placement (locations and rates) on the model history matched by the norne110 chain.
#   1. hm_to_deck.py writes the matched model (champion of the HM competition, inverse/competition.py) as a deck, exactly as labelling
#      writes a member (permx.dat, porosity.dat, multflt.dat + NVRS wrapper deck).
#   2. resopt's optimise stage (placement.yaml): GA over 4 producers + 2 injectors, NPV over
#      3650 days, every candidate on the CRM proxy; then ONE NVRS-CUDA run of the best plan (GPU 1).
# Run it only after run_inverse.py has finished:  .\runs\norne_wf\placement.ps1  [-Which MEAN]
param([string]$Which = "AUTO")   # AUTO: the matched model with the best R2 to the true data (HM_MODELS.joblib)
$ErrorActionPreference = "Stop"
$R = "G:\NVIDIA\DevTech_work\physicsnemo_src\examples\reservoir_simulation\nvrs_cuda_resopt"
$best = if ($Which -in @("AUTO", "P10", "P50", "P90")) { "$R\surrogate\RESULTS\HM_RESULTS\HM_MODELS.joblib" } else { "$R\surrogate\RESULTS\HM_RESULTS\${Which}_RESERVOIR_MODEL\${Which}_RESERVOIR_MODEL.pkl.gz" }
if (-not (Test-Path $best)) { throw "no history-matched model yet: $best (run_inverse.py has not finished)" }

wsl -e bash -c "source /root/physicsnemo_venv/bin/activate && python /mnt/g/NVIDIA/DevTech_work/physicsnemo_src/examples/reservoir_simulation/nvrs_cuda_resopt/runs/norne_wf/hm_to_deck.py --which $Which"
if ($LASTEXITCODE -ne 0) { throw "hm_to_deck.py failed" }

# the optimise stage writes runs\optimise: keep what is there (e.g. the 2026-12-01 results)
$env:RESOPT_NVRS_HOME = "/root/nvrs_build"   # the build that labelled the training data
Set-Location $R
# two quick searches (per-well hybrid and CRM proxy), each winning plan run once with NVRS-CUDA,
# the plan with the higher NVRS NPV is the answer (runs/optimise, placement_competition.json)
# Windows PowerShell turns any stderr line of a native command into a terminating error under "Stop"
# (the per-well service logs its status on stderr): Continue for this call, the exit code decides
$ErrorActionPreference = "Continue"
# & "$R\.venv\Scripts\python.exe" "$R\runs\norne_wf\placement_competition.py" 2>&1 |
# (2026-12-15) NVRS-CUDA forward: GA on locations, then SLSQP on rates, under an hour on both GPUs.
# NORNE_PLACE_MODE=surrogate runs the earlier surrogate competition instead.
$script = if ($env:NORNE_PLACE_MODE -eq "surrogate") { "placement_competition.py" } else { "placement_nvrs.py" }
& "$R\.venv\Scripts\python.exe" "$R\runs\norne_wf\$script" 2>&1 |
    Tee-Object -FilePath "$R\runs\norne_wf\placement.log"
if ($LASTEXITCODE -ne 0) { throw "placement failed" }
