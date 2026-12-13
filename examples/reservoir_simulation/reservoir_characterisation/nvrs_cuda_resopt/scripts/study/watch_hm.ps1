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
# Live per-iteration loss of the running history matching: iterations, loss per member, run
# start / finish, the NVRS best-member rows.  Usage: watch_hm.ps1 <log name in runs\study>.
# Ctrl-C to stop watching (the HM keeps running).
param([string]$name = 'rerun_norne6.log')
$log = Join-Path 'G:\NVIDIA\DevTech_work\physicsnemo_src\examples\reservoir_simulation\nvrs_cuda_resopt\runs\study' $name
$pat = 'saved|calibrated ensemble|loss per member|iter |assimilation|Norne data setup|ES-MDA|EnKF|EKI|aREKI|EnRML|iES|misfit| start$|finished in|FAILED|compare: |assimilated window|MAP \('
Get-Content -Path $log -Wait -Tail 60 | Where-Object { $_ -match $pat -and $_ -notmatch 'Warning' }
