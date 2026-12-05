# SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
