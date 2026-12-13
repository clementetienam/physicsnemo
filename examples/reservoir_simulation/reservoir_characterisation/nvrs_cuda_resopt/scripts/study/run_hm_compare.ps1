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
# The 7 ensemble methods on Norne's forward (states surrogate + learned states_lstm well model), Norne
# data setup, 500 members, cap 20: the direct runs first, then VCAE; each run's best member in NVRS.
Set-Location 'G:\NVIDIA\DevTech_work\physicsnemo_src\examples\reservoir_simulation\nvrs_cuda_resopt'
$env:PYTHONPATH = '.'; $env:RESOPT_NVRS_HOME = '/root/nvrs_build'; $env:RESOPT_GPU_NAME = 'Ada'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; $env:PYTHONUNBUFFERED = '1'; $env:PYTHONIOENCODING = 'utf-8'
$env:CMP_FWD = 'states_lstm'; $env:CMP_N = '500'; $env:CMP_TABLE = 'table_states_lstm.json'
$m = @('EKI', 'EnRML', 'IES2', 'aREKI', 'IES', 'ESMDA', 'EnKF')
$env:CMP_PARAMS = 'direct'
& '.\.venv\Scripts\python.exe' 'scripts\study\hm_compare.py' @m *>&1 | Tee-Object -FilePath 'runs\study\rerun_states.log'
$env:CMP_PARAMS = 'vcae,direct'
& '.\.venv\Scripts\python.exe' 'scripts\study\hm_compare.py' @m *>&1 | Tee-Object -FilePath 'runs\study\rerun_states.log' -Append
