#!/bin/bash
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

#############################################################
# Author: Clement Etienam (cetienam@nvidia.com)
#############################################################

srun \
    -p 36x2-a01r \
    -N 1 \
    -A coreai_devtech_all \
    -J coreai_devtech_all-pangea-geos-rfp-2024:dev \
    --ntasks-per-node=4 \
    --comment="Interactive GEOSX container run" \
    -t 05:00:00 \
    --mpi=pmix \
    --container-image="gitlab-master.nvidia.com/globalenergyteam/customers/total/total_rfp_reservoir:athena_armm" \
    --container-mounts=/lustre/fsw/coreai_devtech_all/cetienam/physicsnemo_publish:/workspace/project \
    --container-mount-home \
    --container-workdir=/workspace/project \
    --no-container-remap-root \
    --pty bash


