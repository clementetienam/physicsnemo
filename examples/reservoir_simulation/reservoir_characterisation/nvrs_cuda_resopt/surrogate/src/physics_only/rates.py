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
"""Rates by well name from the rows of a forecast."""
import numpy as np


def well_rates(folder, data, m):
    """rates per well name of rock m: (oil, water, gas) x report step x well"""
    wells = open(folder + "/r_wells.txt").read().split("DAYS")[0].split()
    g = np.zeros((3, len(data["days"]), len(wells)))
    for row in data["rows"]:
        if row is None:
            continue
        n, rock, injector, oil, water, gas, _, well = row
        mine = (rock == m) & (injector <= 0)
        for p, q in enumerate((oil, water, gas)):
            g[p, n, well[mine].astype(int)] = q[mine]
    return wells, g
