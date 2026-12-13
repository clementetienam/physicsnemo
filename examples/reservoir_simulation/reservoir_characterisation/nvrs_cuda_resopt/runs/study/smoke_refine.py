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
# Smoke test of the tuned ELS / DCT paths, the refinement stage and TORCH on the surrogate (tiny budgets)
import sys, time, traceback
from resopt.study import Study, load_cfg
c = load_cfg("config/small3p_mps.yaml")
h = c["history_matching"]
h["verify_with_nvrs"] = False
h["tune"] = dict(h["tune"], enabled="Yes", loc_lengths=[10], kappas=[2], rtps=[0.0, 0.6])
h["refine"] = dict(h["refine"], enabled="Yes", k=4, lbfgs_iters=2, pop=6, gens=2, rml_samples=2, rml_iters=2,
                   pcn_chains=3, pcn_steps=2, smc_particles=8, score_sample=5)
h["torch"] = dict(h["torch"], surrogate_iters=6)
st = Study(c)
which = sys.argv[1:] or ["els", "dct", "torch"]
for w in which:
    t0 = time.time()
    try:
        if w == "els":
            st.stage_hm(method="ELS-ESMDA", forward="surrogate", param="level_set", tag="smoke_ELS-ESMDA")
        elif w == "dct":
            st.stage_hm(method="EnKF", forward="surrogate", param="dct", tag="smoke_EnKF_dct")
        elif w == "torch":
            st.stage_hm(method="TORCH", forward="surrogate", param="none", tag="smoke_TORCH")
        print(f"SMOKE {w} ok in {time.time() - t0:.0f}s", flush=True)
    except Exception:
        traceback.print_exc()
        print(f"SMOKE {w} FAILED", flush=True)
