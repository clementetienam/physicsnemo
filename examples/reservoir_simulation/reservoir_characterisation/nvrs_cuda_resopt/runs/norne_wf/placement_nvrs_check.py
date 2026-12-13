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
"""The one NVRS-CUDA run after well placement.

Placement (placement.yaml) searches on the proxy only; NVRS-CUDA is never inside that loop.  This
runs the converged best plan (runs/optimise/result.json) once with NVRS-CUDA on the matched
(champion) deck, and writes the NPV of that run next to the proxy's in runs/optimise/nvrs_check.json.

    python runs/norne_wf/placement_nvrs_check.py            # from nvrs_cuda_resopt, Windows .venv
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from resopt import paths, pipeline  # noqa: E402

pipeline.CONFIG[0] = R / "runs" / "norne_wf" / "placement.yaml"


def main():
    from resopt.optim.forward import CRMProxy, NVRSForward
    from resopt.optim.npv import Economics, npv
    from resopt.optim.wells import Plan, Well
    c = pipeline.cfg()["optimisation"]
    res = json.loads((paths.RUNS / "optimise" / "result.json").read_text())
    plan = Plan([Well(**w) for w in res["wells"]])
    econ = Economics(oil_price=c["oil_price"], gas_price=c["gas_price"], water_prod_cost=c["water_prod_cost"],
                     water_inj_cost=c["water_inj_cost"], discount_rate=c["discount_rate"],
                     water_treatment_capacity=c["water_treatment_capacity"],
                     injection_capacity=c["injection_capacity"], capex_producer=c["capex_producer"],
                     capex_injector=c["capex_injector"], penalty_water=c.get("penalty", 1300.0),
                     penalty_inj=c.get("penalty", 1300.0))
    base = Path(c["base_deck"])
    t0 = time.time()
    fwd = NVRSForward(base, nvrs_bin=f"{paths.NVRS_BUILD_CUDA}/nvrs_cuda", t_end=c["horizon_days"],
                      gpus=pipeline.cfg()["workflow"]["gpus"])
    J_nvrs, info = npv(fwd(plan), econ)
    s = time.time() - t0
    out = {"nvrs_runs": 1, "nvrs_npv": J_nvrs, "nvrs_seconds": round(s, 1), "nvrs_info": info,
           "optimiser": res.get("optimiser"), "optimiser_npv": res.get("npv"), "wells": res["wells"]}
    pf = base.parent / "matched_perm.npy"
    if pf.exists():
        nx, ny, nz = 46, 112, 22
        act = pipeline._norne_array("ACTNUM_0704.prop", nx * ny * nz).reshape(nz, ny, nx).transpose(2, 1, 0).astype(bool)
        prox = CRMProxy(np.load(pf), act, t_end=c["horizon_days"], primary_rate=c.get("proxy_primary_rate", 1650.0))
        out["proxy_npv"] = npv(prox(plan), econ)[0]
    (paths.RUNS / "optimise" / "nvrs_check.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"  best plan, one NVRS-CUDA run: NPV {J_nvrs / 1e6:.1f} M$ ({s:.0f} s); "
          f"proxy {out.get('proxy_npv', float('nan')) / 1e6:.1f} M$, optimiser {float(res.get('npv') or np.nan) / 1e6:.1f} M$")


if __name__ == "__main__":
    main()
