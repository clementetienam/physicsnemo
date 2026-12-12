# SPDX-License-Identifier: Apache-2.0
# Author: Clement Etienam
import sys, time, traceback
from resopt.study import Study, load_cfg
c = load_cfg("config/small3p_mps.yaml")
h = c["history_matching"]
h["verify_with_nvrs"] = False
h["clean"] = "facies"
h["tune"] = dict(h["tune"], enabled="Yes", loc_lengths=[10], bands=[1.0], frac_scales=[0.85, 1.0], kappas=[2], rtps=[0.0])
h["refine"] = dict(h["refine"], enabled="Yes", k=4, lbfgs_iters=2, pop=6, gens=2, rml_samples=2, rml_iters=2,
                   pcn_chains=3, pcn_steps=2, smc_particles=8, score_sample=5)
st = Study(c)
for w in sys.argv[1:]:
    t0 = time.time()
    try:
        if w == "none":
            st.stage_hm(method="ESMDA", forward="surrogate", param="none", tag="smoke_ESMDA_none")
        elif w == "els":
            st.stage_hm(method="ELS-EnKF", forward="surrogate", param="level_set", tag="smoke_ELS-EnKF")
        elif w == "vcae":
            st.stage_hm(method="EnKF", forward="surrogate", param="vcae", tag="smoke_EnKF_vcae")
        print(f"SMOKE {w} ok in {time.time() - t0:.0f}s", flush=True)
    except Exception:
        traceback.print_exc()
        print(f"SMOKE {w} FAILED", flush=True)
