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
"""Well placement as a quick exploratory search, two forward models in competition, NVRS-CUDA as judge.

1. The same search (placement.yaml: GA places the wells, EnOpt tunes the rates; small and fast) is run
   on the matched model with each forward: "perwell" (the per-well hybrid well model on the best-R2
   history-matched model, any number of wells), "proxy" (the CRM proxy) and "analytic" (NVRS-CUDA's
   producer equations, method A).
   Results: runs/optimise_perwell and runs/optimise_crm.
2. Each winning plan is run ONCE with NVRS-CUDA on the matched deck (one NVRS run per entrant).
3. The plan with the higher NVRS NPV is the answer: copied to runs/optimise (result.json, the GUI and
   reports read it); the comparison is in runs/optimise/placement_competition.json and nvrs_check.json.

    python runs/norne_wf/placement_competition.py        # from nvrs_cuda_resopt, Windows .venv
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from resopt import paths, pipeline  # noqa: E402
from resopt.optim import log  # noqa: E402

H = R / "runs" / "norne_wf"
YAML = H / "placement.yaml"
ENTRANTS = {"perwell": "per-well hybrid (PW-HYBRID)", "proxy": "CRM proxy"}
OUTDIR = {"perwell": "optimise_perwell", "proxy": "optimise_crm", "analytic": "optimise_analytic"}


def analytic_is_good():
    """The analytical well model (NVRS-CUDA's producer equations, method A) is always the third entrant beside
    the per-well hybrid and CRM (user 2026-12-13); NORNE_PLACE_ANALYTIC=0 leaves it out."""
    # ch = H / "well_models_110" / "well_model_choice.json"   (it used to join only when it won a quantity)
    # return any("Analytic" in m for m in json.loads(ch.read_text()).get("per_quantity", {}).values())
    return os.environ.get("NORNE_PLACE_ANALYTIC", "1").strip() != "0"


if analytic_is_good():
    ENTRANTS["analytic"] = "analytical well model (A)"

# training_mode physics (TRAIN_MODE, set by nvrs_wf.sh place from DECK_CONFIG.yaml): the label-free forecast, with the
# new wells inside the equations, takes the place of the per-well hybrid, which needs simulator runs to train
if os.environ.get("TRAIN_MODE") == "physics":
    ENTRANTS = {"label_free": "label-free forecast", **{k: v for k, v in ENTRANTS.items() if k != "perwell"}}
    OUTDIR["label_free"] = "optimise_label_free"


def search(kind):
    """One placement search with forward `kind`; its runs/optimise moved to runs/<OUTDIR[kind]>.
    PLACE_CHECK=1: no search, the plan saved by the last one (the NVRS-CUDA check alone)."""
    saved = paths.RUNS / OUTDIR[kind] / "result.json"
    if os.environ.get("PLACE_CHECK") == "1" and saved.exists():
        res = json.loads(saved.read_text())
        print(f"  {ENTRANTS[kind]}: the plan of the last search, {res['npv'] / 1e6:,.1f} M$ ({log.short(saved)})", flush=True)
        return res
    txt = YAML.read_text()
    lines, sec = [], ""
    for ln in txt.splitlines():  # only optimisation: forward (run: has its own "forward: No" switch)
        if ln and not ln[0].isspace() and not ln.startswith("#"):
            sec = ln.split(":")[0].strip()
        if sec == "optimisation" and ln.startswith("  forward:"):
            ln = "  forward: " + kind
        lines.append(ln)
    y = H / f"placement_{kind}.yaml"
    y.write_text("\n".join(lines) + "\n")
    opt, dst = paths.RUNS / "optimise", paths.RUNS / OUTDIR[kind]
    for d in (opt, dst):  # earlier results are moved aside, never deleted
        if d.exists():
            shutil.move(str(d), str(d.parent / f"{d.name}_before_{time.strftime('%Y%m%d_%H%M%S')}"))
    t0 = time.time()
    # print(f"== placement search, forward {ENTRANTS[kind]} ({time.strftime('%c')})", flush=True)
    log.section(f"PLACEMENT SEARCH {list(ENTRANTS).index(kind) + 1} OF {len(ENTRANTS)}: {ENTRANTS[kind].upper()}   ({time.strftime('%H:%M')})")
    rc = subprocess.call([sys.executable, "-m", "resopt.pipeline", "deck", "--config", str(y)], cwd=str(R))
    if rc != 0 or not (opt / "result.json").exists():
        print(f"   search with {kind} failed (exit {rc})", flush=True)
        return None
    shutil.move(str(opt), str(dst))
    res = json.loads((dst / "result.json").read_text())
    res["search_seconds"] = round(time.time() - t0, 1)
    (dst / "result.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    from resopt.optim.forward import AnalyticForward, CRMProxy, LabelFreeForward, NVRSForward, PerWellForward
    # PLACE_GPU (nvrs_wf.sh place): the GPU for the forward services and the NVRS-CUDA check, in place of
    # placement.yaml's perwell_gpu / workflow.gpus (GPU 1 on the workstation)
    _PLACE_GPU = os.environ.get("PLACE_GPU", "").strip()
    from resopt.optim.npv import Economics, npv
    from resopt.optim.wells import Plan, Well
    import numpy as np

    pipeline.CONFIG[0] = YAML
    c = pipeline.cfg()["optimisation"]
    econ = Economics(oil_price=c["oil_price"], gas_price=c["gas_price"], water_prod_cost=c["water_prod_cost"],
                     water_inj_cost=c["water_inj_cost"], discount_rate=c["discount_rate"],
                     water_treatment_capacity=c["water_treatment_capacity"],
                     injection_capacity=c["injection_capacity"], capex_producer=c["capex_producer"],
                     capex_injector=c["capex_injector"], penalty_water=c.get("penalty", 1300.0),
                     penalty_inj=c.get("penalty", 1300.0))
    if not paths.build_exists("nvrs_cuda"):  # the plans are checked with it at the end: say so before searching
        raise SystemExit(f"  NVRS-CUDA not found: {paths.NVRS_BUILD_CUDA}/nvrs_cuda (set RESOPT_NVRS_HOME to its tree)")
    results = {k: search(k) for k in ENTRANTS}
    base = Path(c["base_deck"])
    # nv = NVRSForward(base, nvrs_bin=f"{paths.NVRS_BUILD_CUDA}/nvrs_cuda", t_end=c["horizon_days"],
    #                  gpus=pipeline.cfg()["workflow"]["gpus"])
    # (2026-12-13) the NVRS-CUDA check runs the case the per-well forward models: the field's history
    # schedule kept with the plan's wells added (not the plan alone from day 0), the producers on the
    # forward's oil-rate target with the BHP floor, to the forward's last report day, the plan's wells read
    # from the UNSMRY in sm3/day. Replacing the schedule gave -651,259 M$ against +11,103 M$ (2026-12-13).
    nv = None
    # both forward models on both plans, to see which one predicts NVRS better
    pf = base.parent / "matched_perm.npy"
    fwds = {}
    if pf.exists():
        nx, ny, nz = 46, 112, 22
        act = pipeline._norne_array("ACTNUM_0704.prop", nx * ny * nz).reshape(nz, ny, nx).transpose(2, 1, 0).astype(bool)
        fwds["proxy"] = CRMProxy(np.load(pf), act, t_end=c["horizon_days"],
                                 primary_rate=c.get("proxy_primary_rate", 1650.0))
    if "label_free" in ENTRANTS:
        print("\n  forecasting the chosen plans once more for the comparison, about a minute ...", flush=True)
        fwds["label_free"] = LabelFreeForward(base, t_end=c["horizon_days"], gpu=_PLACE_GPU or str(c.get("perwell_gpu", 1)))
        fwds["label_free"].many([Plan([Well(**w) for w in r["wells"]]) for r in results.values() if r])   # together
    try:
        # fwds["perwell"] = PerWellForward(t_end=c["horizon_days"], gpu=str(c.get("perwell_gpu", 1)))
        if "perwell" in ENTRANTS:
            fwds["perwell"] = PerWellForward(t_end=c["horizon_days"], gpu=_PLACE_GPU or str(c.get("perwell_gpu", 1)))
    except Exception as ex:
        print(f"   per-well forward not available for the cross-check: {ex}", flush=True)
    if "analytic" in ENTRANTS:
        try:
            # fwds["analytic"] = AnalyticForward(t_end=c["horizon_days"], gpu=str(c.get("perwell_gpu", 1)))
            fwds["analytic"] = AnalyticForward(t_end=c["horizon_days"], gpu=_PLACE_GPU or str(c.get("perwell_gpu", 1)))
        except Exception as ex:
            print(f"   analytical forward not available for the cross-check: {ex}", flush=True)
    # _pw = fwds.get("perwell")
    _pw = fwds.get("perwell") or fwds.get("label_free") or fwds.get("analytic")  # both give a new producer the same oil-rate target
    nv = NVRSForward(base, nvrs_bin=f"{paths.NVRS_BUILD_CUDA}/nvrs_cuda",
                     t_end=float(_pw.t[-1]) if _pw is not None else c["horizon_days"],
                     # gpus=pipeline.cfg()["workflow"]["gpus"], keep_history=True,
                     gpus=[int(_PLACE_GPU)] if _PLACE_GPU else pipeline.cfg()["workflow"]["gpus"], keep_history=True,
                     prod_orat=getattr(_pw, "orat", None))
    nv.progress = 20
    rows, n_nvrs = {}, 0
    log.section(f"NVRS-CUDA CHECK OF THE {sum(r is not None for r in results.values())} PLANS")
    checks = []
    for k, res in results.items():
        if res is None:
            continue
        plan = Plan([Well(**w) for w in res["wells"]])
        print(f"  plan of the {ENTRANTS[k]} ...", flush=True)
        t0 = time.time()
        J, info = npv(nv(plan), econ)
        n_nvrs += 1
        rows[k] = {"forward": ENTRANTS[k], "nvrs_npv": J, "nvrs_seconds": round(time.time() - t0, 1),
                   "optimiser": res.get("optimiser"), "optimiser_npv": res.get("npv"),
                   "search_seconds": res.get("search_seconds"), "wells": res["wells"], "nvrs_info": info,
                   "predicted_npv": {f: npv(fw(plan), econ)[0] for f, fw in fwds.items()}}
        # print(f"   {ENTRANTS[k]}: optimiser NPV {float(res.get('npv') or np.nan) / 1e6:.1f} M$, "
        #       f"NVRS-CUDA NPV {J / 1e6:.1f} M$", flush=True)
        checks.append((ENTRANTS[k], log.musd(float(res.get("npv") or np.nan)), log.musd(J), (f"{rows[k]['nvrs_seconds']:.0f}",)))
    log.table(["Plan from", "Search NPV, M$", "NVRS-CUDA NPV, M$", "Time, s"], checks, "NVRS-CUDA on each plan")
    # if "perwell" in fwds:
    #     fwds["perwell"].close()
    for _k in ("perwell", "analytic", "label_free"):
        if _k in fwds:
            fwds[_k].close()
    if not rows:
        raise SystemExit("no placement search finished")
    win = max(rows, key=lambda k: rows[k]["nvrs_npv"])
    # which forward model was closer to NVRS on the plans both were asked about
    err = {f: float(np.mean([abs(r["predicted_npv"][f] - r["nvrs_npv"]) / max(abs(r["nvrs_npv"]), 1.0)
                             for r in rows.values() if f in r["predicted_npv"]])) for f in fwds}
    summary = {"winner": win, "winner_forward": ENTRANTS[win], "winner_nvrs_npv": rows[win]["nvrs_npv"],
               "nvrs_runs": n_nvrs, "entrants": rows, "forward_relative_npv_error_vs_nvrs": err}
    opt = paths.RUNS / "optimise"
    if opt.exists():
        shutil.move(str(opt), str(opt.parent / f"optimise_before_{time.strftime('%Y%m%d_%H%M%S')}"))
    shutil.copytree(paths.RUNS / OUTDIR[win], opt)
    (opt / "placement_competition.json").write_text(json.dumps(summary, indent=1, default=float))
    w = rows[win]
    (opt / "nvrs_check.json").write_text(json.dumps(
        {"nvrs_runs": n_nvrs, "nvrs_npv": w["nvrs_npv"], "nvrs_seconds": w["nvrs_seconds"], "nvrs_info": w["nvrs_info"],
         "optimiser": w["optimiser"], "optimiser_npv": w["optimiser_npv"], "wells": w["wells"],
         "prod_orat": nv.prod_orat, "forward": ENTRANTS[win], "proxy_npv": w["predicted_npv"].get("proxy"),
         "perwell_npv": w["predicted_npv"].get("perwell")}, indent=1, default=float))
    # print(f"== placement answer: the {ENTRANTS[win]} plan, NVRS-CUDA NPV {w['nvrs_npv'] / 1e6:.1f} M$ "
    #       f"({n_nvrs} NVRS runs); forward NPV error vs NVRS: "
    #       + ", ".join(f"{ENTRANTS[f]} {100 * e:.1f} %" for f, e in err.items()), flush=True)
    log.section("WELL PLACEMENT RESULT")
    log.table(["Forward model", "Search NPV, M$", "NVRS-CUDA NPV, M$", "Limit penalty, M$", "Forecast error", "Within water limits",
               "Search time", "Chosen"],
              [(r["forward"], log.musd(float(r["optimiser_npv"] or np.nan)), log.musd(r["nvrs_npv"]),
                log.musd(r["nvrs_info"]["penalty"]), (f"{100 * err[k]:.1f} %" if k in err else "-",), "yes" if r["nvrs_info"]["feasible"] else "no",
                (f"{r['search_seconds'] / 60:.1f} min" if r["search_seconds"] else "-",), "yes" if k == win else "") for k, r in rows.items()])
    print("  Forecast error: each plan forecast again by that model and compared with NVRS-CUDA, mean over the plans.\n"
          "  Within water limits: by the NVRS-CUDA run. Limit penalty: what the NPV loses for water above the limits; not a real cost.")
    if not any(r["nvrs_info"]["feasible"] for r in rows.values()):
        print("  WARNING: no plan stays within the water limits in NVRS-CUDA. The chosen plan is the least bad, not one to use:\n"
              "  search again, with other limits or fewer wells if it happens again.")
    if "perwell" in rows or "analytic" in rows:
        print("  The analytical and per-well models do not drain the oil around a new well, so they read high:\n"
              "  the choice is made on the NVRS-CUDA column.")
    log.wells([Well(**v) for v in w["wells"]], f"Chosen plan: {ENTRANTS[win]}, {w['nvrs_npv'] / 1e6:,.1f} M$ in NVRS-CUDA")


if __name__ == "__main__":
    main()
