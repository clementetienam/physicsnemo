"""What the placed wells add to the whole field (user 2026-12-16).

placement_nvrs.py scores a plan by its own wells' rates. New wells also take oil from the history producers, so
that NPV is the new wells' value, not the field's gain. Two NVRS-CUDA runs of the matched model, at once on the two
GPUs: the best plan (runs/optimise/nvrs_check.json) with the history schedule kept, and the history schedule alone.
The field gain is NPV(field with the plan) - NPV(field without it), both from field rates (FOPR, FGPR, FWPR, FWIR),
same prices, costs and discounting, the plan's well and operating costs charged once; no water penalty (the
history wells alone exceed the field limits). Writes runs/optimise/increment.json.

    python runs/norne_wf/placement_increment.py        # from nvrs_cuda_resopt, Windows .venv
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
os.environ.setdefault("RESOPT_NVRS_HOME", "/root/nvrs_build")  # the build placement used (placement.ps1)
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "surrogate" / "src"))
from resopt import paths, pipeline  # noqa: E402

H = R / "runs" / "norne_wf"
OPT = paths.RUNS / "optimise"
LINE = "-" * 78


def field(out: Path):
    """Field rates of one run (UNSMRY, METRIC, sm3/day) and its report days."""
    from utils.ecl_binary import EclBinaryParser
    from utils.array_utils import find_first_numeric_row
    from resopt.optim.forward import _CWD_LOCK
    smry = next(Path(out).rglob("*.UNSMRY"))
    with _CWD_LOCK:  # chdir is process-wide (both runs are read from threads)
        here = os.getcwd()
        os.chdir(smry.parent)
        try:
            vec = EclBinaryParser(smry.stem).read_vectors()
        finally:
            os.chdir(here)

    def get(k):
        v = vec[k]
        return v.iloc[find_first_numeric_row(v):].to_numpy(float)[:, 0]
    return get("TIME"), {k: get(k) for k in ("FOPR", "FGPR", "FWPR", "FWIR")}


def main():
    from resopt.optim.forward import NVRSForward
    from resopt.optim.npv import Economics, Profile, npv
    from resopt.optim.wells import Plan, Well

    pipeline.CONFIG[0] = H / "placement.yaml"
    c = pipeline.cfg()["optimisation"]
    econ = Economics(oil_price=c["oil_price"], gas_price=c["gas_price"], water_prod_cost=c["water_prod_cost"],
                     water_inj_cost=c["water_inj_cost"], discount_rate=c["discount_rate"],
                     water_treatment_capacity=1e30, injection_capacity=1e30,  # no penalty at field level
                     capex_producer=c["capex_producer"], capex_injector=c["capex_injector"],
                     penalty_water=0.0, penalty_inj=0.0)
    ch = json.loads((paths.NORNE / "MODELS" / "PERWELL" / "perwell_choice.json").read_text())
    ctrl = np.asarray(ch["new_well_ctrl"], float)
    orat0 = float(ctrl[ctrl[:, 0] > 0, 0].mean()) if (ctrl[:, 0] > 0).any() else 1650.0
    t_end = float(np.asarray(ch["t_days"], float)[-1])
    chk = json.loads((OPT / "nvrs_check.json").read_text())
    plan = Plan([Well(**{k: w[k] for k in ("name", "kind", "i", "j", "k1", "k2", "rate")}) for w in chk["wells"]])
    empty = Plan([])
    empty.schedule = lambda *a, **k: ""  # the history schedule alone (nothing added before it)
    wroot = Path(os.environ.get("TEMP", "/tmp")) / "placement_increment"
    mk = lambda g, name: NVRSForward(Path(c["base_deck"]), nvrs_bin=f"{paths.NVRS_BUILD_CUDA}/nvrs_cuda",  # noqa: E731
                                     t_end=t_end, gpus=[g], keep_history=True, prod_orat=orat0,
                                     workdir=wroot / name)
    runs = {"plan": (mk(0, "plan"), plan), "base": (mk(1, "base"), empty)}
    res, t0 = {}, time.time()

    def go(name):
        fwd, p = runs[name]
        s = time.time()
        try:
            res[name + "_wells"] = fwd(p)  # the plan's own wells (fails for the empty plan: no wells to read)
        except Exception as e:  # noqa: BLE001
            res[name + "_err"] = str(e)
        d = max((x for x in fwd.workdir.iterdir() if x.is_dir()), key=os.path.getmtime)
        res[name] = field(d / f"{d.name}_out")
        res[name + "_s"] = time.time() - s
    th = [threading.Thread(target=go, args=(n,)) for n in runs]
    [x.start() for x in th]
    [x.join() for x in th]

    tp, fp = res["plan"]
    tb, fb = res["base"]
    fb = {k: np.interp(tp, tb, v) for k, v in fb.items()}  # same report days expected; interpolated if not
    with_plan = npv(Profile(tp, fp["FOPR"], fp["FGPR"], fp["FWPR"], fp["FWIR"], plan.n_prod, plan.n_inj), econ)
    without = npv(Profile(tp, fb["FOPR"], fb["FGPR"], fb["FWPR"], fb["FWIR"], 0, 0), econ)
    own = res.get("plan_wells")
    own_npv = npv(own, econ)[0] if own is not None else None
    dt = np.diff(np.concatenate([[0.0], tp]))
    cum = lambda q: float(np.sum(q * dt))  # noqa: E731
    out = {
        "field_npv_with_plan": with_plan[0], "field_npv_without": without[0],
        "field_gain": with_plan[0] - without[0], "new_wells_npv_no_penalty": own_npv,
        "placement_npv": chk.get("nvrs_npv"),
        "cum_oil_with": cum(fp["FOPR"]), "cum_oil_without": cum(fb["FOPR"]),
        "cum_oil_new_wells": cum(own.qo) if own is not None else None,
        "cum_water_with": cum(fp["FWPR"]), "cum_water_without": cum(fb["FWPR"]),
        "run_s": {k: res[k + "_s"] for k in runs}, "days": float(tp[-1]), "steps": int(len(tp)),
        "same_days": bool(len(tp) == len(tb) and np.allclose(tp, tb)),
    }
    (OPT / "increment.json").write_text(json.dumps(out, indent=1))
    print(LINE + "\n  What the placed wells add to the field (NVRS-CUDA, matched model)\n" + LINE)
    rows = [("field NPV with the plan", f"{out['field_npv_with_plan'] / 1e6:,.1f} M$"),
            ("field NPV, history wells alone", f"{out['field_npv_without'] / 1e6:,.1f} M$"),
            ("field gain from the plan", f"{out['field_gain'] / 1e6:,.1f} M$"),
            ("new wells' own NPV (placement)", f"{(chk.get('nvrs_npv') or 0) / 1e6:,.1f} M$"),
            ("cumulative oil with / without", f"{out['cum_oil_with'] / 1e6:,.2f} / {out['cum_oil_without'] / 1e6:,.2f} 10^6 sm3"),
            ("of which new wells", f"{(out['cum_oil_new_wells'] or 0) / 1e6:,.2f} 10^6 sm3"),
            ("cumulative water with / without", f"{out['cum_water_with'] / 1e6:,.2f} / {out['cum_water_without'] / 1e6:,.2f} 10^6 sm3"),
            ("runs (plan / base)", f"{out['run_s']['plan']:.0f} / {out['run_s']['base']:.0f} s, same days: {out['same_days']}")]
    for a, b in rows:
        print(f"  {a:<35}{b}")
    print(LINE + f"\n  {time.time() - t0:.0f} s, {OPT / 'increment.json'}")


if __name__ == "__main__":
    main()
