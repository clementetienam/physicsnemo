#!/usr/bin/env python3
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

"""ML timestep + pressure prior for NVRS-CUDA, learned from the ORIGINAL Norne run.

    python3 scripts/ml_dt_prior_experiment.py [--run base,M09] [--gpu 0] [--no-run]

Training data: one NVRS run of the original Norne deck (the base case), sample by
sample, i.e. per report step / per accepted substep:

  dt     QuantileGBM (tau) on schedule features -> log of the largest substep that
         converged in each report step, capped just below any length that failed.
         Written as a DTSEQFILE of equal substeps per report step.
  prior  The base run's pressure evolution, anchored to each case's own initial
         (equilibrated) state, which exists before the first timestep:
             p_prior(t_k) = p_base(t_k) + (p0_case - p0_base)
         It cannot drift (each step is tied to the learned trajectory, not to the
         previous prediction), which a free autoregressive rollout did: a POD-ridge
         p_{k+1} = f(p_k) rolled out over 247 reports diverged to 1783 psi RMSE.
         Written as a PRESSUREPRIOR file (psi, the simulator's internal unit).

Generalisation test: the ensemble members (runs/ensemble/M*, different PERM/PORO
multipliers) are never used for training.  For each member the script scores the
dt prediction against the substeps that member actually converged and the prior
against the member's simulated pressures, then runs the selected cases with the
adaptive controller's result taken from their existing run, with ML dt, and with
ML dt + prior.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from resopt.ml import dt_predictor as dp  # noqa: E402
from resopt.ml import pressure_prior as pp  # noqa: E402

from resopt import paths  # noqa: E402

NVRS_RUNS = f"{paths.NVRS_BUILD_BENCH}/runs/amgx_compare"


def run_stats(log: Path) -> dict:
    s = log.read_text(errors="replace") if log.exists() else ""
    g = lambda pat: (re.findall(pat, s) or [None])[-1]  # noqa: E731
    return {
        "wall_s": float(g(r"simulation finished in ([0-9.]+) s") or "nan"),
        "newton_per_sub": float(g(r"Rates *: *([0-9.]+) Newton per accepted substep") or "nan"),
        "days_per_sub": float(g(r"([0-9.]+) days per substep on average") or "nan"),
        "chops": len(re.findall(r"\[chop\]", s)),
        "dtseq": (re.findall(r"\[dtseq\] (\d+ substeps on the imposed sequence, \d+ on the adaptive "
                             r"controller after \d+ fallback\(s\))", s) or [""])[-1],
    }


def load_case(out_dir: Path):
    act = dict((k, v) for k, v in pp.read_ecl(next(out_dir.glob("*.EGRID"))) if k == "ACTNUM")["ACTNUM"]
    return np.flatnonzero(act > 0), pp.restart_series(next(out_dir.glob("*.UNRST")))


def anchored_prior(base, case):
    """p_base(t) + (p0_case - p0_base) on the shared cells; the case's own extra
    cells follow the mean shift of the shared ones."""
    gb, sb = base
    gc, sc = case
    common = np.intersect1d(gb, gc)
    ib, ic = np.searchsorted(gb, common), np.searchsorted(gc, common)
    p0 = sc["p"][0]
    prior = np.repeat(p0[None, :], len(sb["t"]), axis=0)
    drift = sb["p"][:, ib] - sb["p"][0, ib]  # learned evolution, per report
    prior[:, ic] = p0[ic] + drift
    rest = np.setdiff1d(np.arange(p0.size), ic)
    if rest.size:
        prior[:, rest] = p0[rest] + drift.mean(axis=1, keepdims=True)
    return sb["t"], prior


def mapped_state_prior(base, case_out: Path, path: Path) -> int:
    """The base run's full state (p, Sw, Sg, Rs) on another case's active cells.

    Used with PRIORMODE DELTA, so only the per-step CHANGES matter; cells the base
    run does not have are NaN, which the simulator skips.  Returns the number of
    cells covered."""
    gb, sb = base
    gc = load_case(case_out)[0]
    common = np.intersect1d(gb, gc)
    ib, ic = np.searchsorted(gb, common), np.searchsorted(gc, common)
    nt = len(sb["t"])

    def put(x):
        out = np.full((nt, gc.size), np.nan)
        out[:, ic] = x[:, ib]
        return out

    rs = sb.get("rs")
    pp.write_prior_state(path, sb["t"], put(sb["p"]), put(sb["sw"]), put(sb["sg"]),
                         put(rs) if rs is not None else None)
    return int(common.size)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-out", default=f"{NVRS_RUNS}/OUTPUT_mixed_xr")
    ap.add_argument("--base-log", default=f"{NVRS_RUNS}/NORNE_mixed_xr.log")
    ap.add_argument("--base-deck", default=f"{paths.RUN_DECKS}/NORNE.DATA")
    ap.add_argument("--ens", default=str(ROOT / "runs" / "ensemble"))
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--blend", type=float, default=1.0)
    ap.add_argument("--maxdp", type=float, default=300.0, help="psi")
    ap.add_argument("--run", default="base", help="cases to simulate: base and/or member names")
    ap.add_argument("--fallback", type=int, default=4,
                    help="accepted substeps on the adaptive controller after an ML substep fails")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--extra", default="", help="deck lines added to every arm, e.g. 'LINFORCINGMAX 1e-2'; "
                    "when set, the adaptive arm is re-run with them too")
    ap.add_argument("--tag", default="", help="suffix for the run folders")
    ap.add_argument("--no-run", action="store_true")
    a = ap.parse_args()

    out = ROOT / "runs" / "ml_dt_prior"
    out.mkdir(parents=True, exist_ok=True)
    base_out = Path(a.base_out)
    ens = Path(a.ens)
    members = sorted(d for d in ens.glob("M*") if (d / "OUTPUT" / "dt_sequence.txt").exists())

    # ---------------------------------------------------- timestep, from the base run
    fd = re.search(r"^FIELDDECK\s+(\S+)", Path(a.base_deck).read_text(errors="replace"), re.M).group(1)
    field = Path(fd) if Path(fd).is_absolute() else Path(a.base_deck).parent.parent / fd
    steps = dp.schedule_steps(field)
    X = dp.feature_matrix(steps)
    y, f = dp.labels_from_run(steps, base_out / "dt_sequence.txt", Path(a.base_log))
    model = dp.QuantileGBM(tau=a.tau).fit(X, y, f)
    yhat = model.predict(X)
    info = dp.write_dtseq(steps, yhat, out / "dt_predicted.txt")
    n_base = len(np.loadtxt(base_out / "dt_sequence.txt", ndmin=2))
    print(f"dt model (trained on the base Norne run, {np.isfinite(y).sum()} report steps, "
          f"{n_base} accepted substeps, {int(np.isfinite(f).sum())} steps with a failed length): "
          f"predicts {info['substeps']} substeps")

    # generalisation: how often the predicted dt exceeds what a member could converge
    print("\ngeneralisation to the ensemble (never trained on):")
    print(f"  {'member':<7}{'dt above member max-converged':>32}{'prior gain (median)':>22}{'prior RMSE psi':>16}")
    base = load_case(base_out)
    gen = {}
    for d in members:
        ym, _ = dp.labels_from_run(steps, d / "OUTPUT" / "dt_sequence.txt", d / "nvrs.log")
        ok = np.isfinite(ym)
        over = float(np.mean(yhat[ok] > ym[ok] + 1e-9))
        case = load_case(d / "OUTPUT")
        t, prior = anchored_prior(base, case)
        truth = case[1]["p"]
        n = min(len(truth), len(prior))
        gains = [pp.prior_quality(prior[k + 1], truth[k + 1], truth[k])["gain"] for k in range(n - 1)]
        rmse = float(np.sqrt(np.mean((prior[1:n] - truth[1:n]) ** 2)))
        gen[d.name] = {"dt_over_frac": over, "prior_gain_median": float(np.median(gains)), "prior_rmse_psi": rmse}
        print(f"  {d.name:<7}{100 * over:>31.0f}%{np.median(gains):>22.3f}{rmse:>16.1f}")
        pp.write_prior(out / f"pressure_prior_{d.name}.bin", t[:n], prior[:n])
    # the base case itself (in-sample: the prior is its own trajectory)
    tb, pb = anchored_prior(base, base)
    pp.write_prior(out / "pressure_prior_base.bin", tb, pb)
    # Full state for the base case: p, Sw, Sg and Rs (where Rs is the primary), so
    # the Newton start moves consistently in every unknown, not in pressure alone.
    sb = base[1]
    pp.write_prior_state(out / "state_prior_base.bin", sb["t"], sb["p"], sb["sw"], sb["sg"], sb.get("rs"))
    print(f"\nfull-state prior for the base case: p, Sw, Sg{', Rs' if 'rs' in sb else ' (no Rs in the restart)'}; "
          f"Rs-primary cells at the last report: "
          f"{int(np.isfinite(sb['rs'][-1]).sum()) if 'rs' in sb else 0}")

    summary = {"dt": info, "generalisation": gen}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    if a.no_run:
        return 0

    # ------------------------------------------------------------------ runs
    cuda = Path(subprocess.check_output(["bash", "-c", f"source {HERE}/nvrs_env.sh && echo $NVRS_CUDA_DIR"],
                                        text=True).strip())
    rows = {}
    for case_name in [c.strip() for c in a.run.split(",") if c.strip()]:
        if case_name == "base":
            deck = Path(a.base_deck).read_text(errors="replace")
            adaptive = run_stats(Path(a.base_log))
        else:
            deck = (ens / case_name / "CASE.DATA").read_text(errors="replace")
            adaptive = run_stats(ens / case_name / "nvrs.log")
        extra_all = a.extra.replace("\\n", "\n") + "\n" if a.extra else ""
        if not extra_all:
            rows[(case_name, "adaptive (existing run)")] = adaptive
        if case_name == "base":
            prior_file = out / "state_prior_base.bin"
        else:  # held-out case: the base run's full-state changes on its cells
            prior_file = out / f"state_prior_{case_name}.bin"
            nc = mapped_state_prior(base, ens / case_name / "OUTPUT", prior_file)
            print(f"  {case_name}: full-state prior from the base Norne run on {nc} shared cells")
        # ML dt with the adaptive controller as fallback: a failed ML substep hands
        # the next --fallback accepted substeps to the controller, then ML resumes.
        ml_dt = f"DTSEQFILE {out / 'dt_predicted.txt'}\nDTSEQFALLBACK {a.fallback}\n"
        # Incremental prior: the Newton start moves by the learned pressure change
        # over the substep (it transfers; an absolute trajectory does not).
        prior = (f"PRESSUREPRIOR {prior_file}\nPRIORMODE DELTA\n"
                 f"PRIORBLEND {a.blend}\nPRIORMAXDP {a.maxdp}\n")
        arms = {"ml_dt": ml_dt, "adaptive_prior": prior, "ml_dt_prior": ml_dt + prior}
        if extra_all:
            arms = {"adaptive": "", **arms}
            arms = {k: v + extra_all for k, v in arms.items()}
        for arm, extra in arms.items():
            d = out / case_name / (arm + a.tag)
            d.mkdir(parents=True, exist_ok=True)
            scratch = Path.home() / "resopt_ml_check" / case_name / (arm + a.tag)  # Linux filesystem: /mnt/* is slow
            scratch.mkdir(parents=True, exist_ok=True)
            txt = re.sub(r"^OUTDIR\s+\S+", f"OUTDIR   {scratch}/OUTPUT", deck, flags=re.M)
            if case_name == "base":  # relative paths in the shipped deck resolve from the cuda dir
                txt = re.sub(r"^FIELDDECK\s+\S+", f"FIELDDECK  {field}", txt, flags=re.M)
            (d / "CASE.DATA").write_text(txt + "\n" + extra)
            log = d / "nvrs.log"
            cmd = (f"cd {cuda} && NVRS_AUTOPLOT=0 CUDA_VISIBLE_DEVICES={a.gpu} "
                   f"mpirun -n 1 ./nvrs_cuda {d / 'CASE.DATA'} > {log} 2>&1")
            subprocess.run(["bash", "-c", f"source {HERE}/nvrs_env.sh && {cmd}"], check=False)
            rows[(case_name, arm)] = run_stats(log)
            print(f"  {case_name:<6}{arm:<26}{rows[(case_name, arm)]}", flush=True)
    summary["runs"] = {f"{c}/{r}": v for (c, r), v in rows.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\n{'case':<7}{'arm':<26}{'wall s':>9}{'Newton/sub':>12}{'days/sub':>10}{'chops':>7}")
    for (c, r), v in rows.items():
        print(f"{c:<7}{r:<26}{v['wall_s']:>9.2f}{v['newton_per_sub']:>12.3f}{v['days_per_sub']:>10.2f}{v['chops']:>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
