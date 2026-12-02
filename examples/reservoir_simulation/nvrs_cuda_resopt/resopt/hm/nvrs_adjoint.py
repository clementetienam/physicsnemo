"""History matching with gradients from NVRS-CUDA itself (adjoint or tangent linear).

The simulator records its trajectory (deck keyword ``ADJOINT 1``) and, after the
forward run, returns dF/dlog(m) for log multipliers of in-layer transmissibility
and pore volume per layer:

* adjoint (default):      all 2 x n_layers parameters for one backward pass;
* tangent linear:         ``NVRS_ADJ_TL="T:3,PV:3"``, forward solves only, cost per
                          parameter; used to check the adjoint.

F is the data misfit 1/2 sum ((p - d)/sigma)^2 over an observation file
(``NVRS_ADJ_OBS``), and the parameter vector reaches the simulator through
``NVRS_ADJ_MULT`` (lines "T|PV layer multiplier").  This module builds those
files, runs NVRS, reads the gradient back and minimises the regularised misfit
(randomised-maximum-likelihood style) with L-BFGS-B:

    J(x) = F(m = exp(x)) + 1/2 ||(x - x_prior) / s_prior||^2

Twin experiment (run on the Linux/cluster side where NVRS is built):

    python -m resopt.hm.nvrs_adjoint twin --deck decks/NORNE.DATA --nvrs-dir <cuda dir> \\
        --dtseq dt_sequence.txt --layers 22 --sigma 5 --iters 15 --out runs/nvrs_hm
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------- simulator I/O
@dataclass
class NvrsCase:
    deck: Path                 # NVRS run deck (e.g. decks/NORNE.DATA)
    nvrs_dir: Path             # directory holding the nvrs_cuda binary
    work: Path                 # scratch directory for decks and outputs
    dtseq: Path | None = None  # imposed substeps: identical paths across runs
    gpu: str = "0"
    extra: str = "ONLINEPRIOR 0\nNEWTONTOL 1e-6\n"
    env: dict = field(default_factory=dict)

    def run(self, tag: str, mult: dict | None = None, obs: Path | None = None,
            adjoint: bool = True, tl: str = "", steps_only_objective: bool = False) -> Path:
        """Run NVRS once; return its output directory."""
        self.work.mkdir(parents=True, exist_ok=True)
        out = self.work / f"OUT_{tag}"
        deck = self.work / f"{tag}.DATA"
        txt = Path(self.deck).read_text(errors="replace")
        txt = re.sub(r"^OUTDIR\s+\S+", "", txt, flags=re.M)
        txt += f"\nOUTDIR {out}\n" + self.extra + ("ADJOINT 1\n" if adjoint else "")
        if self.dtseq:
            txt += f"DTSEQFILE {self.dtseq}\n"
        deck.write_text(txt)
        env = dict(os.environ, NVRS_AUTOPLOT="0", CUDA_VISIBLE_DEVICES=self.gpu, **self.env)
        if mult:
            mf = self.work / f"{tag}.mult"
            mf.write_text("".join(f"{k} {l} {v:.12g}\n" for (k, l), v in mult.items()))
            env["NVRS_ADJ_MULT"] = str(mf)
        if obs:
            env["NVRS_ADJ_OBS"] = str(obs)
        if tl:
            env["NVRS_ADJ_TL"] = tl
            env["NVRS_ADJ_SKIPBACK"] = "1"
        if steps_only_objective:
            env["NVRS_ADJ_STEPS"] = "0"
        log = self.work / f"{tag}.log"
        with open(log, "w") as f:
            subprocess.run(["mpirun", "-n", "1", "./nvrs_cuda", str(deck)], cwd=self.nvrs_dir,
                           env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
        return out


def read_gradient(out: Path, which: str = "adjoint") -> tuple[float, dict]:
    path = out / ("adjoint_gradient.txt" if which == "adjoint" else "tangent_gradient.txt")
    obj, grad = float("nan"), {}
    for line in path.read_text().splitlines():
        t = line.split()
        if not t or t[0].startswith("#"):
            continue
        if t[0] == "objective":
            obj = float(t[1])
        elif t[0] in ("T", "PV") and len(t) == 3:
            grad[(t[0], int(t[1]))] = float(t[2])
    return obj, grad


# ----------------------------------------------------------------- observations
def active_index(egrid: Path):
    from resopt.ml.pressure_prior import read_ecl
    rec = dict((k, a) for k, a in read_ecl(egrid) if k in ("GRIDHEAD", "ACTNUM"))
    nx, ny, nz = (int(v) for v in rec["GRIDHEAD"][1:4])
    act = np.asarray(rec["ACTNUM"]) > 0
    idx = np.full(act.size, -1)
    idx[act] = np.arange(int(act.sum()))
    return idx, (nx, ny, nz)


def well_block_cells(field_deck: Path, egrid: Path) -> list[int]:
    """Local (active) indices of every completed cell named by COMPDAT."""
    from resopt.generic_ar.eclio import read_compdat
    idx, (nx, ny, _) = active_index(egrid)
    cells = set()
    for c in read_compdat(Path(field_deck)):
        for k in range(c.k1, c.k2 + 1):
            g = (c.i - 1) + nx * (c.j - 1) + nx * ny * (k - 1)
            if 0 <= g < idx.size and idx[g] >= 0:
                cells.add(int(idx[g]))
    return sorted(cells)


def write_observations(truth_out: Path, cells: list[int], path: Path, sigma: float,
                       every: int = 1, seed: int = 0) -> int:
    """Well-block pressure of a reference run at its report times, with noise."""
    from resopt.ml.pressure_prior import restart_series
    s = restart_series(next(Path(truth_out).glob("*.UNRST")))
    rng = np.random.default_rng(seed)
    lines = ["# t_days cell value sigma (NVRS_ADJ_OBS)"]
    n = 0
    for k in range(1, len(s["t"]), every):
        for c in cells:
            v = float(s["p"][k][c]) + sigma * rng.standard_normal()
            lines.append(f"{s['t'][k]:.10g} {c} {v:.10g} {sigma:.6g}")
            n += 1
    Path(path).write_text("\n".join(lines) + "\n")
    return n


# ----------------------------------------------------------------- inversion
def history_match(case: NvrsCase, obs: Path, nlayers: int, x_prior=None, s_prior: float = 1.0,
                  iters: int = 15, log=print) -> dict:
    """L-BFGS-B on the regularised misfit, gradient from the NVRS adjoint."""
    from scipy.optimize import minimize

    keys = [("T", l) for l in range(nlayers)] + [("PV", l) for l in range(nlayers)]
    x0 = np.zeros(len(keys)) if x_prior is None else np.asarray(x_prior, float)
    xp = x0.copy()
    hist = []

    def fg(x):
        mult = {k: float(np.exp(v)) for k, v in zip(keys, x)}
        out = case.run(f"hm{len(hist):03d}", mult=mult, obs=obs, adjoint=True)
        F, g = read_gradient(out)
        gx = np.array([g.get(k, 0.0) for k in keys])  # dF/dlog m
        reg = 0.5 * np.sum(((x - xp) / s_prior) ** 2)
        J = F + reg
        gJ = gx + (x - xp) / s_prior ** 2
        hist.append({"J": J, "F": F, "reg": reg, "x": x.tolist()})
        log(f"  [nvrs-hm] eval {len(hist):3d}: misfit {F:.6g}  regularised {J:.6g}  |grad| {np.linalg.norm(gJ):.3g}")
        return J, gJ

    res = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=[(-2.3, 2.3)] * len(keys),
                   options={"maxiter": iters})
    return {"x": res.x.tolist(), "keys": [f"{k}{l}" for k, l in keys], "J": float(res.fun),
            "history": hist, "message": str(res.message)}


def check_gradient(case: NvrsCase, obs: Path, params: list[tuple[str, int]], eps: float = 0.01,
                   log=print) -> list[dict]:
    """Adjoint vs tangent linear vs central finite differences of full runs."""
    out = case.run("chk_base", obs=obs, adjoint=True,
                   tl=",".join(f"{k}:{l}" for k, l in params))
    _, g_tl = read_gradient(out, "tangent")
    out_a = case.run("chk_adj", obs=obs, adjoint=True)
    _, g_ad = read_gradient(out_a, "adjoint")
    rows = []
    for k, l in params:
        Fp, _ = read_gradient(case.run(f"chk_{k}{l}_p", mult={(k, l): 1 + eps}, obs=obs,
                                       steps_only_objective=True))
        Fm, _ = read_gradient(case.run(f"chk_{k}{l}_m", mult={(k, l): 1 - eps}, obs=obs,
                                       steps_only_objective=True))
        fd = (Fp - Fm) / (np.log(1 + eps) - np.log(1 - eps))
        rows.append({"param": f"{k}{l}", "fd": fd, "tangent": g_tl.get((k, l)),
                     "adjoint": g_ad.get((k, l))})
        log(f"  [check] {k}{l}: FD {fd:.6g}  tangent {g_tl.get((k, l))}  adjoint {g_ad.get((k, l))}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["twin", "check"])
    ap.add_argument("--deck", required=True)
    ap.add_argument("--nvrs-dir", required=True)
    ap.add_argument("--field-deck", default="", help="corner-point deck with COMPDAT (default: FIELDDECK of --deck)")
    ap.add_argument("--dtseq", default="")
    ap.add_argument("--layers", type=int, default=22)
    ap.add_argument("--sigma", type=float, default=5.0, help="observation noise [psi]")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--truth-sd", type=float, default=0.3, help="sd of the true log multipliers")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default="runs/nvrs_hm")
    a = ap.parse_args(argv)

    work = Path(a.out).resolve()
    case = NvrsCase(Path(a.deck).resolve(), Path(a.nvrs_dir).resolve(), work,
                    Path(a.dtseq).resolve() if a.dtseq else None, a.gpu)
    keys = [("T", l) for l in range(a.layers)] + [("PV", l) for l in range(a.layers)]
    rng = np.random.default_rng(7)
    x_true = rng.normal(0, a.truth_sd, len(keys))
    truth = case.run("truth", mult={k: float(np.exp(v)) for k, v in zip(keys, x_true)}, adjoint=False)
    fd = a.field_deck
    if not fd:
        m = re.search(r"^FIELDDECK\s+(\S+)", Path(a.deck).read_text(errors="replace"), re.M)
        fd = str((Path(a.nvrs_dir) / m.group(1)).resolve()) if m else a.deck
    cells = well_block_cells(Path(fd), next(Path(truth).glob("*.EGRID")))
    obs = work / "observations.txt"
    nobs = write_observations(truth, cells, obs, a.sigma)
    print(f"  {len(cells)} well-block cells, {nobs} observations, sigma {a.sigma} psi")
    if a.mode == "check":
        rows = check_gradient(case, obs, [("T", 14), ("PV", 14), ("T", 6)])
        (work / "gradient_check.json").write_text(json.dumps(rows, indent=1))
        return 0
    res = history_match(case, obs, a.layers, s_prior=max(a.truth_sd, 1e-3), iters=a.iters)
    res["x_true"] = x_true.tolist()
    err0 = float(np.sqrt(np.mean(x_true ** 2)))
    err1 = float(np.sqrt(np.mean((np.asarray(res["x"]) - x_true) ** 2)))
    res["rmse_log_mult_prior"], res["rmse_log_mult_posterior"] = err0, err1
    (work / "nvrs_hm.json").write_text(json.dumps(res, indent=1))
    print(f"  log-multiplier RMSE: prior {err0:.3f} -> matched {err1:.3f}; {res['message']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
