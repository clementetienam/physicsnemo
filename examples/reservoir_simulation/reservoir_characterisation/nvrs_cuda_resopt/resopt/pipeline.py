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

"""The whole reservoir-characterisation workflow as named stages.

    python -m resopt.pipeline deck [--config my.yaml]   # every task switched on in the deck's `run:`
    python -m resopt.pipeline <stage> [options]
    python -m resopt.pipeline all            # check -> ... -> report, stopping at the first failure
    python -m resopt.pipeline list           # what each stage does and whether it can run here

One entry point for the whole sequence, each stage
idempotent (it skips work whose outputs are newer than its inputs unless --force)
and every stage callable from the app with the same arguments.

Stage         What it does                                            Needs
-----------   -----------------------------------------------------   ------------------
check         GPUs, WSL, binaries, Python packages                     -
build         ./install.sh nvrs data: NVRS-CUDA + solvers, Norne data   Linux / WSL + CUDA
regression    Norne, AmgX: mixed vs FP64 vs Tensor Core (table)        build
solvers       Norne: AmgX vs HYPRE vs Ginkgo, one GPU, no OPM          build
nvrs          one deck on one GPU with chosen backends                 build
priors        prior realisations (two-point or multiple-point)         -
forward       NVRS on every prior member, spread over the GPUs          build, priors
dataset       pack runs into training tensors (states, rates, dt)      forward
train-dt      timestep model -> DTSEQFILE                              forward
train-prior   pressure-prior model -> PRESSUREPRIOR file                forward
ml-check      run the case with/without dt + prior, compare cost        build, train-*
surrogate     Norne PINO/FNO surrogate, all six steps (well_modeling)   build
  sur-data      labelled ensemble, NVRS (or Flow) -> surrogate/data     build
  sur-train     FNO/PINO training, DDP over --ranks GPUs                sur-data
  sur-infer     CCR well model + surrogate vs simulator comparison      sur-train
  sur-hm        alpha-REKI history matching through the surrogate       sur-train
ar            autoregressive flow map on any deck's forward runs        forward
hm            history matching: aREKI | ESMDA | DDPM-DSI                forward (or surrogate)
optimise      well placement + rates: GA | PSO, NPV                     - (proxy) / build
report        collect tables and figures into runs/report.html          any
deck          the tasks switched on in config/resopt.yaml `run:`         -
"""

from __future__ import annotations

import warnings  # live-map nanmean (2026-12-15)
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from resopt import paths

STAGES = ["check", "build", "regression", "solvers", "nvrs", "priors", "forward", "dataset",
          "train-dt", "train-prior", "ml-check", "surrogate", "sur-data", "sur-train", "sur-infer",
          "sur-hm", "ar", "hm", "nvrs-hm", "optimise", "report", "deck"]
ALL_ORDER = ["check", "build", "regression", "solvers", "priors", "forward", "dataset", "train-dt",
             "train-prior", "ml-check", "hm", "optimise", "report"]


def banner(s):
    print(f"\n\033[1;32m=== {s} ===\033[0m", flush=True)


CONFIG = [paths.RESOPT_CONFIG]  # --config replaces it


def cfg() -> dict:
    text = Path(CONFIG[0]).read_text(encoding="utf-8")
    try:
        from ruamel.yaml import YAML
    except ImportError:  # the training environment has PyYAML only
        return _load_yaml(text)
    return YAML(typ="safe").load(text)


def _load_yaml(text: str) -> dict:
    """The deck read with PyYAML as ruamel reads it: Yes, No, on and off stay words, 1e5 is a number."""
    import re

    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.yaml_implicit_resolvers = {k: [(t, r) for t, r in v if t not in ("tag:yaml.org,2002:bool", "tag:yaml.org,2002:float")]
                                      for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
    Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))
    Loader.add_implicit_resolver("tag:yaml.org,2002:float", re.compile(
        r"^[-+]?(?:[0-9][0-9_]*\.[0-9_]*(?:[eE][-+]?[0-9]+)?|[0-9][0-9_]*[eE][-+]?[0-9]+|\.[0-9_]+(?:[eE][-+]?[0-9]+)?|\.(?:inf|Inf|INF))$|^\.(?:nan|NaN|NAN)$"),
        list("-+0123456789."))
    return yaml.load(text, Loader=Loader)


def sec(name: str) -> dict:
    """One section of the deck, empty if the deck predates it."""
    return cfg().get(name) or {}


def yes(v) -> bool:
    return str(v).strip().lower() in ("yes", "true", "1", "on")


def sh(cmd: str, cwd: Path | str | None = None, env: dict | None = None) -> int:
    """Run a bash command (through WSL on Windows), streaming its output.
    ``cwd`` may be a Windows path (converted) or a Linux path string inside WSL."""
    prefix = "".join(f"export {k}={v}; " for k, v in (env or {}).items())
    where = cwd if isinstance(cwd, str) else (paths.to_wsl(cwd) if cwd else None)
    full = f"{prefix}cd {where} && {cmd}" if where else prefix + cmd
    print(f"$ {full}", flush=True)
    p = subprocess.Popen(paths.shell(full), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    for ln in p.stdout:
        print(ln, end="", flush=True)
    return p.wait()


def run_dir(name: str) -> Path:
    d = paths.RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ stages
def st_check(a):
    banner("check")
    from resopt.app.server import system
    s = system()
    for g in s["gpus"]:
        print(f"  GPU {g['index']}: {g['name']}, {g['mem_total']} MiB")
    print(f"  WSL: {s['wsl']}")
    print(f"  nvrs_cuda: {s['nvrs_bin'] or 'not built'}   OPM flow: {s['opm_flow'] or 'not installed'}")
    print(f"  LLM keyword help: {'available' if s['llm'] else 'offline (database only)'}")
    for mod in ("torch", "sklearn", "fastapi", "ruamel.yaml"):
        try:
            __import__(mod)
            print(f"  python: {mod} ok")
        except ImportError:
            print(f"  python: {mod} MISSING")
    if s["wsl"].get("needed") and not s["wsl"].get("installed"):
        print("  -> WSL distro missing: the solver stages cannot run here yet")
        return 1
    return 0


def st_build(a):
    banner(f"build: NVRS-CUDA, HYPRE, AmgX, Ginkgo, OPM Flow and the Norne data under {paths.RESOPT_HOME}")
    env = {"FORCE": "1"} if a.force else None
    return sh("bash install.sh nvrs data", cwd=paths.ROOT, env=env)


def st_regression(a):
    banner(f"regression: {a.case}, AmgX, mixed vs FP64 vs Tensor Core")
    out = paths.to_wsl(run_dir("regression"))
    rc = sh(f"REPEATS={a.repeats} NVRS_IN_CONTAINER=1 ./run_compar_tensor_core.sh {a.case}; "
            f"cp -f {paths.NVRS_BUILD_BENCH}/runs/amgx_compare/summary_{a.case}.txt "
            f"{paths.NVRS_BUILD_BENCH}/runs/amgx_compare/{a.case}_*.log {out}/ 2>/dev/null", cwd=paths.NVRS_BUILD)
    return rc


def st_solvers(a):
    banner(f"solvers: {a.case}, AmgX vs HYPRE vs Ginkgo, one GPU")
    out = paths.to_wsl(run_dir("solvers"))
    rc = sh(f"NVRS_IN_CONTAINER=1 ./nvrs.sh run {a.case} --no-opm --no-scaling --backend amgx,hypre,ginkgo",
            cwd=paths.NVRS_BUILD_BENCH)
    sh(f"NVRS_IN_CONTAINER=1 ./nvrs.sh report {a.case}; cp -rf runs/* {out}/ 2>/dev/null", cwd=paths.NVRS_BUILD_BENCH)
    return rc


def _nvrs_cmd(deck: Path, gpu, binary="nvrs_cuda", ranks: int = 1, autoplot: bool = True) -> str:
    exe = f"{paths.NVRS_BUILD_CUDA}/{binary}"
    env = ""
    for e in ("full_reservoir_simulator/Mixed_precision/hypre_env.sh",
              "full_reservoir_simulator/amgx-install/amgx_env.sh",
              "full_reservoir_simulator/ginkgo-install/ginkgo_env.sh"):
        f = f"{paths.NVRS_BUILD}/{e}"
        env += f"[ -f {f} ] && source {f} >/dev/null 2>&1; "
    env += f"source {paths.to_wsl(paths.ROOT / 'scripts' / 'nvrs_env.sh')} >/dev/null 2>&1; "  # mpirun as root, libs
    plot = "" if autoplot else "NVRS_AUTOPLOT=0 "
    return (f"{env}{plot}CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} mpirun -n {ranks} -x NVRS_AUTOPLOT -x CUDA_DEVICE_ORDER {exe} "
            f"{paths.to_wsl(deck)}")


def _opm_compare(a, outs: dict) -> int:
    """OPM Flow on the same deck (CPU), then benchmark/compare.py: the side-by-side report
    compare_<CASE>.html (3-D fields, well curves, errors, timing) for the NVRS runs just made."""
    stem = Path(a.deck).stem.upper()
    field = paths.field_deck(a.deck)
    if field is None:
        txt = paths.deck_text(a.deck)
        if not re.search(r"^\s*DIMENS\b", txt, re.M):
            print(f"  compare: {Path(a.deck).name} is in NVRS's own keywords; OPM Flow needs an ECLIPSE deck, so no comparison")
            return 0
        field = Path(a.deck)
    root = paths.RUNS / "nvrs" / "compare"
    case = root / stem
    opm = case / "opm"
    opm.mkdir(parents=True, exist_ok=True)
    egrid = list(opm.glob("*.EGRID"))
    if egrid and egrid[0].stat().st_mtime > Path(field).stat().st_mtime:
        print(f"  compare: OPM Flow run of {Path(field).name} already there, reused ({opm})")
    else:
        banner(f"OPM Flow on {Path(field).name} (CPU), for the comparison")
        rc = sh(f"cd {paths.to_wsl(Path(field).parent)} && flow {paths.to_wsl(field)} "
                f"--output-dir={paths.to_wsl(opm)} > {paths.to_wsl(opm / 'flow.log')} 2>&1")
        if rc:
            print(f"  compare: OPM Flow failed (see {opm / 'flow.log'})")
            return rc
    for be, out in outs.items():  # each NVRS run as nvrs_<backend>, the names compare.py looks for
        sh(f"ln -sfn {paths.to_wsl(out / 'OUTPUT')} {paths.to_wsl(case / ('nvrs_' + be))}")
    html = root / f"compare_{stem}.html"
    bench = f"{paths.NVRS_BUILD_CUDA}/benchmark"
    py = "PY=/root/physicsnemo_venv/bin/python; [ -x $PY ] || PY=python3; "
    rc = sh(f"{py}cd {bench} && $PY compare.py --runs {paths.to_wsl(root)} --case {stem} --out {paths.to_wsl(html)}")
    print(f"  compare: {'written ' + str(html) if html.exists() and not rc else 'failed'}")
    return rc


def st_nvrs(a):
    banner(f"nvrs: {Path(a.deck).name}, backends {a.backends}, GPU {a.gpu}")
    rc = 0
    outs = {}
    for be in a.backends.split(","):
        out = run_dir(f"nvrs/{Path(a.deck).stem}_{be}")
        deck = out / "CASE.DATA"
        text = paths.deck_text(a.deck)
        deck.write_text(text + f"\nOUTDIR {paths.to_wsl(out / 'OUTPUT')}\nLINSOLVER {be.upper()}\n"
                        + (a.extra.replace("\\n", "\n") + "\n" if a.extra else ""))
        for f in Path(a.deck).parent.iterdir():  # INCLUDE files
            if f.is_file() and f.suffix.upper() != ".DATA" and not (out / f.name).exists():
                shutil.copy2(f, out / f.name)
        cmd = _nvrs_cmd(deck, a.gpu, getattr(a, "binary", "nvrs_cuda"), getattr(a, "ranks_sim", 1),
                        getattr(a, "autoplot", True))
        rc |= sh(cmd + f" 2>&1 | tee {paths.to_wsl(out / 'nvrs.log')}", cwd=out)
        outs[be] = out
        if (out / "OUTPUT" / "index.html").exists():
            print(f"  report: {out / 'OUTPUT' / 'index.html'}")
    if getattr(a, "compare", False) and not rc:
        rc |= _opm_compare(a, outs)
    return rc


def st_priors(a):
    c = cfg()["priors"]
    banner(f"priors: {c['prior_method']}, {c['ensemble_size']} realisations")
    from resopt.hm import priors
    (nx, ny, nz), act, poro0, perm0, n_flt = case_grid()
    logk0 = np.log(np.maximum(perm0, 1e-3))
    if c["prior_method"] == "two-point":
        perm, poro, flt = priors.two_point_ensemble((nx, ny, nz), act, poro0, logk0, c["ensemble_size"],
                                                    rho=c["poro_perm_corr"], range_cells=c["range_cells"],
                                                    n_faults=n_flt, seed=c["seed"])
    elif c["prior_method"] == "mpslib":
        ti = priors.channel_training_image(160, 160, seed=c["seed"])
        perm, poro, _ = priors.mpslib_ensemble((nx, ny, nz), act, ti, c["ensemble_size"],
                                               {0: (np.log(50), 0.5, 0.12, 0.03), 1: (np.log(800), 0.6, 0.27, 0.03)},
                                               method=c.get("mpslib_method", "mps_snesim_tree"), seed=c["seed"])
        flt = np.full((c["ensemble_size"], n_flt), 0.6)
    else:
        ti = priors.channel_training_image(160, 160, seed=c["seed"])
        perm, poro, _ = priors.mps_ensemble((nx, ny, nz), act, ti, c["ensemble_size"],
                                            {0: (np.log(50), 0.5, 0.12, 0.03), 1: (np.log(800), 0.6, 0.27, 0.03)},
                                            seed=c["seed"], n_neigh=c["ds_neighbours"],
                                            threshold=c["ds_threshold"], max_frac=c["ds_scan_fraction"])
        flt = np.full((c["ensemble_size"], n_flt), 0.6)
    out = run_dir("priors")
    np.savez_compressed(out / "prior.npz", perm=perm.astype(np.float32), poro=poro.astype(np.float32),
                        faults=flt.astype(np.float32), actnum=act)
    print(f"  wrote {out / 'prior.npz'}: perm {perm.shape}, poro {poro.shape}, faults {flt.shape}")
    return 0


def _norne_array(name, n):
    """Read a Norne property file of surrogate/simulator_data (keyword data, possibly with n*v repeats)."""
    vals = []
    for f in (paths.NORNE / "simulator_data").rglob(name):
        for ln in f.read_text(errors="replace").splitlines():
            ln = ln.split("--", 1)[0].strip()
            if not ln or ln[0].isalpha():
                continue
            for tok in ln.replace("/", " ").split():
                if "*" in tok:
                    k, v = tok.split("*")
                    vals += [float(v)] * int(k)
                else:
                    vals.append(float(tok))
        break
    a = np.array(vals[:n])
    if a.size != n:
        raise RuntimeError(f"{name}: read {a.size} values, expected {n}")
    return a


def case_grid():
    """Grid of the configured case: (dims, actnum (n,) bool, poro (n,), perm mD (n,), n_faults).

    Norne reads its property files; any other case reads DIMENS, ACTNUM, PORO and PERMX
    from its field deck and the files it INCLUDEs (natural order), so the priors and the
    optimiser work on whatever deck workflow.case names."""
    name = str(cfg()["workflow"]["case"])
    if name.upper() == "NORNE":
        n = 46 * 112 * 22
        return ((46, 112, 22), _norne_array("ACTNUM_0704.prop", n).astype(bool),
                _norne_array("porosity.dat", n), _norne_array("permx.dat", n), 53)
    from resopt.case import Case
    cs = Case(name)
    n = int(np.prod(cs.dims))
    if cs.native:  # a self-contained NVRS deck (Deck Studio): its PERMFILE/POROFILE or stand-in rock
        perm, poro = cs.base_rock()
        return cs.dims, cs.actnum, poro, perm, 0
    arrs = _deck_arrays(cs.field, ("PERMX", "PORO", "ACTNUM"), n)
    act = arrs["ACTNUM"].astype(bool) if "ACTNUM" in arrs else cs.actnum
    poro = arrs.get("PORO", np.full(n, 0.2))
    perm = arrs.get("PERMX", np.full(n, 100.0))
    for k, d in (("PORO", 0.2), ("PERMX", 100.0)):
        if k not in arrs:
            print(f"  note: {cs.field.name} has no {k}; using {d} as the prior mean")
    n_flt = len(_multflt_names(cs.field))
    return cs.dims, act, poro, perm, n_flt


def _deck_files(field: Path):
    """The field deck and every file it INCLUDEs, in reading order."""
    out, todo = [], [field]
    while todo:
        f = todo.pop(0)
        if not f.exists() or f in out:
            continue
        out.append(f)
        txt = f.read_text(errors="replace")
        for m in re.finditer(r"^\s*INCLUDE\s*\n\s*'([^']+)'", txt, re.M | re.I):
            v = m.group(1)
            todo.append(paths.local(v) if v.startswith("/") else f.parent / v)
    return out


def _deck_arrays(field: Path, keys, n):
    """Full-grid arrays (n*v repeats expanded) for the keywords found in the deck files."""
    found = {}
    for f in _deck_files(field):
        lines = f.read_text(errors="replace").splitlines()
        i = 0
        while i < len(lines):
            kw = lines[i].split("--", 1)[0].strip().upper()
            if kw in keys and kw not in found:
                vals, i = [], i + 1
                while i < len(lines):
                    ln = lines[i].split("--", 1)[0].strip()
                    i += 1
                    end = "/" in ln
                    for tok in ln.split("/", 1)[0].split():
                        if "*" in tok:
                            r, v = tok.split("*")
                            vals += [float(v)] * int(r)
                        else:
                            vals.append(float(tok))
                    if end:
                        break
                if len(vals) == n:
                    found[kw] = np.array(vals)
                continue
            i += 1
    return found


def _multflt_names(field: Path):
    names = []
    for f in _deck_files(field):
        m = re.search(r"^\s*MULTFLT\s*\n(.*?)^\s*/\s*$", f.read_text(errors="replace"), re.M | re.S | re.I)
        if m:
            for ln in m.group(1).splitlines():
                t = ln.split("--", 1)[0].split()
                if t:
                    names.append(t[0].strip("'"))
    return names


def _member_deck(base: Path, k: int, perm, poro, flt, out: Path) -> Path:
    """Write member k: the base deck with its PERMX/Y/Z and PORO overridden.

    Norne's run deck takes active-cell arrays before EDIT.  Any other case goes through
    resopt.case.Case.member, which copies its field deck and INCLUDEs full-grid rock."""
    if str(cfg()["workflow"]["case"]).upper() != "NORNE" and Path(base).stem.upper() != "NORNE":
        from resopt.case import Case
        cs = Case(Path(base).stem, Path(base).parent)
        act = case_grid()[1]
        full_k, full_p = np.zeros(act.size), np.zeros(act.size)
        pk, pp = np.asarray(perm, float), np.asarray(poro, float)
        if pk.size == act.size:
            full_k, full_p = pk, pp
        else:
            full_k[act], full_p[act] = pk, pp
        return cs.member(out, k, full_k, full_p)
    d = out / f"M{k:04d}"
    d.mkdir(parents=True, exist_ok=True)

    def arr(kw, v):
        body = "\n".join(" ".join(f"{x:.6g}" for x in v[i:i + 8]) for i in range(0, len(v), 8))
        return f"{kw}\n{body}\n/\n"

    (d / "MEMBER.INC").write_text(arr("PERMX", perm) + arr("PERMY", perm) + arr("PERMZ", 0.1 * perm)
                                  + arr("PORO", poro))
    txt = paths.deck_text(base)
    txt = txt.replace("\nEDIT", "\nINCLUDE\n 'MEMBER.INC' /\n\nEDIT", 1)
    (d / "CASE.DATA").write_text(txt + f"\nOUTDIR {paths.to_wsl(d / 'OUTPUT')}\n")
    return d / "CASE.DATA"


def st_forward(a):
    c = cfg()
    gpus = c["workflow"]["gpus"]
    banner(f"forward: NVRS-CUDA on every prior member, GPUs {gpus}")
    pr = np.load(paths.RUNS / "priors" / "prior.npz")
    base = paths.case_deck(c['workflow']['case'])
    out = run_dir("forward")
    n = pr["perm"].shape[0] if a.limit <= 0 else min(a.limit, pr["perm"].shape[0])
    act = pr["actnum"]
    from concurrent.futures import ThreadPoolExecutor

    def one(k):
        deck = _member_deck(base, k, pr["perm"][k][act], pr["poro"][k][act], pr["faults"][k], out)
        if (deck.parent / "OUTPUT").exists() and not a.force:
            return 0
        gpu = gpus[k % len(gpus)]
        cmd = _nvrs_cmd(deck, gpu) + f" > {paths.to_wsl(deck.parent / 'nvrs.log')} 2>&1"
        t = time.time()
        rc = subprocess.run(paths.shell(f"cd {paths.to_wsl(deck.parent)} && {cmd}")).returncode
        print(f"  member {k:4d} on GPU {gpu}: rc={rc}  {time.time() - t:.1f}s", flush=True)
        return rc

    with ThreadPoolExecutor(len(gpus)) as ex:
        rcs = list(ex.map(one, range(n)))
    print(f"  {sum(r == 0 for r in rcs)}/{n} members finished")
    return 0 if all(r == 0 for r in rcs) else 1


def st_dataset(a):
    banner("dataset: pressure/saturation series, rates, dt sequences")
    from resopt.ml.pressure_prior import restart_series
    out = run_dir("dataset")
    runs = sorted((paths.RUNS / "forward").glob("M*/OUTPUT"))
    n = 0
    for r in runs:
        unrst = next(r.rglob("*.UNRST"), None)
        if unrst is None:
            continue
        s = restart_series(unrst)
        np.savez_compressed(out / f"{r.parent.name}.npz", **s)
        n += 1
    print(f"  packed {n} runs into {out}")
    return 0 if n else 1


def st_train_dt(a):
    c = cfg()["ml"]
    banner(f"train-dt: {c['dt_model']}, quantile {c['dt_quantile']}")
    from resopt.ml import dt_predictor as dp
    deck = paths.case_deck(cfg()['workflow']['case'])
    if paths.field_deck(deck) is not None:  # the schedule is in the corner-point deck
        deck = paths.field_deck(deck)
    steps = dp.schedule_steps(deck)
    X = dp.feature_matrix(steps)
    runs = []
    for d in sorted((paths.RUNS / "forward").glob("M*")) + sorted((paths.RUNS / "nvrs").glob("*")):
        seq = next(d.rglob("dt_sequence.txt"), None)
        if seq is None:
            continue
        y, f = dp.labels_from_run(steps, seq, d / "nvrs.log")
        runs.append((X, y, f))
    if not runs:
        print("  no runs with dt_sequence.txt yet (run `forward` or `nvrs` first)")
        return 1
    print(f"  {len(runs)} runs, {len(steps)} report steps each")
    if c["dt_model"] == "FNO1d":
        m = dp.FNODt(tau=c["dt_quantile"], epochs=c["fno_epochs"] * 5).fit(runs)
    else:
        Xs = np.concatenate([r[0] for r in runs])
        ys = np.concatenate([r[1] for r in runs])
        fs = np.concatenate([r[2] for r in runs])
        m = dp.QuantileGBM(tau=c["dt_quantile"]).fit(Xs, ys, fs)
    yh = m.predict(X)
    out = run_dir("ml")
    info = dp.write_dtseq(steps, yh, out / "dt_predicted.txt")
    ys = np.nanmean(np.stack([r[1] for r in runs]), 0)
    cover = float(np.nanmean(yh <= ys + 1e-9))
    print(f"  predicted {info['substeps']} substeps over {info['report_steps']} report steps; "
          f"predicted <= observed safe dt on {100 * cover:.0f}% of steps")
    (out / "dt_model.json").write_text(json.dumps({"model": c["dt_model"], "tau": c["dt_quantile"],
                                                   "coverage": cover, **info}))
    return 0


def st_train_prior(a):
    c = cfg()["ml"]
    banner(f"train-prior: {c['prior_model']}")
    from resopt.ml import pressure_prior as pp
    files = sorted((paths.RUNS / "dataset").glob("M*.npz"))
    if len(files) < 2:
        print("  need at least two runs in runs/dataset (run `forward` and `dataset`)")
        return 1
    series = [dict(np.load(f)) for f in files]
    train, test = series[:-1], series[-1]
    if c["prior_model"] == "Extrapolate":
        model = pp.Extrapolate()
        pred = [test["p"][0]] + [test["p"][1]] + [model.predict_next(test["p"][k - 1], test["p"][k],
                                                                     test["t"][k] - test["t"][k - 1],
                                                                     test["t"][k + 1] - test["t"][k])
                                                 for k in range(1, len(test["p"]) - 1)]
    else:
        model = pp.PODRidge().fit(train)
        pred = [test["p"][0]] + [model.predict_next(test["p"][k]) for k in range(len(test["p"]) - 1)]
    pred = np.array(pred)
    gains = [pp.prior_quality(pred[k + 1], test["p"][k + 1], test["p"][k])["gain"]
             for k in range(len(test["p"]) - 1)]
    out = run_dir("ml")
    pp.write_prior(out / "pressure_prior.bin", test["t"], pred)
    print(f"  held-out run: mean gain {np.mean(gains):.3f} (fraction of the Newton pressure correction removed)")
    (out / "prior_model.json").write_text(json.dumps({"model": c["prior_model"], "mean_gain": float(np.mean(gains)),
                                                     "gains": [float(g) for g in gains]}))
    return 0


def st_ml_check(a):
    c = cfg()["ml"]
    banner("ml-check: same case with the adaptive controller, with the predicted dt, and with dt + prior")
    ml = paths.RUNS / "ml"
    case = paths.case_deck(cfg()['workflow']['case'])
    arms = {"baseline": "", "ml_dt": f"DTSEQFILE {paths.to_wsl(ml / 'dt_predicted.txt')}\nDTKEEP 1"}
    if (ml / "pressure_prior.bin").exists():
        arms["ml_dt_prior"] = arms["ml_dt"] + (f"\nPRESSUREPRIOR {paths.to_wsl(ml / 'pressure_prior.bin')}"
                                               f"\nPRIORBLEND {c['prior_blend']}\nPRIORMAXDP {c['prior_max_dp']}")
    rc = 0
    for name, extra in arms.items():
        ns = argparse.Namespace(deck=str(case), backends="amgx", gpu=0, extra=extra.replace("\n", "\\n"))
        out = paths.RUNS / "nvrs" / f"{case.stem}_amgx"
        rc |= st_nvrs(ns)
        dst = run_dir(f"ml_check/{name}")
        for f in ("nvrs.log",):
            if (out / f).exists():
                shutil.copy2(out / f, dst / f)
    _ml_table()
    return rc


def _ml_table():
    import re
    rows = []
    for d in sorted((paths.RUNS / "ml_check").glob("*")):
        log = (d / "nvrs.log").read_text(errors="replace") if (d / "nvrs.log").exists() else ""
        wall = re.findall(r"simulation finished in ([0-9.]+) s", log)
        rate = re.findall(r"Rates *: *([0-9.]+) Newton per accepted substep", log)
        chops = len(re.findall(r"\[chop\]", log))
        rows.append((d.name, wall[-1] if wall else "-", rate[-1] if rate else "-", chops))
    print(f"\n  {'arm':<14}{'wall s':>10}{'Newton/sub':>12}{'chop lines':>12}")
    for r in rows:
        print(f"  {r[0]:<14}{r[1]:>10}{r[2]:>12}{r[3]:>12}")


def _surrogate_env() -> str:
    venv = paths.to_wsl(paths.ROOT / ".venv" / "bin" / "activate")
    return (f"source {venv} 2>/dev/null; source {paths.to_wsl(paths.ROOT / 'scripts' / 'nvrs_env.sh')}; "
            "export MASTER_ADDR=127.0.0.1 MASTER_PORT=12355 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TRITON_JIT=0; ")


def _surrogate_overrides() -> str:
    """Hydra overrides for the surrogate from the resopt deck's `surrogate:` section."""
    s = sec("surrogate")
    if not s:
        return ""
    o = [f"custom.numerical_solver={s.get('numerical_solver', 'nvrs')}", "custom.enter=No",
         f"custom.fno_type={s.get('fno_type', 'FNO')}", f"custom.model_type={s.get('model_type', 'FNO')}",
         f"custom.ntrain={int(s.get('ntrain', 100))}"]
    return " ".join(o + str(s.get("overrides") or "").split())


def _surrogate(script: str, ranks: int) -> int:
    """One step of the Norne surrogate (surrogate/src), a Hydra app launched with torchrun."""
    return sh(f"{_surrogate_env()}torchrun --nproc_per_node {ranks} --nnodes 1 --standalone {script} "
              f"{_surrogate_overrides()}", cwd=paths.NORNE / "src")


def st_surrogate(a):
    banner(f"surrogate: Norne PINO/FNO, data -> train -> CCR -> inference -> history matching, {a.ranks} GPU(s)")
    return sh(f"{_surrogate_env()}bash well_modeling.sh --ranks {a.ranks} --config conf/DECK_CONFIG.yaml",
              cwd=paths.NORNE / "src")


def st_sur_data(a):
    banner("sur-data: labelled Norne ensemble (numerical_solver in DECK_CONFIG.yaml; default NVRS)")
    return _surrogate("extract_data.py", 1)


def st_sur_train(a):
    banner(f"sur-train: FNO/PINO training on {a.ranks} GPU(s)")
    return _surrogate("train.py", a.ranks)


def st_sur_infer(a):
    banner("sur-infer: CCR mixture of experts, then surrogate vs simulator")
    return _surrogate("moe_ccr.py", 1) or _surrogate("inference.py", 1)


def st_sur_hm(a):
    banner(f"sur-hm: alpha-REKI history matching through the surrogate, {a.ranks} GPU(s)")
    # the forecast's error against NVRS-CUDA first (measured once; nvrs_wf/model_error.sh)
    return sh(f"{_surrogate_env()}bash nvrs_wf/model_error.sh", cwd=paths.NORNE.parent) or _surrogate("run_inverse.py", a.ranks)


def _run_deck() -> str:
    """The Linux path of the case deck to run: the install.sh copy for shipped cases, else the deck itself."""
    name = cfg()["workflow"]["case"]
    run = f"{paths.RUN_DECKS}/{name}.DATA"
    return run if paths.local(run).exists() else paths.to_wsl(paths.case_deck(name))


def st_ar(a):
    banner(f"ar: autoregressive flow map on the forward runs, {a.ranks} GPU(s)")
    if not sorted((paths.RUNS / "forward").glob("M*/OUTPUT")):
        print("  no forward runs yet (run the `forward` stage first)")
        return 1
    deck = _run_deck()  # runnable copy (install.sh data), else the case deck
    out = run_dir("surrogate")
    launch = f"torchrun --standalone --nproc_per_node {a.ranks}" if a.ranks > 1 else "python"
    venv = f"source {paths.to_wsl(paths.ROOT / '.venv' / 'bin' / 'activate')} 2>/dev/null; "
    s = sec("ar_surrogate")
    hp = "".join(f" --{k.replace('_', '-')} {s[k]}" for k in
                 ("epochs", "lr", "width", "J", "K", "noise_std", "noise_prob", "w_unroll", "w_semi", "w_well",
                  "val_frac") if k in s)
    return sh(f"{venv}{launch} -m resopt.generic_ar.train "
              f"--runs-glob '{paths.to_wsl(paths.RUNS)}/forward/M*/OUTPUT' --deck {deck} "
              f"--out {paths.to_wsl(out / 'generic_ar.pt')}{hp}", cwd=paths.ROOT)


def _ar_model() -> Path:
    return paths.RUNS / "surrogate" / "generic_ar.pt"


def _ar_surrogate(perm_template=None):
    """The trained autoregressive surrogate, as a forward model (resopt.generic_ar.forward_adapter)."""
    from resopt.generic_ar.forward_adapter import ARSurrogate
    tmpl = sorted((paths.RUNS / "forward").glob("M*/OUTPUT"))[0]
    deck = paths.local(_run_deck())
    return ARSurrogate(_ar_model(), tmpl, deck,
                       producer_rate=float(sec("optimisation").get("proxy_primary_rate", 1650.0)))


def ensure_ar_surrogate(a, retrain=False) -> int:
    """Train the autoregressive surrogate unless one exists: priors -> NVRS runs -> training."""
    if _ar_model().exists() and not retrain:
        print(f"  surrogate found: {_ar_model()} (set retrain_surrogate: Yes to train it again)")
        return 0
    n = int(sec("ar_surrogate").get("training_runs", 20))
    have = len(sorted((paths.RUNS / "forward").glob("M*/OUTPUT")))
    print(f"  training the autoregressive surrogate: {have} NVRS runs present, {n} wanted")
    if have < n:
        if not (paths.RUNS / "priors" / "prior.npz").exists():
            rc = st_priors(a)
            if rc:
                return rc
        a.limit = n
        rc = st_forward(a)
        if rc:
            return rc
    a.ranks = int(sec("ar_surrogate").get("ranks", 1))
    return st_ar(a)


def ensure_norne_surrogate(a, retrain=False) -> int:
    """Train the Norne PINO/FNO surrogate as the Norne example does, unless a model exists."""
    models = list((paths.NORNE / "MODELS").rglob("*.pth")) + list((paths.NORNE / "MODELS").rglob("*.pt"))
    if models and not retrain:
        print(f"  Norne surrogate found: {models[0].parent}")
        return 0
    a.ranks = int(sec("surrogate").get("ranks", 1))
    return st_sur_data(a) or st_sur_train(a) or st_sur_infer(a)


def st_hm(a):
    c = cfg()["history_matching"]
    fwd_kind = str(c.get("forward", "nvrs")).lower()
    method = str(c["assimilation"])
    banner(f"hm: {method}, forward model {fwd_kind}")
    if method.upper() == "ADJOINT" and fwd_kind == "nvrs":  # NVRS-CUDA's own discrete adjoint
        return st_nvrs_hm(a)
    if fwd_kind == "surrogate" and str(c.get("surrogate_kind", "ar")).lower() == "norne_pino":
        rc = ensure_norne_surrogate(a, yes(c.get("retrain_surrogate", "No")))
        return rc or st_sur_hm(a)
    sur = None
    if fwd_kind == "surrogate":
        rc = ensure_ar_surrogate(a, yes(c.get("retrain_surrogate", "No")))
        if rc:
            return rc
        sur = _ar_surrogate()
    from resopt.hm.ensemble import history_match
    ds = sorted((paths.RUNS / "forward").glob("M*/OUTPUT"))
    pr = np.load(paths.RUNS / "priors" / "prior.npz")
    from resopt.hm import observations as obs
    # The observed field: an NVRS output directory holding the history (observed_run), or, in a
    # synthetic study, member 0 of runs/forward plays the truth and is left out of the prior.
    truth = Path(c["observed_run"]) if c.get("observed_run") else (ds[0] if ds else None)
    if truth is None:
        print("  no observed run: set history_matching.observed_run, or run priors + forward first")
        return 1
    lay = obs.layout(truth, tuple(c.get("data", obs.PRODUCER_QUANTITIES + obs.INJECTOR_QUANTITIES)),
                     int(c.get("report_times", 12)))
    if sur is not None and sur.rate_only:
        lay = obs.rate_rows(lay)  # an older rate-only head predicts no injector BHP
    d_true = obs.data(truth, lay)
    D, keep = [], []
    for k, r in enumerate(ds):
        if not c.get("observed_run") and k == 0:
            continue
        try:
            D.append(obs.data(r, lay))
            keep.append(k)
        except FileNotFoundError:
            continue
    if len(D) < 10:
        print("  need >= 10 simulated members in runs/forward")
        return 1
    D = np.array(D)
    act = pr["actnum"]
    M = np.log(pr["perm"][keep][:, act])
    M = np.vstack([M[:1], M])  # row 0 is a placeholder: the ensemble below is M[1:] == every kept member
    noise = {k: tuple(v) for k, v in (c.get("noise") or {}).items()}
    Cd = obs.noise_variance(d_true, lay, noise)
    print(f"  data: {', '.join(sorted({q for q, _ in lay.rows}))} for {len(lay.producers)} producers"
          f" and {len(lay.injectors)} injectors at {len(lay.times)} report times = {d_true.size} values")
    if sur is not None:
        print(f"  forward model: autoregressive surrogate {_ar_model().name} (injector BHP not among its outputs)")
    out = run_dir("hm")
    if c["assimilation"] == "DDPM-DSI":
        from resopt.hm.ddpm_dsi import DDPMConfig, DDPMDSI
        m = DDPMDSI(DDPMConfig(rank=c["ddpm_rank"], T=c["ddpm_steps"], epochs=c["ddpm_epochs"],
                               guidance=c["ddpm_guidance"])).fit(M[1:], D, log_every=500)
        post = m.sample(d_true, n=100, Cd_diag=Cd)
        np.savez_compressed(out / "posterior_ddpm_dsi.npz", logperm=post.astype(np.float32))
        print(f"  DDPM-DSI: PCA energy {m.energy:.3f}; 100 posterior samples written; "
              f"posterior log-perm sd {post.std(0).mean():.3f} vs prior {M.std(0).mean():.3f}")
        return 0
    # Ensemble methods: every iteration simulates the updated ensemble with NVRS on all GPUs.
    gpus = cfg()["workflow"]["gpus"]
    base = paths.case_deck(cfg()['workflow']['case'])
    poro = pr["poro"][keep][:, act]
    flt = pr["faults"][keep]
    it_box = {"i": 0}

    def forward_surrogate(Mlog):
        it_box["i"] += 1
        G = []
        for k in range(len(Mlog)):
            full = np.array(pr["perm"][keep[k]], float)
            full[act] = np.exp(Mlog[k])
            G.append(sur.hm_data(full, pr["poro"][keep[k]], lay))
        print(f"  surrogate evaluated {len(G)} members", flush=True)
        return np.array(G)

    def forward(Mlog):
        if sur is not None:
            return forward_surrogate(Mlog)
        it_dir = run_dir(f"hm/iter{it_box['i']:02d}")
        it_box["i"] += 1
        from concurrent.futures import ThreadPoolExecutor

        def one(k):
            deck = _member_deck(base, k, np.exp(Mlog[k]), poro[k], flt[k], it_dir)
            subprocess.run(paths.shell(f"cd {paths.to_wsl(deck.parent)} && " + _nvrs_cmd(deck, gpus[k % len(gpus)])
                                       + f" > {paths.to_wsl(deck.parent / 'nvrs.log')} 2>&1"))
            try:
                return obs.data(deck.parent / "OUTPUT", lay)
            except FileNotFoundError:  # a failed member takes the ensemble mean
                return None

        with ThreadPoolExecutor(len(gpus)) as ex:
            G = list(ex.map(one, range(len(Mlog))))
        ok = [g for g in G if g is not None]
        fill = np.mean(ok, 0) if ok else np.zeros_like(d_true)
        print(f"  simulated {len(ok)}/{len(G)} members", flush=True)
        return np.array([g if g is not None else fill for g in G])

    lo, hi = np.log(1.0), np.log(20000.0)  # permeability bounds, mD (Norne minn/maxx)
    if method.upper() in ("ADJOINT", "RML") and sur is None and method.upper() == "RML":
        raise ValueError("RML needs the surrogate's gradient: not available on NVRS-CUDA")
    if method.upper() == "RML":  # randomised maximum likelihood, one adjoint-driven L-BFGS-B per member
        from scipy.optimize import minimize
        n_rml = min(int(c.get("rml_members", 10)), len(M) - 1)
        s0 = np.maximum(M[1:].std(0), 1e-3)
        rng = np.random.default_rng(0)
        poro0 = pr["poro"][keep[0]]
        post, fin = [], []
        for j in range(n_rml):
            mj = M[1 + j]
            dj = d_true + rng.standard_normal(d_true.size) * np.sqrt(Cd)

            def fg(x):
                J, g = sur.misfit_grad(x, act, dj, Cd, poro0, lay)
                return J + 0.5 * np.sum(((x - mj) / s0) ** 2), g + (x - mj) / s0 ** 2
            r = minimize(fg, mj, jac=True, method="L-BFGS-B", bounds=[(lo, hi)] * mj.size,
                         options={"maxiter": int(c.get("max_iter", 20))})
            post.append(r.x)
            fin.append(float(r.fun))
            print(f"  RML member {j + 1}/{n_rml}: objective {fg(mj)[0]:.4g} -> {r.fun:.4g} ({r.nit} iterations)", flush=True)
        np.savez_compressed(out / "posterior_RML.npz", logperm=np.array(post, np.float32), objective=fin)
        return 0
    if method.upper() == "ADJOINT":  # surrogate adjoint: reverse-mode gradient of the rollout, then L-BFGS-B
        from scipy.optimize import minimize
        m0, s0 = M[1:].mean(0), np.maximum(M[1:].std(0), 1e-3)
        poro0 = pr["poro"][keep[0]]
        hist = []

        def fg(x):
            J, g = sur.misfit_grad(x, act, d_true, Cd, poro0, lay)
            Jp = 0.5 * np.sum(((x - m0) / s0) ** 2)
            hist.append(J + Jp)
            print(f"  eval {len(hist):3d}: data misfit {J:.4g}  prior {Jp:.4g}", flush=True)
            return J + Jp, g + (x - m0) / s0 ** 2
        r = minimize(fg, m0, jac=True, method="L-BFGS-B", bounds=[(lo, hi)] * m0.size,
                     options={"maxiter": int(c.get("max_iter", 20))})
        np.savez_compressed(out / "posterior_ADJOINT.npz", logperm=r.x[None].astype(np.float32), misfit=hist)
        print(f"  objective {hist[0]:.4g} -> {r.fun:.4g} in {r.nit} L-BFGS-B iterations ({len(hist)} gradients)")
        return 0
    n_times = len(lay.times)
    res = history_match(M[1:], forward, d_true, Cd, method=c["assimilation"], n_assim=c["n_assim"],
                        max_iter=c["max_iter"], bounds=(np.full(M.shape[1], lo), np.full(M.shape[1], hi)),
                        n_times=n_times, step=float(c.get("ies_step", 0.6)),
                        callback=lambda i, msg, *_: print("  " + msg, flush=True))
    np.savez_compressed(out / f"posterior_{c['assimilation']}.npz", logperm=res.ensembles[-1].astype(np.float32),
                        misfit_mean=res.misfit_mean, alphas=res.alphas)
    print(f"  misfit {res.misfit_mean[0]:.4g} -> {res.misfit_mean[-1]:.4g} over {len(res.alphas)} updates")
    return 0


def _posterior_perm(act):
    """Posterior-mean permeability (nx, ny, nz) of the last history match, or None."""
    f = sorted((paths.RUNS / "hm").glob("posterior_*.npz"))
    pr_f = paths.RUNS / "priors" / "prior.npz"
    if not f or not pr_f.exists() or not yes(sec("optimisation").get("use_posterior", "Yes")):
        return None
    z, pr = np.load(f[-1]), np.load(pr_f)
    if "logperm" not in z:
        return None
    nx, ny, nz = act.shape
    full = np.array(pr["perm"][0], float)
    v = np.exp(np.asarray(z["logperm"], float).mean(0))
    if v.size != pr["actnum"].sum():
        return None
    full[pr["actnum"]] = v
    return full.reshape(nz, ny, nx).transpose(2, 1, 0)


def _corner_columns(top, bot, egrid=None):
    """Corner points of every active column for the GUI's 3-D view: the 4 top corners of its first active
    layer and the 4 bottom corners of its last, (x, y, depth) in metres from the EGRID COORD / ZCORN
    (pillars interpolated to the corner depth).  {"cols": [[i, j, x00, y00, z00, ... 24 values], ...]}
    with corners ordered (i, j), (i+1, j), (i+1, j+1), (i, j+1), top then bottom.  None without an EGRID."""
    try:
        from resopt.generic_ar.eclio import read_records
        if egrid is None:
            cands = sorted((paths.NORNE / "simulator_data").glob("*.EGRID"))
            if not cands:
                return None
            egrid = cands[0]
        rec = {kw: a for kw, a in read_records(Path(egrid)) if kw in ("GRIDHEAD", "COORD", "ZCORN")}
        nx, ny, nz = (int(v) for v in rec["GRIDHEAD"][1:4])
        if (nx, ny) != top.shape:
            return None
        coord = np.asarray(rec["COORD"], float).reshape(ny + 1, nx + 1, 6)
        zc = np.asarray(rec["ZCORN"], float).reshape(2 * nz, 2 * ny, 2 * nx)
        x0, y0 = coord[..., 0].min(), coord[..., 1].min()
        out = []
        for i in range(nx):
            for j in range(ny):
                if top[i, j] < 0:
                    continue
                vals = []
                for kz, layer in ((0, top[i, j]), (1, bot[i, j])):
                    for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        z = zc[2 * layer + kz, 2 * j + b, 2 * i + a]
                        x1, y1, z1, x2, y2, z2 = coord[j + b, i + a]
                        f = (z - z1) / (z2 - z1) if abs(z2 - z1) > 1e-9 else 0.0
                        vals += [round(x1 + f * (x2 - x1) - x0, 1), round(y1 + f * (y2 - y1) - y0, 1), round(z, 1)]
                out.append([i, j] + vals)
        return {"source": Path(egrid).name, "cols": out}
    except Exception:
        return None  # the view falls back to the layer-index box


class _Live:
    """runs/optimise/live.json: the best plan of every generation/iteration, for the GUI's placement movie.
    The map is the top view of the model (log10 of the mean permeability over the active layers)."""

    def __init__(self, act, perm, optimiser):
        self.f = run_dir("optimise") / "live.json"
        nx, ny, _ = act.shape
        # with np.errstate(all="ignore"):
        # errstate does not stop nanmean's "Mean of empty slice" RuntimeWarning (inactive columns): it reached
        # the placement log through PowerShell's stderr wrapping (2026-12-15)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            k = np.where(act, np.log10(np.maximum(perm, 1e-6)), np.nan)
            m = np.nanmean(k, axis=2)
        self.d = {"nx": int(nx), "ny": int(ny), "optimiser": str(optimiser), "status": "running",
                  "map": [[None if not np.isfinite(m[i, j]) else round(float(m[i, j]), 3) for i in range(nx)]
                          for j in range(ny)], "frames": []}
        # first and last active layer of every column (None: inactive column), for the GUI's 3-D view
        nz = act.shape[2]
        anyc = act.any(axis=2)
        top = np.where(anyc, np.argmax(act, axis=2), -1)
        bot = np.where(anyc, nz - 1 - np.argmax(act[:, :, ::-1], axis=2), -1)
        self.d["nz"] = int(nz)
        self.d["top"] = [[int(top[i, j]) if top[i, j] >= 0 else None for i in range(nx)] for j in range(ny)]
        self.d["bot"] = [[int(bot[i, j]) if bot[i, j] >= 0 else None for i in range(nx)] for j in range(ny)]
        cp = _corner_columns(top, bot)
        if cp is not None:
            self.d["cp"] = cp
        self._write()

    def _write(self):
        try:
            tmp = self.f.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.d))
            tmp.replace(self.f)
        except OSError:
            pass  # the movie is a view; never let it stop the optimisation

    def add(self, phase, step, npv, plan):
        try:
            self.d["frames"].append({"phase": phase, "step": int(step), "npv": float(npv), "wells": [
                {"name": w.name, "kind": w.kind, "i": int(w.i), "j": int(w.j), "k1": int(w.k1), "k2": int(w.k2),
                 "rate": float(w.rate)} for w in plan.wells]})
            self._write()
        except Exception:
            pass

    def done(self, ok=True):
        self.d["status"] = "done" if ok else "failed"
        self._write()


def st_optimise(a):
    c = cfg()["optimisation"]
    from resopt.optim import log
    from resopt.optim.forward import CRMProxy, NVRSForward
    from resopt.optim.npv import Economics
    from resopt.optim.wells import Space, ga, pso
    (nx, ny, nz), act, _, perm, _ = case_grid()
    act = act.reshape(nz, ny, nx).transpose(2, 1, 0)
    perm = perm.reshape(nz, ny, nx).transpose(2, 1, 0)
    space = Space(act, c["n_producers"], c["n_injectors"], c["rate_min"], c["rate_max"])
    econ = Economics(oil_price=c["oil_price"], gas_price=c["gas_price"], water_prod_cost=c["water_prod_cost"],
                     water_inj_cost=c["water_inj_cost"], discount_rate=c["discount_rate"],
                     water_treatment_capacity=c["water_treatment_capacity"],
                     injection_capacity=c["injection_capacity"], capex_producer=c["capex_producer"],
                     capex_injector=c["capex_injector"], penalty_water=c.get("penalty", 1300.0),
                     penalty_inj=c.get("penalty", 1300.0))
    from resopt.optim.wells import SubSpace, encode
    kind = str(c.get("forward", "proxy" if yes(c.get("use_proxy", "Yes")) else "nvrs")).lower()
    target = str(c.get("target", "both")).lower()
    model = f"case {cfg()['workflow']['case']}"
    post = _posterior_perm(act)  # after history matching, optimise on the matched model
    bd = c.get("base_deck")  # a ready matched-model deck (Norne surrogate HM: runs/norne_wf/hm_to_deck.py)
    if bd:
        post = None
        model = log.short(bd)
        pf = Path(bd).parent / "matched_perm.npy"  # (nx, ny, nz) mD, for the CRM proxy
        if pf.exists():
            perm = np.load(pf)
    if post is not None:
        perm = post
        model = "posterior mean of the history match"
    if kind == "proxy":
        fwd = CRMProxy(perm, act, t_end=c["horizon_days"], primary_rate=c.get("proxy_primary_rate", 1650.0))
    elif kind == "perwell":  # per-well hybrid well model on the best-R2 matched model, any number of wells
        from resopt.optim.forward import PerWellForward
        fwd = PerWellForward(t_end=c["horizon_days"], gpu=str(c.get("perwell_gpu", 1)))
    elif kind == "analytic":  # NVRS-CUDA's producer equations on the matched model's states (method A)
        from resopt.optim.forward import AnalyticForward
        fwd = AnalyticForward(t_end=c["horizon_days"], gpu=str(c.get("perwell_gpu", 1)))
    elif kind == "label_free":  # training_mode physics: the forecast from the equations, the new wells inside them
        from resopt.optim.forward import LabelFreeForward
        log.say("  starting the label-free forecast on the GPUs, about a minute ...")
        fwd = LabelFreeForward(bd, t_end=c["horizon_days"], gpu=os.environ.get("PLACE_GPUS") or str(c.get("perwell_gpu", 1)))
    elif kind == "surrogate":
        rc = ensure_ar_surrogate(a, yes(c.get("retrain_surrogate", "No")))
        if rc:
            return rc
        sur = _ar_surrogate()
        perm_nat = perm.transpose(2, 1, 0).reshape(-1)
        fwd = lambda plan: sur(plan, t_end=c["horizon_days"], perm=perm_nat)  # noqa: E731
    else:
        base = Path(bd) if bd else paths.case_deck(cfg()['workflow']['case'])
        if post is not None:  # a deck carrying the posterior-mean permeability
            pr = np.load(paths.RUNS / "priors" / "prior.npz")
            a_flat = pr["actnum"]
            base = _member_deck(base, 0, perm.transpose(2, 1, 0).reshape(-1)[a_flat], pr["poro"][0][a_flat],
                                pr["faults"][0], run_dir("optimise/posterior_model"))
        fwd = NVRSForward(base, nvrs_bin=f"{paths.NVRS_BUILD_CUDA}/nvrs_cuda",
                          t_end=c["horizon_days"], gpus=cfg()["workflow"]["gpus"])
    x_fixed = None
    if target == "rates":
        prev = paths.RUNS / "optimise" / "result.json"
        src = Path(c.get("fixed_wells_from") or prev)
        if not src.exists():
            print(f"  optimising rates alone needs well locations: none in {src} (run target: locations first)")
            return 1
        from resopt.optim.wells import Plan, Well
        plan0 = Plan([Well(**w) for w in json.loads(src.read_text())["wells"]])
        x_fixed = encode(space, plan0)
        model += f", well locations from {log.short(src)}"
    space = SubSpace(space, target, x_fixed, float(c.get("fixed_rate", 4000.0)))
    names = {"both": "well locations and rates", "locations": "well locations", "rates": "injection rates"}
    log.table(["Setting", "Value"],
              [("Goal", "highest net present value (NPV)"), ("Search", f"{c['optimiser']}: {c['population']} plans a step, {c['generations']} steps"),
               ("New wells", f"{c['n_producers']} producers, {c['n_injectors']} injectors"),
               ("Searched", f"{names.get(target, target)} ({space.dim} variables)"), ("Matched model", model)]
              + (fwd.summary() if hasattr(fwd, "summary") else [("Forward model", {"proxy": "CRM proxy", "nvrs": "NVRS-CUDA"}.get(kind, kind))]))
    live = _Live(act, perm, c["optimiser"])

    def steps(name):  # the table of a global search
        return log.Progress(f"{name}: each row is one generation of {c['population']} plans", "Generation", "Best NPV, M$",
                            "Mean NPV, M$", c["generations"] + 1)

    def cb(h, plan):
        prog.add(h["gen"], h["best"], log.musd(h["mean"])[0])
        live.add(str(c["optimiser"]), h["gen"], h["best"], plan)
    def make_fwd(k):  # the chosen forward model on one permeability realisation (nx, ny, nz)
        # if kind == "perwell":  # one matched model: the same forward for every realisation
        if kind in ("perwell", "analytic", "label_free"):  # one matched model: the same forward for every realisation
            return fwd
        if kind == "proxy":
            return CRMProxy(k, act, t_end=c["horizon_days"], primary_rate=c.get("proxy_primary_rate", 1650.0))
        if kind == "surrogate":
            kn = k.transpose(2, 1, 0).reshape(-1)
            return lambda plan: sur(plan, t_end=c["horizon_days"], perm=kn)
        prf = paths.RUNS / "priors" / "prior.npz"
        if not prf.exists():
            return fwd
        pr = np.load(prf)
        af = pr["actnum"]
        d = _member_deck(paths.case_deck(cfg()['workflow']['case']), len(make_fwd.decks),
                         k.transpose(2, 1, 0).reshape(-1)[af], pr["poro"][0][af], pr["faults"][0],
                         run_dir("optimise/realisations"))
        make_fwd.decks.append(d)
        return NVRSForward(d, nvrs_bin=f"{paths.NVRS_BUILD_CUDA}/nvrs_cuda", t_end=c["horizon_days"],
                           gpus=cfg()["workflow"]["gpus"])
    make_fwd.decks = []
    opt = str(c["optimiser"])
    if opt == "EnOpt":
        return _enopt_stage(c, space, econ, perm, act, make_fwd=make_fwd, live=live)
    hybrid = opt in ("GA+EnOpt", "PSO+EnOpt")
    if hybrid:  # GA or PSO places the wells globally, EnOpt then tunes the rates robustly
        nw = len(cfg()["workflow"]["gpus"])
        prog = steps("Stage 1 of 2, " + ("genetic algorithm (GA)" if opt == "GA+EnOpt" else "particle swarm (PSO)"))
        if opt == "GA+EnOpt":
            def cb_ga(h, plan):
                prog.add(h["gen"], h["best"], log.musd(h["mean"])[0])
                live.add("GA", h["gen"], h["best"], plan)
            r0 = ga(space, fwd, econ, pop=c["population"], gens=c["generations"], workers=nw, callback=cb_ga)
        else:
            def cb_pso(h, plan):
                prog.add(h["gen"], h["best"], log.musd(h["mean"])[0])
                live.add("PSO", h.get("iter", h.get("gen", 0)), h["best"], plan)
            r0 = pso(space, fwd, econ, swarm=c["population"], iters=c["generations"], workers=nw, callback=cb_pso)
        prog.end()
        if space.rate_indices().size == 0:
            print(f"  no rates to tune (target: locations); the {opt.split('+')[0]} result stands")
        else:
            return _enopt_stage(c, space, econ, perm, act, x_fixed=r0.best_x, make_fwd=make_fwd, live=live)
        r = r0
    if opt not in ("GA", "PSO", "GA+EnOpt", "PSO+EnOpt"):
        print(f"  unknown optimiser {opt}: EnOpt, GA+EnOpt, PSO+EnOpt, GA or PSO")
        live.done(False)
        return 1
    if not hybrid:
        algo = ga if opt == "GA" else pso
        kw = {"pop": c["population"], "gens": c["generations"]} if algo is ga else {"swarm": c["population"], "iters": c["generations"]}
        prog = steps("Genetic algorithm (GA)" if algo is ga else "Particle swarm (PSO)")
        r = algo(space, fwd, econ, workers=len(cfg()["workflow"]["gpus"]), callback=cb, **kw)
        prog.end()
    out = run_dir("optimise")
    (out / "best_schedule.inc").write_text(r.best_plan.schedule(150, 450))
    (out / "result.json").write_text(json.dumps({
        "optimiser": c["optimiser"], "npv": r.best_npv, "info": r.best_info, "history": r.history,
        "wells": [w.__dict__ for w in r.best_plan.wells]}, indent=1))
    log.wells(r.best_plan.wells)
    log.table(["Result of the search", "Value"],
              [("Best NPV, M$", log.musd(r.best_npv)), ("Within the water limits", ("yes" if r.best_info["feasible"] else "no",)),
               ("Schedule", log.short(out / "best_schedule.inc"))])
    live.done()
    return 0


def _enopt_stage(c, space, econ, perm, act, x_fixed=None, make_fwd=None, live=None):
    """Robust EnOpt/StoSAG over realisations: the HM posterior if present, else the prior."""
    from resopt.optim.enopt import enopt
    from resopt.optim.forward import CRMProxy
    from resopt.optim.npv import npv
    from resopt.optim import log
    nx, ny, nz = act.shape
    reals = []
    for f in sorted((paths.RUNS / "hm").glob("posterior_*.npz")) + [paths.RUNS / "priors" / "prior.npz"]:
        if f.exists():
            z = np.load(f)
            key = "logperm" if "logperm" in z else "perm"
            A = z[key][: c.get("enopt_realisations", 10)]
            for row in A:
                full = np.zeros(nx * ny * nz)
                a_flat = act.transpose(2, 1, 0).reshape(-1)
                v = np.exp(row) if key == "logperm" else row
                if v.size == a_flat.sum():
                    full[a_flat] = v
                else:
                    full = v
                reals.append(full.reshape(nz, ny, nx).transpose(2, 1, 0))
            rocks = f"{len(reals)} rocks from {f.name}"
            break
    if not reals:
        rng = np.random.default_rng(0)
        reals = [perm * np.exp(0.4 * rng.standard_normal(perm.shape)) for _ in range(c.get("enopt_realisations", 10))]
        rocks = f"{len(reals)} log-normal changes of the base permeability"
    if make_fwd is None:
        make_fwd = lambda k: CRMProxy(k, act, t_end=c["horizon_days"], primary_rate=c.get("proxy_primary_rate", 1650.0))  # noqa: E731
    fwds = [make_fwd(k) for k in reals]
    if x_fixed is None:  # optimise every free variable of the (sub)space
        full = lambda u: u  # noqa: E731
        u0 = np.full(space.dim, 0.5)
    else:  # only the injection rates; locations stay where GA put them
        ri = space.rate_indices()

        def full(u):
            x = np.array(x_fixed, float)
            x[ri] = u
            return x
        u0 = np.asarray(x_fixed)[ri]
    obj = lambda u, j: npv(fwds[j](space.decode(full(u))), econ)[0]  # noqa: E731
    J0 = np.mean([obj(u0, j) for j in range(len(fwds))])
    one = all(f is fwds[0] for f in fwds)  # a forward on the matched model alone: every realisation is that model
    what = "the matched model" if one else rocks
    prog = log.Progress(f"{'Stage 2 of 2' if x_fixed is not None else 'Search'}, ensemble gradient (EnOpt) on {what}; "
                        f"start {J0 / 1e6:,.1f} M$", "Iteration", "NPV, M$" if one else "Mean NPV, M$", "Step size",
                        c["generations"] + 1)

    def cb(h, u):
        prog.add(h["iter"], h["J"], f"{h['step']:.3f}")
        if live is not None:
            live.add("EnOpt", h["iter"], h["J"], space.decode(full(u)))
    r = enopt(obj, u0, n_real=len(reals), N=c["population"], iters=c["generations"],
              workers=len(cfg()["workflow"]["gpus"]), callback=cb,
              # one forward for every realisation that takes a population at once: the perturbed plans go together
              ahead=(lambda U: fwds[0].many([space.decode(full(u)) for u in U]))
              if hasattr(fwds[0], "many") and all(f is fwds[0] for f in fwds) else None)
    prog.end()
    plan = space.decode(full(r.u))
    out = run_dir("optimise")
    (out / "best_schedule.inc").write_text(plan.schedule(150, 450))
    per_real = [npv(f(plan), econ)[0] for f in fwds]
    (out / "result.json").write_text(json.dumps({
        "optimiser": "EnOpt", "npv": r.J, "npv_per_realisation": per_real, "history": r.history,
        "info": npv(fwds[0](plan), econ)[1], "wells": [w.__dict__ for w in plan.wells]}, indent=1))
    log.wells(plan.wells)
    log.table(["Result of the search", "Value"], [("NPV, M$" if one else "Mean NPV, M$", log.musd(r.J))]
              + ([] if one else [(f"P{q} NPV, M$", log.musd(np.percentile(per_real, q))) for q in (10, 90)])
              + [("Schedule", log.short(out / "best_schedule.inc"))])
    if live is not None:
        live.done()
    return 0


def st_nvrs_hm(a):
    s = (sec("history_matching").get("nvrs_adjoint") or {})
    mode = s.get("mode", "twin")
    banner(f"nvrs-hm: history matching with NVRS adjoint gradients ({mode}; experimental)")
    deck = _run_deck()
    venv = f"source {paths.to_wsl(paths.ROOT / '.venv' / 'bin' / 'activate')} 2>/dev/null; "
    args = (f" --deck {deck} --nvrs-dir {paths.NVRS_BUILD_CUDA} --layers {s.get('layers', 22)}"
            f" --sigma {s.get('sigma', 5.0)} --truth-sd {s.get('truth_sd', 0.3)} --iters {s.get('iters', 15)}"
            f" --out {paths.to_wsl(run_dir('nvrs_hm'))}" + (f" --dtseq {s['dtseq']}" if s.get("dtseq") else ""))
    return sh(f"{venv}source scripts/nvrs_env.sh; python -m resopt.hm.nvrs_adjoint {mode}{args}", cwd=paths.ROOT)


def _sim_keywords(s: dict) -> str:
    """Deck keywords for the `simulation:` section (LINSOLVER is added per backend)."""
    ml = paths.RUNS / "ml"
    kw = [f"MIXED {int(s.get('mixed', 1))}", f"EMULATE {int(s.get('emulate', 1))}",
          f"NEWTONTOL {s.get('newton_tol', 1e-3)}", f"LINTOL {s.get('lin_tol', 1e-4)}",
          f"LINFORCINGMAX {s.get('lin_forcing_max', 1e-2)}",
          f"ONLINEDT {1 if yes(s.get('online_dt', 'Yes')) else 0}"]
    if yes(s.get("online_prior", "Yes")):
        kw += ["ONLINEPRIOR 1", f"ONLINEPRIORCOOLDOWN {int(s.get('online_prior_cooldown', 3))}",
               f"ONLINEPRIORFORGET {s.get('online_prior_forget', 0.9)}",
               f"ONLINEPRIORMAXDP {s.get('online_prior_max_dp', 300.0)}"]
    else:
        kw += ["ONLINEPRIOR 0"]
    if str(s.get("jacobian", "ANALYTIC")).upper() == "TENSORCORE":
        kw += ["JACOBIAN TENSORCORE", f"TCPRECISION {s.get('tc_precision', 'TF32')}"]
    if yes(s.get("ml_timestep", "No")):
        kw += [f"DTSEQFILE {paths.to_wsl(ml / 'dt_predicted.txt')}",
               f"DTSEQFALLBACK {int(s.get('ml_timestep_fallback', 4))}"]
    if yes(s.get("ml_prior_file", "No")):
        kw += [f"PRESSUREPRIOR {paths.to_wsl(ml / 'pressure_prior.bin')}"]
    if yes(s.get("adjoint", "No")):
        kw += ["ADJOINT 1"]
    kw += [ln for ln in str(s.get("extra_keywords") or "").splitlines() if ln.strip()]
    return "\\n".join(kw)


def _deck_simulate(a):
    s, w, sim = sec("simulation"), dict(sec("workflow")), sec("simulate")
    if sim:  # the simulate section's answers: which deck, one GPU or several
        w["case"] = Path(str(sim.get("deck", w.get("case", "NORNE")))).stem
        w["ranks"] = int(sim.get("n_gpus", 2)) if yes(sim.get("multi_gpu", "No")) else 1
    binary = str(s.get("binary", "nvrs_cuda"))
    if str(s.get("jacobian", "")).upper() == "TENSORCORE" and binary == "nvrs_cuda":
        binary = "nvrs_cuda_tc"
    ns = argparse.Namespace(deck=str(paths.case_deck(w.get('case', 'NORNE'))),
                            backends=str(s.get("linsolver", "AMGX")).lower(), gpu=(w.get("gpus") or [0])[0],
                            extra=_sim_keywords(s), binary=binary, ranks_sim=int(w.get("ranks", 1)),
                            autoplot=yes(s.get("autoplot", "Yes")))
    return st_nvrs(ns)


def _deck_surrogate(a):
    s = sec("surrogate")
    a.ranks = int(s.get("ranks", 1))
    steps = [("label_data", st_sur_data), ("train", st_sur_train), ("ccr_and_inference", st_sur_infer),
             ("history_match", st_sur_hm)]
    for key, fn in steps:
        if yes(s.get(key, "Yes")):
            rc = fn(a)
            if rc:
                return rc
    return 0


def _deck_ar(a):
    a.ranks = int(sec("ar_surrogate").get("ranks", 1))
    return st_ar(a)


def _deck_forward(a):
    a.limit = int(sec("forward").get("limit", a.limit) or 0)
    return st_forward(a)


def _need_build(a):
    if paths.nvrs_binary() and yes(sec("run").get("skip_build_if_present", "Yes")):
        return 0
    return st_build(a)


DECK_TASKS = [("build", _need_build), ("simulate", _deck_simulate), ("regression", lambda a: st_regression(a)),
              ("solver_comparison", lambda a: st_solvers(a)), ("priors", lambda a: st_priors(a)),
              ("forward", _deck_forward), ("dataset", lambda a: st_dataset(a)),
              ("train_dt", lambda a: st_train_dt(a)), ("train_prior", lambda a: st_train_prior(a)),
              ("ml_check", lambda a: st_ml_check(a)), ("surrogate", _deck_surrogate), ("ar_surrogate", _deck_ar),
              ("history_matching", lambda a: st_hm(a)), ("nvrs_adjoint_hm", lambda a: st_nvrs_hm(a)),
              ("optimise", lambda a: st_optimise(a)), ("report", lambda a: st_report(a))]

def _mode_tasks(mode: str):
    """The task list a mode implies (the answers in the deck decide the forward models)."""
    hm_f = str(sec("history_matching").get("forward", "nvrs")).lower()
    op_f = str(sec("optimisation").get("forward", "nvrs")).lower()
    if mode == "simulate":
        return [("build", _need_build), ("simulate", _deck_simulate), ("report", st_report)]
    if mode == "history_match":
        t = [("build", _need_build), ("priors", st_priors)]
        if hm_f == "nvrs":
            t.append(("forward", _deck_forward))
        return t + [("history_matching", st_hm), ("report", st_report)]
    if mode == "optimise":
        return [("build", _need_build), ("optimise", st_optimise), ("report", st_report)]
    if mode == "full_characterisation":
        t = [("build", _need_build), ("priors", st_priors), ("forward", _deck_forward)]
        if yes(sec("full_characterisation").get("learn_solver_aids", "Yes")):
            t += [("train_dt", st_train_dt), ("train_prior", st_train_prior)]
        t += [("history_matching", st_hm)]
        if yes(sec("full_characterisation").get("optimise_after_hm", "Yes")):
            t += [("optimise", st_optimise)]
        return t + [("report", st_report)]
    run = sec("run")
    return [(k, f) for k, f in DECK_TASKS if yes(run.get(k, "No"))]


def _apply_full_answers():
    """full_characterisation's own answers override the HM and optimisation sections for this run."""
    f = sec("full_characterisation")
    over = {}
    if f.get("history_match_forward"):
        over.setdefault("history_matching", {})["forward"] = f["history_match_forward"]
    if f.get("optimise_forward"):
        over.setdefault("optimisation", {})["forward"] = f["optimise_forward"]
    if f.get("optimise_target"):
        over.setdefault("optimisation", {})["target"] = f["optimise_target"]
    return over


_OVERRIDES: dict = {}
_cfg_file = cfg


def cfg() -> dict:  # noqa: F811 -- the deck, with run-time answers (full_characterisation) applied
    c = _cfg_file()
    for s, kv in _OVERRIDES.items():
        c.setdefault(s, {}).update(kv)
    bd = (c.get("optimisation") or {}).get("base_deck")
    if bd and not Path(bd).is_absolute():  # given from the nvrs_cuda_resopt folder
        c["optimisation"]["base_deck"] = str(Path(__file__).resolve().parents[1] / bd)
    return c


def st_deck(a):
    run, w = sec("run"), sec("workflow")
    mode = str(cfg().get("mode", "custom"))
    if mode == "full_characterisation":
        _OVERRIDES.update(_apply_full_answers())
    todo = _mode_tasks(mode)
    if len(todo) != 1:  # one task prints its own heading
        print(f"  mode: {mode}")
        banner(f"deck {Path(CONFIG[0]).name}: " + (", ".join(k for k, _ in todo) or "nothing switched on in run:"))
    a.case = w.get("case", a.case)
    failed = []
    for k, f in todo:
        if len(todo) != 1:
            print(f"\n\033[1;32m== {k} ==\033[0m", flush=True)
        rc = f(a) or 0
        if rc:
            failed.append(k)
            print(f"\033[1;31mtask {k} failed (rc={rc})\033[0m")
            if yes(w.get("stop_on_error", "Yes")):
                return rc
    if failed:
        print(f"  failed: {', '.join(failed)}")
    return 1 if failed else 0


def st_report(a):
    banner("report")
    from resopt.report import build_report
    p = build_report()
    print(f"  {p}")
    return 0


FUNCS = {s: globals()[f"st_{s.replace('-', '_')}"] for s in STAGES}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="resopt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES + ["all", "list"])
    ap.add_argument("--case", default="NORNE")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--deck", default=str(paths.DECKS / "NORNE.DATA"))
    ap.add_argument("--backends", default="amgx")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--extra", default="")
    ap.add_argument("--no-opm", action="store_true")
    ap.add_argument("--compare", action="store_true", help="nvrs: also run OPM Flow and write compare_<CASE>.html")
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="forward: first N members only")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--config", default=str(paths.RESOPT_CONFIG), help="resopt deck (YAML)")
    a = ap.parse_args(argv)
    CONFIG[0] = Path(a.config)
    if a.stage == "list":
        print(__doc__)
        return 0
    order = ALL_ORDER if a.stage == "all" else [a.stage]
    t0 = time.time()
    for s in order:
        rc = FUNCS[s](a) or 0
        if rc:
            print(f"\n\033[1;31mstage {s} failed (rc={rc}); stopping\033[0m")
            return rc
    print(f"\n\033[1;32mdone in {time.time() - t0:.0f} s\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
