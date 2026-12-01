"""The whole reservoir-characterisation workflow as named stages.

    python -m resopt.pipeline <stage> [options]
    python -m resopt.pipeline all            # check -> ... -> report, stopping at the first failure
    python -m resopt.pipeline list           # what each stage does and whether it can run here

Replaces norne/src/well_modeling.sh: the same sequence, one entry point, each stage
idempotent (it skips work whose outputs are newer than its inputs unless --force)
and every stage callable from the app with the same arguments.

Stage         What it does                                            Needs
-----------   -----------------------------------------------------   ------------------
check         GPUs, WSL, binaries, Python packages                     -
build         HYPRE, AmgX, Ginkgo, OPM Flow, nvrs_cuda(+_tc,_fp64)     WSL / Linux + CUDA
regression    Norne, AmgX: mixed vs FP64 vs Tensor Core (table)        build
solvers       Norne: AmgX vs HYPRE vs Ginkgo, one GPU, no OPM          build
nvrs          one deck on one GPU with chosen backends                 build
priors        prior realisations (two-point or multiple-point)         -
forward       NVRS on every prior member, spread over the GPUs          build, priors
dataset       pack runs into training tensors (states, rates, dt)      forward
train-dt      timestep model -> DTSEQFILE                              forward
train-prior   pressure-prior model -> PRESSUREPRIOR file                forward
ml-check      run the case with/without dt + prior, compare cost        build, train-*
surrogate     train the Norne autoregressive FNO/PINO (norne/train.py)  dataset
hm            history matching: aREKI | ESMDA | DDPM-DSI                forward (or surrogate)
optimise      well placement + rates: GA | PSO, NPV                     - (proxy) / build
report        collect tables and figures into runs/report.html          any
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from resopt import paths

STAGES = ["check", "build", "regression", "solvers", "nvrs", "priors", "forward", "dataset",
          "train-dt", "train-prior", "ml-check", "surrogate", "hm", "optimise", "report"]
ALL_ORDER = ["check", "build", "regression", "solvers", "priors", "forward", "dataset", "train-dt",
             "train-prior", "ml-check", "hm", "optimise", "report"]


def banner(s):
    print(f"\n\033[1;32m=== {s} ===\033[0m", flush=True)


def cfg() -> dict:
    from ruamel.yaml import YAML
    return YAML(typ="safe").load(paths.RESOPT_CONFIG.read_text())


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
    banner("build: HYPRE, AmgX, Ginkgo, OPM Flow, nvrs_cuda (+tc, +fp64) in the patched Linux copy")
    env = {"FORCE": "1"} if a.force else None
    return sh("bash scripts/build_nvrs.sh", cwd=paths.ROOT, env=env)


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


def _nvrs_cmd(deck: Path, gpu: int, binary="nvrs_cuda") -> str:
    exe = f"{paths.NVRS_BUILD_CUDA}/{binary}"
    env = ""
    for e in ("full_reservoir_simulator/Mixed_precision/hypre_env.sh",
              "full_reservoir_simulator/amgx-install/amgx_env.sh",
              "full_reservoir_simulator/ginkgo-install/ginkgo_env.sh"):
        f = f"{paths.NVRS_BUILD}/{e}"
        env += f"[ -f {f} ] && source {f} >/dev/null 2>&1; "
    return f"{env}CUDA_VISIBLE_DEVICES={gpu} mpirun -n 1 {exe} {paths.to_wsl(deck)}"


def st_nvrs(a):
    banner(f"nvrs: {Path(a.deck).name}, backends {a.backends}, GPU {a.gpu}")
    rc = 0
    for be in a.backends.split(","):
        out = run_dir(f"nvrs/{Path(a.deck).stem}_{be}")
        deck = out / "CASE.DATA"
        text = Path(a.deck).read_text(errors="replace")
        deck.write_text(text + f"\nOUTDIR {paths.to_wsl(out / 'OUTPUT')}\nLINSOLVER {be.upper()}\n"
                        + (a.extra.replace("\\n", "\n") + "\n" if a.extra else ""))
        for f in Path(a.deck).parent.iterdir():  # INCLUDE files
            if f.is_file() and f.suffix.upper() != ".DATA" and not (out / f.name).exists():
                shutil.copy2(f, out / f.name)
        rc |= sh(_nvrs_cmd(deck, a.gpu) + f" 2>&1 | tee {paths.to_wsl(out / 'nvrs.log')}", cwd=out)
    return rc


def st_priors(a):
    c = cfg()["priors"]
    banner(f"priors: {c['prior_method']}, {c['ensemble_size']} realisations")
    from resopt.hm import priors
    nx, ny, nz = 46, 112, 22
    act = _norne_array("ACTNUM_0704.prop", nx * ny * nz).astype(bool)
    poro0 = _norne_array("porosity.dat", nx * ny * nz)
    logk0 = np.log(np.maximum(_norne_array("permx.dat", nx * ny * nz), 1e-3))
    if c["prior_method"] == "two-point":
        perm, poro, flt = priors.two_point_ensemble((nx, ny, nz), act, poro0, logk0, c["ensemble_size"],
                                                    rho=c["poro_perm_corr"], range_cells=c["range_cells"],
                                                    seed=c["seed"])
    elif c["prior_method"] == "mpslib":
        ti = priors.channel_training_image(160, 160, seed=c["seed"])
        perm, poro, _ = priors.mpslib_ensemble((nx, ny, nz), act, ti, c["ensemble_size"],
                                               {0: (np.log(50), 0.5, 0.12, 0.03), 1: (np.log(800), 0.6, 0.27, 0.03)},
                                               method=c.get("mpslib_method", "mps_snesim_tree"), seed=c["seed"])
        flt = np.full((c["ensemble_size"], 53), 0.6)
    else:
        ti = priors.channel_training_image(160, 160, seed=c["seed"])
        perm, poro, _ = priors.mps_ensemble((nx, ny, nz), act, ti, c["ensemble_size"],
                                            {0: (np.log(50), 0.5, 0.12, 0.03), 1: (np.log(800), 0.6, 0.27, 0.03)},
                                            seed=c["seed"], n_neigh=c["ds_neighbours"],
                                            threshold=c["ds_threshold"], max_frac=c["ds_scan_fraction"])
        flt = np.full((c["ensemble_size"], 53), 0.6)
    out = run_dir("priors")
    np.savez_compressed(out / "prior.npz", perm=perm.astype(np.float32), poro=poro.astype(np.float32),
                        faults=flt.astype(np.float32), actnum=act)
    print(f"  wrote {out / 'prior.npz'}: perm {perm.shape}, poro {poro.shape}, faults {flt.shape}")
    return 0


def _norne_array(name, n):
    """Read a Norne property file (ECLIPSE keyword data, possibly with n*v repeats)."""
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


def _member_deck(base: Path, k: int, perm, poro, flt, out: Path) -> Path:
    """Copy the base Norne deck and override PERMX/Y/Z, PORO and MULTFLT for member k."""
    d = out / f"M{k:04d}"
    d.mkdir(parents=True, exist_ok=True)

    def arr(kw, v):
        body = "\n".join(" ".join(f"{x:.6g}" for x in v[i:i + 8]) for i in range(0, len(v), 8))
        return f"{kw}\n{body}\n/\n"

    (d / "MEMBER.INC").write_text(arr("PERMX", perm) + arr("PERMY", perm) + arr("PERMZ", 0.1 * perm)
                                  + arr("PORO", poro))
    txt = base.read_text(errors="replace")
    txt = txt.replace("\nEDIT", "\nINCLUDE\n 'MEMBER.INC' /\n\nEDIT", 1)
    (d / "CASE.DATA").write_text(txt + f"\nOUTDIR {paths.to_wsl(d / 'OUTPUT')}\n")
    return d / "CASE.DATA"


def st_forward(a):
    c = cfg()
    gpus = c["workflow"]["gpus"]
    banner(f"forward: NVRS-CUDA on every prior member, GPUs {gpus}")
    pr = np.load(paths.RUNS / "priors" / "prior.npz")
    base = paths.NVRS_DECKS / f"{c['workflow']['case']}.DATA"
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
    deck = paths.NVRS_DECKS / f"{cfg()['workflow']['case']}.DATA"
    if not deck.exists():
        deck = next((paths.NORNE / "simulator_data").glob("FULLNORNE.DATA"))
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
    case = paths.NVRS_DECKS / f"{cfg()['workflow']['case']}.DATA"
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


def st_surrogate(a):
    banner("surrogate: Norne autoregressive FNO/PINO (norne/src/train.py)")
    return sh(f"torchrun --nproc_per_node {a.ranks} --nnodes 1 --standalone train.py", cwd=paths.NORNE / "src")


def st_hm(a):
    c = cfg()["history_matching"]
    banner(f"hm: {c['assimilation']}")
    from resopt.hm.ensemble import history_match
    ds = sorted((paths.RUNS / "forward").glob("M*/OUTPUT"))
    pr = np.load(paths.RUNS / "priors" / "prior.npz")
    from resopt.optim.forward import read_rsm_profile
    from resopt.optim.wells import Plan
    D, keep = [], []
    for k, r in enumerate(ds):
        rsm = next(r.rglob("*.RSM"), None)
        if rsm is None:
            continue
        p = read_rsm_profile(rsm, Plan([]))
        D.append(np.concatenate([p.qo, p.qwp, p.qg]))
        keep.append(k)
    if len(D) < 10:
        print("  need >= 10 simulated members in runs/forward")
        return 1
    D = np.array(D)
    act = pr["actnum"]
    M = np.log(pr["perm"][keep][:, act])
    d_true = D[0]  # member 0 plays the truth in this synthetic study (replace with field history)
    Cd = (c["noise_percent"] / 100 * np.maximum(np.abs(d_true), 1.0)) ** 2
    out = run_dir("hm")
    if c["assimilation"] == "DDPM-DSI":
        from resopt.hm.ddpm_dsi import DDPMConfig, DDPMDSI
        m = DDPMDSI(DDPMConfig(rank=c["ddpm_rank"], T=c["ddpm_steps"], epochs=c["ddpm_epochs"],
                               guidance=c["ddpm_guidance"])).fit(M[1:], D[1:], log_every=500)
        post = m.sample(d_true, n=100, Cd_diag=Cd)
        np.savez_compressed(out / "posterior_ddpm_dsi.npz", logperm=post.astype(np.float32))
        print(f"  DDPM-DSI: PCA energy {m.energy:.3f}; 100 posterior samples written; "
              f"posterior log-perm sd {post.std(0).mean():.3f} vs prior {M.std(0).mean():.3f}")
        return 0
    # Ensemble methods: every iteration simulates the updated ensemble with NVRS on all GPUs.
    gpus = cfg()["workflow"]["gpus"]
    base = paths.NVRS_DECKS / f"{cfg()['workflow']['case']}.DATA"
    poro = pr["poro"][keep][:, act]
    flt = pr["faults"][keep]
    it_box = {"i": 0}

    def forward(Mlog):
        it_dir = run_dir(f"hm/iter{it_box['i']:02d}")
        it_box["i"] += 1
        from concurrent.futures import ThreadPoolExecutor

        def one(k):
            deck = _member_deck(base, k, np.exp(Mlog[k]), poro[k], flt[k], it_dir)
            subprocess.run(paths.shell(f"cd {paths.to_wsl(deck.parent)} && " + _nvrs_cmd(deck, gpus[k % len(gpus)])
                                       + f" > {paths.to_wsl(deck.parent / 'nvrs.log')} 2>&1"))
            rsm = next((deck.parent / "OUTPUT").rglob("*.RSM"), None)
            if rsm is None:  # a failed member keeps its previous prediction
                return None
            p = read_rsm_profile(rsm, Plan([]))
            return np.concatenate([p.qo, p.qwp, p.qg])

        with ThreadPoolExecutor(len(gpus)) as ex:
            G = list(ex.map(one, range(len(Mlog))))
        ok = [g for g in G if g is not None]
        fill = np.mean(ok, 0) if ok else np.zeros_like(d_true)
        print(f"  simulated {len(ok)}/{len(G)} members", flush=True)
        return np.array([g if g is not None else fill for g in G])

    lo, hi = np.log(1.0), np.log(20000.0)  # permeability bounds, mD (Norne minn/maxx)
    res = history_match(M[1:], forward, d_true, Cd, method=c["assimilation"], n_assim=c["n_assim"],
                        max_iter=c["max_iter"], bounds=(np.full(M.shape[1], lo), np.full(M.shape[1], hi)),
                        callback=lambda i, msg, *_: print("  " + msg, flush=True))
    np.savez_compressed(out / f"posterior_{c['assimilation']}.npz", logperm=res.ensembles[-1].astype(np.float32),
                        misfit_mean=res.misfit_mean, alphas=res.alphas)
    print(f"  misfit {res.misfit_mean[0]:.4g} -> {res.misfit_mean[-1]:.4g} over {len(res.alphas)} updates")
    return 0


def st_optimise(a):
    c = cfg()["optimisation"]
    banner(f"optimise: {c['optimiser']}, {c['n_producers']} producers + {c['n_injectors']} injectors, NPV")
    from resopt.optim.forward import CRMProxy, NVRSForward
    from resopt.optim.npv import Economics
    from resopt.optim.wells import Space, ga, pso
    nx, ny, nz = 46, 112, 22
    act = _norne_array("ACTNUM_0704.prop", nx * ny * nz).reshape(nz, ny, nx).transpose(2, 1, 0).astype(bool)
    perm = _norne_array("permx.dat", nx * ny * nz).reshape(nz, ny, nx).transpose(2, 1, 0)
    space = Space(act, c["n_producers"], c["n_injectors"], c["rate_min"], c["rate_max"])
    econ = Economics(oil_price=c["oil_price"], gas_price=c["gas_price"], water_prod_cost=c["water_prod_cost"],
                     water_inj_cost=c["water_inj_cost"], discount_rate=c["discount_rate"],
                     water_treatment_capacity=c["water_treatment_capacity"],
                     injection_capacity=c["injection_capacity"], capex_producer=c["capex_producer"],
                     capex_injector=c["capex_injector"], penalty_water=c.get("penalty", 1300.0),
                     penalty_inj=c.get("penalty", 1300.0))
    if yes(c["use_proxy"]):
        fwd = CRMProxy(perm, act, t_end=c["horizon_days"], primary_rate=c.get("proxy_primary_rate", 1650.0))
    else:
        fwd = NVRSForward(paths.NVRS_DECKS / "NORNE.DATA", nvrs_bin=paths.to_wsl(paths.NVRS_CUDA / "nvrs_cuda"),
                          t_end=c["horizon_days"], gpus=cfg()["workflow"]["gpus"])
    cb = lambda h, plan: print(f"  gen {h['gen']:3d}  best NPV {h['best'] / 1e6:10.1f} M$   mean {h['mean'] / 1e6:10.1f} M$", flush=True)  # noqa: E731
    if c["optimiser"] == "EnOpt":
        return _enopt_stage(c, space, econ, perm, act)
    if c["optimiser"] == "GA+EnOpt":  # GA places the wells, EnOpt then tunes the rates robustly
        r0 = ga(space, fwd, econ, pop=c["population"], gens=c["generations"], workers=len(cfg()["workflow"]["gpus"]),
                callback=lambda h, plan: print(f"  [GA] gen {h['gen']:3d}  best NPV {h['best'] / 1e6:10.1f} M$", flush=True))
        return _enopt_stage(c, space, econ, perm, act, x_fixed=r0.best_x)
    algo = ga if c["optimiser"] == "GA" else pso
    kw = {"pop": c["population"], "gens": c["generations"]} if algo is ga else {"swarm": c["population"], "iters": c["generations"]}
    r = algo(space, fwd, econ, workers=len(cfg()["workflow"]["gpus"]), callback=cb, **kw)
    out = run_dir("optimise")
    (out / "best_schedule.inc").write_text(r.best_plan.schedule(150, 450))
    (out / "result.json").write_text(json.dumps({
        "optimiser": c["optimiser"], "npv": r.best_npv, "info": r.best_info, "history": r.history,
        "wells": [w.__dict__ for w in r.best_plan.wells]}, indent=1))
    print(f"\n  best NPV {r.best_npv / 1e6:.1f} M$  feasible={r.best_info['feasible']}")
    for w in r.best_plan.wells:
        print(f"    {w.name:4s} {w.kind:4s} i={w.i:3d} j={w.j:3d} k={w.k1}-{w.k2}" + (f"  rate={w.rate:.0f}" if w.kind == "INJ" else ""))
    print(f"  schedule written to {out / 'best_schedule.inc'}")
    return 0


def _enopt_stage(c, space, econ, perm, act, x_fixed=None):
    """Robust EnOpt/StoSAG over realisations: the HM posterior if present, else the prior."""
    from resopt.optim.enopt import enopt
    from resopt.optim.forward import CRMProxy
    from resopt.optim.npv import npv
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
            print(f"  realisations: {len(reals)} from {f.name}")
            break
    if not reals:
        rng = np.random.default_rng(0)
        reals = [perm * np.exp(0.4 * rng.standard_normal(perm.shape)) for _ in range(c.get("enopt_realisations", 10))]
        print(f"  realisations: {len(reals)} log-normal perturbations of the base permeability (no prior/posterior found)")
    fwds = [CRMProxy(k, act, t_end=c["horizon_days"], primary_rate=c.get("proxy_primary_rate", 1650.0)) for k in reals]
    if x_fixed is None:  # optimise everything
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
    print(f"  starting E[NPV] {J0 / 1e6:.1f} M$ over {len(fwds)} realisations", flush=True)
    cb = lambda h, u: print(f"  [EnOpt] iter {h['iter']:3d}  E[NPV] {h['J'] / 1e6:10.1f} M$  step {h['step']:.3f}", flush=True)  # noqa: E731
    r = enopt(obj, u0, n_real=len(reals), N=c["population"], iters=c["generations"],
              workers=len(cfg()["workflow"]["gpus"]), callback=cb)
    plan = space.decode(full(r.u))
    out = run_dir("optimise")
    (out / "best_schedule.inc").write_text(plan.schedule(150, 450))
    per_real = [npv(f(plan), econ)[0] for f in fwds]
    (out / "result.json").write_text(json.dumps({
        "optimiser": "EnOpt", "npv": r.J, "npv_per_realisation": per_real, "history": r.history,
        "info": npv(fwds[0](plan), econ)[1], "wells": [w.__dict__ for w in plan.wells]}, indent=1))
    print(f"\n  E[NPV] {r.J / 1e6:.1f} M$  (P10 {np.percentile(per_real, 10) / 1e6:.1f}, P90 {np.percentile(per_real, 90) / 1e6:.1f} M$ over {len(reals)} realisations)")
    for w in plan.wells:
        print(f"    {w.name:4s} {w.kind:4s} i={w.i:3d} j={w.j:3d} k={w.k1}-{w.k2}" + (f"  rate={w.rate:.0f}" if w.kind == "INJ" else ""))
    return 0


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
    ap.add_argument("--deck", default=str(paths.NVRS_DECKS / "NORNE.DATA"))
    ap.add_argument("--backends", default="amgx")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--extra", default="")
    ap.add_argument("--no-opm", action="store_true")
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="forward: first N members only")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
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
