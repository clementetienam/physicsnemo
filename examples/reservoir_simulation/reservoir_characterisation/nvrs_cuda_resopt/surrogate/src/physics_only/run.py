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
"""Training on the equations alone: the steps, with the settings of `custom.physics_only` in conf/DECK_CONFIG.yaml.

    python physics_only/run.py rocks       # rock models -> the simulator's own cells, connections and schedule (no simulation)
    python physics_only/run.py train       # the stages of the yaml in order; run it again to continue a paused training
    python physics_only/run.py forecast    # test rocks: states, rates of every well, one HTML page
    python physics_only/run.py all

train.py and inference.py call it when `custom.training_mode` is "physics".
"""
import argparse
import gzip
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
SURROGATE = HERE.parents[1]
CUDA_SRC = SURROGATE.parent / "simulator/full_reservoir_simulator/GPU_reservoir_simulator/cuda"

# settings of the loss, the same in both stages (tolerances and weights from cell to compartment)
LOSS = dict(RB="3", CLEAN="1", WF="30", SF=".1", LAG="1", NIT="2", JB="1,2", JH="1", WJ="15", SJ=".3", WLEV="5,3,1,1,15,15",
            SP=".005,.005,.01,.02,.3,.3", SSL=".005,.005,.003,.002,.001,.0003", WNW="1", SSAT=".005", SKI="0")
FIRST_YEAR = dict(G0="24", HZ="24", INNER="2", PCT=".2", LRSK="1e-2")
FULL = dict(HZ="247", GROW=".35", INNER="1", PCT=".1", LRSK="1e-3")
# how water, oil and gas are balanced in every closed part of the field after a step
BALANCE = {"water_gas": dict(), "volume": dict(VS="1000000", FIX="4", FIT="1"), "room": dict(VS="1000000", FIX="5", FIT="1")}


def members(text):
    """ "0-3,7" -> [0, 1, 2, 3, 7]"""
    out = []
    for part in str(text).split(","):
        if part.strip():
            a, *b = part.split("-")
            out += range(int(a), int(b[0] if b else a) + 1)
    return out


names = lambda ids: ",".join(f"m{i:03d}" for i in ids)  # noqa: E731


def ensemble(cfg):
    """Permeability, porosity and fault multipliers, one column per rock.  The prior of the workflow if it was drawn
    already (surrogate/data/static.pkl.gz), otherwise the 100 rocks that come with the deck.  No simulator output."""
    f = SURROGATE / "data" / "static.pkl.gz"
    if f.is_file() and f.stat().st_size > 0:
        s = pickle.load(gzip.open(f, "rb"))
        return [np.asarray(s[k], float) for k in ("ensemble", "ensemblep", "ensemblefault")], str(f)
    d = Path(cfg["deck_dir"])
    return [np.loadtxt(d / n) for n in ("sgsim.out", "sgsimporo.out", "faultensemble.dat")], str(d / "sgsim.out")


def exporter(work):
    """The simulator's own grid and schedule reader as a small program (plain C++, no GPU)."""
    exe, src = work / "export_model", CUDA_SRC / "tools/export_model.cpp"
    if not exe.is_file() or exe.stat().st_mtime < src.stat().st_mtime:
        print("  compiling", src.name, flush=True)
        subprocess.run(["g++", "-O2", "-std=c++17", f"-I{CUDA_SRC / 'include'}", str(src), str(CUDA_SRC / "src/cpgrid.cpp"),
                        str(CUDA_SRC / "src/schedule.cpp"), "-o", str(exe)], check=True)
    return exe


def make_rocks(cfg, work, ids):
    """One folder per rock: the deck with its permeability, porosity and fault multipliers, and the exported cells,
    connections, wells and schedule."""
    todo = [i for i in ids if not (work / f"rocks/m{i:03d}/r_sched.f64").is_file()]
    if not todo:
        return
    (perm, poro, fault), origin = ensemble(cfg)
    if max(todo) >= perm.shape[1]:
        sys.exit(f"rock {max(todo)} asked for, but {origin} holds {perm.shape[1]} rocks (numbered from 0)")
    deck, exe = Path(cfg["deck_dir"]), exporter(work)
    lines = (deck / cfg["fault_file"]).read_text().split("\n")

    def is_fault(s):
        try:
            return len(s) == 3 and s[2] == "/" and float(s[1]) >= 0
        except ValueError:
            return False

    def one(i):
        d = work / f"rocks/m{i:03d}"
        d.mkdir(parents=True, exist_ok=True)
        own = {"permx.dat": ("PERMX", perm[:, i]), "porosity.dat": ("PORO", poro[:, i])}
        for f in deck.iterdir():
            if f.suffix.lower() in (".prop", ".inc", ".grdecl", ".sch", ".dat", ".data") and f.name not in (*own, cfg["fault_file"]) \
                    and not os.path.lexists(d / f.name):
                os.symlink(f.resolve(), d / f.name)
        for f, (key, v) in own.items():
            (d / f).write_text(key + "\n" + "\n".join("%.9g" % x for x in v) + "\n/\n")
        k, out = 0, []
        for line in lines:
            s = line.split()
            if is_fault(s):
                s[1] = repr(float(fault[k, i]))
                k += 1
                line = " ".join(s)
            out.append(line)
        if k != fault.shape[0]:
            raise RuntimeError(f"{cfg['fault_file']} lists {k} faults, the rocks have {fault.shape[0]}")
        (d / cfg["fault_file"]).write_text("\n".join(out))
        r = subprocess.run([str(exe), str(d / cfg["deck"]), str(d / "r"), "s"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"rock {i}: {(r.stderr or r.stdout)[-400:]}")

    print(f"  {len(todo)} rocks from {origin}", flush=True)
    with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as ex:
        list(ex.map(one, todo))


def call(script, env, *args):
    e = {**os.environ, **{k: str(v) for k, v in env.items()}}
    e.pop("LOCAL_RANK", None)
    e["PYTHONPATH"] = os.pathsep.join(q for q in (str(SURROGATE.parent), e.get("PYTHONPATH")) if q)  # the resopt package
    return subprocess.run([sys.executable, str(HERE / script), *map(str, args)], env=e, cwd=HERE).returncode


def finished(folder):
    return (folder / "finished").is_file()


def train(cfg, base, work):
    """The stages of the yaml in order.  Each starts from the weights of the one before; a finished stage is skipped."""
    out, before = work / "checkpoints", None
    check = names(members(cfg.get("check_rocks") or ""))
    for name, st in cfg["stages"].items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        year = int(st["start_steps"]) <= 24
        env = {**(FIRST_YEAR if year else FULL), **BALANCE[st["balance"]], "ROCKS": names(members(st["rocks"])), "EP": st["epochs"],
               "STOP": st.get("stop_after") or st["epochs"], "LR": st["learning_rate"], "G0": st["start_steps"]}
        if before:
            env["INIT"] = before
        before = d / "last.pth"
        if finished(d):
            print(f"== {name}: finished before, skipped", flush=True)
            continue
        print(f"== {name}: {len(members(st['rocks']))} rocks, {env['STOP']} epochs", flush=True)
        hours = float(os.environ.get("NORNE_WALL_H", 0) or 0)
        if call("train_equations.py", {**base, **LOSS, **env, "BS": cfg["batch"], "VAL": check, "EVAL": 1, "CKO": 1,
                                       **({"LIM_H": hours} if hours > 0 else {})}, d):
            sys.exit(f"{name} stopped with an error, see the lines above")
        if not finished(d):
            print(f"stopped at the wall-clock limit during {name}: run the same command again to go on", flush=True)
            return False
    return True


def forecast(cfg, base, work, networks=True):
    """States and well rates of the test rocks, and the page."""
    ids, out = members(cfg["test_rocks"]), work / "forecast"
    ck = Path(cfg["weights"]) if cfg.get("weights") else work / "checkpoints" / list(cfg["stages"])[-1] / "last.pth"
    if networks and not ck.is_file():
        sys.exit(f"no trained networks in {ck}: run the training first")
    lib = HERE / "libkernels.so"
    if not lib.is_file() or lib.stat().st_mtime < (HERE / "kernels.cu").stat().st_mtime:
        nvcc = os.environ.get("NVCC") or "nvcc"
        subprocess.run([nvcc, "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC", str(HERE / "kernels.cu"), "-o", str(lib)], check=True)
    n = int(cfg["forecast_batch"])
    groups = "/".join(names(ids[i:i + n]) for i in range(0, len(ids), n))
    if call("forecast_equations.py", {**base, **LOSS, "VS": 1000000, "FIX": 5, "FIT": 2, "INNER": 1, "HZ": 247, "CK": ck, "OUT": out, "GROUPS_": groups,
                                      "NONET": int(not networks)}, out):
        sys.exit("the forecast failed")
    if call("report.py", base, out, *ids):
        sys.exit("the page was not made")


def training_mode(cfg):
    """data_physics, data or physics: `custom.training_mode` in DECK_CONFIG.yaml, or TRAIN_MODE in the shell"""
    mode = os.environ.get("TRAIN_MODE") or cfg.custom.get("training_mode", "data_physics")
    if mode not in ("data_physics", "data", "physics"):
        sys.exit(f"training_mode is '{mode}': choose data_physics, data or physics")
    return mode


def run_physics_only(cfg, what):
    """called by train.py and inference.py with their own settings, command-line overrides included"""
    from omegaconf import OmegaConf

    if int(os.environ.get("RANK", 0)) != 0:  # one GPU does this training
        return
    f = (HERE.parent / cfg.custom.physics_only.folder).resolve() / "settings.yaml"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(yaml.safe_dump({"custom": OmegaConf.to_container(cfg.custom, resolve=False)}))
    rc = subprocess.run([sys.executable, str(HERE / "run.py"), what, "--config", str(f)]).returncode
    if rc:
        sys.exit(rc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("rocks", "train", "forecast", "all"))
    ap.add_argument("--no-networks", action="store_true", help="forecast with the correction alone")
    ap.add_argument("--config", default=str(HERE.parent / "conf/DECK_CONFIG.yaml"), help="settings file")
    a = ap.parse_args()
    custom = yaml.safe_load(open(a.config, encoding="utf-8"))["custom"]
    cfg = custom["physics_only"]
    root = lambda p: (HERE.parent / p).resolve()  # noqa: E731   (paths in the yaml start from surrogate/src)
    cfg["deck_dir"], cfg["deck"], cfg["fault_file"] = str(root(custom["DECK"]).parent), Path(custom["DECK"]).name, custom["FAULT_INCLUDE"]
    work = root(cfg["folder"])
    work.mkdir(parents=True, exist_ok=True)
    base = {"EQ_WORK": work, "EQ_DECK_DIR": cfg["deck_dir"], "EQ_TRUTH": root(cfg["nvrs_runs"]), "PYTHONUNBUFFERED": 1, "NORNE_GRAD_CKPT": 1}
    ids = members(cfg["test_rocks"]) if a.what == "forecast" else \
        sorted({i for st in cfg["stages"].values() for i in members(st["rocks"])} | {*members(cfg.get("check_rocks") or ""), *members(cfg["test_rocks"])})
    make_rocks(cfg, work, ids)
    if a.what in ("train", "all") and not train(cfg, base, work):
        return
    if a.what in ("forecast", "all"):
        forecast(cfg, base, work, not a.no_networks)


if __name__ == "__main__":
    main()
