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
"""Check the well-control adjoint of NVRS-CUDA against finite differences (2026-12-16).

One run with ADJOINT 1, NVRS_ADJ_NPV (the field's discounted cash flow as F) and NVRS_ADJ_CTRL
(the wells) gives dF/dlog(target) of every listed well.  Then, for each well, two runs with
NVRS_CTRL_SCALE=<well>,1+-delta on the adjoint run's own accepted substeps (DTSEQFILE) and
NVRS_ADJ_OBJONLY=1 give the central difference (F+ - F-)/(2 delta).  Pass: relative error
below 1 %.

  python adjoint_controls_check.py [--wells C-4H,C-1H,C-2H,C-3H] [--t-end 1200] [--delta 1e-3]
         [--bin /root/nvrs_adj/cuda/nvrs_cuda] [--gpus 0,1]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
os.environ.setdefault("RESOPT_NVRS_HOME", "/root/nvrs_build")

from resopt import paths, pipeline  # noqa: E402
from resopt.optim.forward import NVRSForward, _wsl_path  # noqa: E402
from resopt.optim.wells import Plan  # noqa: E402

LINE = "-" * 78


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", default="C-4H,C-1H,C-2H,C-3H")
    ap.add_argument("--t-end", type=float, default=1200.0)
    ap.add_argument("--delta", type=float, default=1e-3)
    ap.add_argument("--bin", default="/root/nvrs_adj/cuda/nvrs_cuda")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--extra-env", default="", help="extra KEY=VAL;KEY=VAL for every run")
    a = ap.parse_args()
    wells = [w for w in a.wells.split(",") if w]
    gpus = [int(g) for g in a.gpus.split(",")]

    pipeline.CONFIG[0] = R / "runs/norne_wf/placement.yaml"
    c = pipeline.cfg()["optimisation"]
    # prices per sm3 and the discount rate, as the placement NPV (resopt.optim.npv)
    npv = f"{c['oil_price']},{c['gas_price']},{c['water_prod_cost']},{c['water_inj_cost']},{c['discount_rate']}"
    fwd = NVRSForward(Path(c["base_deck"]), nvrs_bin=a.bin, t_end=a.t_end, gpus=[gpus[0]], keep_history=True,
                      workdir=R / "runs/norne_wf/adjoint_ctrl_check")
    empty = Plan([])
    empty.schedule = lambda *x, **k: ""  # history wells only

    top = R / "runs/norne_wf/adjoint_ctrl_check" / time.strftime("%Y%m%d_%H%M%S")
    top.mkdir(parents=True, exist_ok=True)

    def make(name, extra_deck=""):
        run = top / name
        run.mkdir()
        fwd._link_dir(fwd.base.parent, run, skip=(fwd.base,))
        wrapped = fwd._field_deck(run, empty)
        txt = wrapped if wrapped is not None else fwd.deck_text(empty)
        (run / "CASE.DATA").write_text(txt + "\nADJOINT 1\n" + extra_deck + "OUTDIR out\n")
        return run

    def go(run, gpu, env):
        ex = " ".join(f"{k}='{v}'" for k, v in env.items())
        for kv in filter(None, a.extra_env.split(";")):
            ex += f" {kv}"
        cmd = ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc",
               f"cd {_wsl_path(run)} && env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} {ex} {a.bin} CASE.DATA"]
        t = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (run / "nvrs.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
        m = re.findall(r"\[adjoint\] objective ([-+0-9.eE]+)", r.stdout)
        if r.returncode != 0 or not m:
            raise RuntimeError(f"run {run.name} failed (exit {r.returncode}); see {run / 'nvrs.log'}")
        return float(m[-1]), time.time() - t, r.stdout

    print(LINE + f"\n  NVRS-CUDA well-control adjoint against finite differences   ({time.strftime('%c')})\n" + LINE)
    print(f"  {'binary':24s} {a.bin}\n  {'horizon':24s} {a.t_end:.0f} days, history wells\n"
          f"  {'wells':24s} {', '.join(wells)}\n  {'delta':24s} {a.delta:g} (central, same substeps)\n" + LINE, flush=True)

    base = make("adjoint")
    F0, t0, out = go(base, gpus[-1], {"NVRS_ADJ_NPV": npv, "NVRS_ADJ_CTRL": ",".join(wells)})
    adj = {}
    for w in wells:
        mm = re.findall(rf"dF/dlog\(target\) {re.escape(w)} over the run: ([-+0-9.eE]+)", out)
        adj[w] = float(mm[-1]) if mm else float("nan")
    back = re.findall(r"\[adjoint\] (\d+) substeps, (\d+) transposed solves .*?; ([0-9.]+) s;", out)
    print(f"  adjoint run: F = {F0:.9e}, {t0:.0f} s" + (f" (backward {back[-1][2]} s, {back[-1][0]} substeps)" if back else ""),
          flush=True)
    dts = base / "out" / "dt_sequence.txt"
    if not dts.exists():
        cand = list((base / "out").rglob("dt_sequence.txt"))
        dts = cand[0] if cand else dts
    dtl = f"DTSEQFILE {_wsl_path(dts)}\n"

    jobs = [(w, sg) for w in wells for sg in (+1, -1)]
    res, lock = {}, threading.Lock()
    q = list(jobs)

    def worker(gpu):
        while True:
            with lock:
                if not q:
                    return
                w, sg = q.pop(0)
            run = make(f"fd_{w}_{'p' if sg > 0 else 'm'}", dtl)
            F, t, o = go(run, gpu, {"NVRS_ADJ_NPV": npv, "NVRS_ADJ_OBJONLY": "1",
                                    "NVRS_CTRL_SCALE": f"{w},{1 + sg * a.delta:.12g}"})
            fb = re.findall(r"after (\d+) fallback", o)
            with lock:
                res[(w, sg)] = (F, t, int(fb[-1]) if fb else 0)

    th = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    [x.start() for x in th]
    [x.join() for x in th]

    print(LINE + f"\n  {'well':8s} {'adjoint':>14s} {'finite diff':>14s} {'rel. error':>11s} {'fallbacks':>10s}  pass\n" + LINE)
    rows = []
    for w in wells:
        Fp, _, fbp = res[(w, 1)]
        Fm, _, fbm = res[(w, -1)]
        fd = (Fp - Fm) / (2 * a.delta)
        g = adj[w]
        rel = abs(g - fd) / max(abs(fd), 1e-30)
        ok = rel < 0.01
        rows.append({"well": w, "adjoint": g, "fd": fd, "rel_err": rel, "pass": ok, "F_plus": Fp, "F_minus": Fm,
                     "fallbacks": fbp + fbm})
        print(f"  {w:8s} {g:14.6e} {fd:14.6e} {rel:11.3%} {fbp + fbm:10d}  {'yes' if ok else 'NO'}")
    print(LINE)
    (top / "check.json").write_text(json.dumps({"F0": F0, "delta": a.delta, "t_end": a.t_end, "rows": rows}, indent=1))
    print(f"  written: {top / 'check.json'}")


if __name__ == "__main__":
    main()
