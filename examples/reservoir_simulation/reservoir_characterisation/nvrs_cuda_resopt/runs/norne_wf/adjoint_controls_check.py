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
LOG = R / "runs/norne_wf/adjoint_check.log"  # the GUI's Control adjoint tab shows this file


def say(msg=""):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(str(msg) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", default="C-4H,C-1H,C-2H,C-3H")
    ap.add_argument("--t-end", type=float, default=1200.0)
    ap.add_argument("--delta", type=float, default=1e-3)
    ap.add_argument("--bin", default="/root/nvrs_adj/cuda/nvrs_cuda")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--extra-env", default="", help="extra KEY=VAL;KEY=VAL for every run")
    # (2026-12-16) strict nonlinear convergence for every run (adjoint and finite differences).  The
    # production deck accepts substeps with cells at CNV up to CNVRELAXED (10) when they hold under 3 %
    # of the pore volume; the adjoint then linearises R = 0 at states that are not solutions, and the
    # finite differences pick up Newton exit noise larger than the signal.  "" keeps the deck's own.
    ap.add_argument("--extra-deck", default="",  # strict CNV 1e-4 chops step 1 to nothing (2026-12-16)
                    help="deck lines KEY VAL;KEY VAL appended to every run")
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

    xdeck = "".join(l.strip() + "\n" for l in a.extra_deck.split(";") if l.strip())

    def make(name, extra_deck=""):
        run = top / name
        run.mkdir()
        fwd._link_dir(fwd.base.parent, run, skip=(fwd.base,))
        wrapped = fwd._field_deck(run, empty)
        txt = wrapped if wrapped is not None else fwd.deck_text(empty)
        (run / "CASE.DATA").write_text(txt + "\nADJOINT 1\n" + xdeck + extra_deck + "OUTDIR out\n")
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

    LOG.write_text("", encoding="utf-8")  # a new check: the previous log is kept in its run folder
    say(LINE + f"\n  NVRS-CUDA well-control adjoint against finite differences   ({time.strftime('%c')})\n" + LINE)
    say(f"  {'convergence':24s} {a.extra_deck or 'the deck as it is'}\n")
    say(f"  {'binary':24s} {a.bin}\n  {'horizon':24s} {a.t_end:.0f} days, history wells\n"
          f"  {'wells':24s} {', '.join(wells)}\n  {'delta':24s} {a.delta:g} (central, same substeps)\n" + LINE)
    say("  1. adjoint run: forward with the trajectory recorded, then the backward pass ...")

    base = make("adjoint")
    F0, t0, out = go(base, gpus[-1], {"NVRS_ADJ_NPV": npv, "NVRS_ADJ_CTRL": ",".join(wells)})
    adj = {}
    for w in wells:
        mm = re.findall(rf"dF/dlog\(target\) {re.escape(w)} over the run: ([-+0-9.eE]+)", out)
        adj[w] = float(mm[-1]) if mm else float("nan")
    back = re.findall(r"\[adjoint\] (\d+) substeps, (\d+) transposed solves .*?; ([0-9.]+) s;", out)
    say(f"     NPV F = {F0 / 1e6:,.3f} M$, {t0:.0f} s" + (f" (backward pass {back[-1][2]} s over {back[-1][0]} substeps)" if back else ""))
    for w in wells:
        say(f"     dF/dlog(rate) {w:6s} {adj[w] / 1e6:14.4f} M$")
    say(f"  2. finite differences: {2 * len(wells)} runs ({', '.join(wells)} x (1 +- {a.delta:g})) on GPUs {a.gpus} ...")
    dts = base / "out" / "dt_sequence.txt"
    if not dts.exists():
        cand = list((base / "out").rglob("dt_sequence.txt"))
        dts = cand[0] if cand else dts
    dtl = f"DTSEQFILE {_wsl_path(dts)}\n"

    # the unperturbed run on the same substeps first: its distance from F0 is the noise floor
    jobs = [("base", 0)] + [(w, sg) for w in wells for sg in (+1, -1)]
    res, lock = {}, threading.Lock()
    q = list(jobs)

    def worker(gpu):
        while True:
            with lock:
                if not q:
                    return
                w, sg = q.pop(0)
            if sg == 0:
                run = make("fd_base", dtl)
                F, t, o = go(run, gpu, {"NVRS_ADJ_NPV": npv, "NVRS_ADJ_OBJONLY": "1"})
                with lock:
                    res[("base", 0)] = (F, t, 0)
                    say(f"     unperturbed on the same substeps: F = {F / 1e6:,.4f} M$ "
                        f"(adjoint run {F0 / 1e6:,.4f}; difference {(F - F0) / 1e6:+.4f} M$) ({t:.0f} s)")
                continue
            run = make(f"fd_{w}_{'p' if sg > 0 else 'm'}", dtl)
            F, t, o = go(run, gpu, {"NVRS_ADJ_NPV": npv, "NVRS_ADJ_OBJONLY": "1",
                                    "NVRS_CTRL_SCALE": f"{w},{1 + sg * a.delta:.12g}"})
            fb = re.findall(r"after (\d+) fallback", o)
            with lock:
                res[(w, sg)] = (F, t, int(fb[-1]) if fb else 0)
                say(f"     {w:6s} x {1 + sg * a.delta:.4f}: F = {F / 1e6:,.4f} M$ ({t:.0f} s)")

    th = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    [x.start() for x in th]
    [x.join() for x in th]

    say(LINE + f"\n  {'well':8s} {'adjoint':>14s} {'finite diff':>14s} {'rel. error':>11s} {'fallbacks':>10s}  pass\n" + LINE)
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
        say(f"  {w:8s} {g:14.6e} {fd:14.6e} {rel:11.3%} {fbp + fbm:10d}  {'yes' if ok else 'NO'}")
    say(LINE)
    (top / "check.json").write_text(json.dumps({"F0": F0, "delta": a.delta, "t_end": a.t_end, "rows": rows}, indent=1))
    report(top, wells, rows, F0, a, base)
    say(f"  written: {top / 'check.json'} and {top / 'report.html'}")
    (top / "adjoint_check.log").write_text(LOG.read_text(encoding="utf-8"), encoding="utf-8")


def _png(fig):
    import base64
    import io
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def report(top, wells, rows, F0, a, base):
    """One page: the table, adjoint vs finite-difference bars (values at the tips) and each well's
    dNPV/dlog(rate) per substep through time, from <adjoint run>/out/adjoint_controls.txt."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, (key, lab, col) in enumerate((("adjoint", "adjoint", "#1f4e9a"), ("fd", "finite difference", "#9a9a9a"))):
        v = np.array([r[key] for r in rows]) / 1e6
        b = ax.bar(x + (k - 0.5) * 0.38, v, 0.36, label=lab, color=col)
        for bi, vi in zip(b, v):
            ax.text(bi.get_x() + bi.get_width() / 2, vi, f"{vi:,.2f}", ha="center",
                    va="bottom" if vi >= 0 else "top", fontsize=8)
    ax.set_xticks(x, [r["well"] for r in rows])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("dNPV / dlog(rate)  [M$]")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Adjoint against finite differences", fontsize=10)
    bars = _png(fig)
    plt.close(fig)
    curves = ""
    f = next((base / "out").rglob("adjoint_controls.txt"), None)
    if f is not None:
        t, wl, g = [], [], []
        for ln in f.read_text().splitlines():
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.split()
            t.append(float(p[2]) + float(p[3])), wl.append(p[4]), g.append(float(p[6]) / max(float(p[3]), 1e-12))
        t, wl, g = np.array(t), np.array(wl), np.array(g)
        fig, ax = plt.subplots(figsize=(8, 3.6))
        cm = plt.get_cmap("jet")
        for k, w in enumerate(wells):
            m = wl == w
            if m.any():
                ax.plot(t[m], g[m] / 1e6, ".-", ms=3, lw=1, color=cm(k / max(1, len(wells) - 1)), label=w)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("days")
        ax.set_ylabel("dNPV / dlog(rate) per day  [M$/day]")
        ax.set_title("Where in time each well's rate matters (per substep, divided by its length)", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        curves = f'<img src="{_png(fig)}" style="max-width:100%">'
        plt.close(fig)
    tr = "".join(f"<tr><td>{r['well']}</td><td>{r['adjoint'] / 1e6:,.4f}</td><td>{r['fd'] / 1e6:,.4f}</td>"
                 f"<td><b>{r['rel_err']:.3%}</b></td><td>{r['fallbacks']}</td><td>{'yes' if r['pass'] else 'no'}</td></tr>"
                 for r in rows)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Well-control adjoint check</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;color:#222}}table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #ccc;padding:4px 10px;text-align:right}}td:first-child,th:first-child{{text-align:left}}</style></head><body>
<h2>Well-control adjoint against finite differences</h2>
<p>NVRS-CUDA, Norne matched model, history wells, {a.t_end:.0f} days. F = field NPV over every substep:
{F0 / 1e6:,.3f} M$. Finite differences: rate x (1 &plusmn; {a.delta:g}) on the adjoint run's own substeps. Pass: error below 1&nbsp;%.</p>
<table><tr><th>well</th><th>adjoint, M$</th><th>finite difference, M$</th><th>relative error</th><th>fallback substeps</th><th>pass</th></tr>{tr}</table>
<p><img src="{bars}" style="max-width:100%"></p><p>{curves}</p></body></html>"""
    (top / "report.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
