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
"""One self-contained HTML report per Norne workflow section, for the GUI and for reading alone.

    python section_reports.py [train|compare|allsteps|hm|all]   (default all)

Writes runs/norne_wf/reports/<section>.html.  Every figure is embedded (JPEG, at most 1400 px
wide) and the field evolution is one reduced GIF (at most 60 frames, 900 px wide), so a page
stays a few MB.  The 3-D fields are those of norne_compare.html (runs/norne_wf/viz/norne3d.py:
corner-point grid, wells, jet, elev 30 / azim 45).

    train     MLflow curves of the latest training run and plot_metrics_run.py's grid
    compare   the 10-step test: member rock, field GIF, accuracy per step, well models
    allsteps  the latest all-steps stress test, the same layout
    hm        the history-matching competition table and the HM figures
    ccr       the learned well models (moe_ccr.py) and the hybrid's head per well (pie chart)
    simulate  the newest OPM Flow vs NVRS-CUDA report (compare.py), images re-encoded smaller
    place     well placement: NPV decision by decision, a movie of the plan, final plan, NVRS check
"""
from __future__ import annotations

import base64
import glob
import gzip
import html
import io
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
WIN = ' style="font-weight:bold;background:#d6f5d6"'    # highlighted table row; kept out of the f-strings, Python 3.10 allows no backslash inside them

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUR = ROOT / "surrogate"
OUT = HERE / "reports"
CMP = SUR / "RESULTS" / "FORWARD_RESULTS" / "RESULTS" / "COMPARE_RESULTS"
HM = SUR / "RESULTS" / "HM_RESULTS"
MLR = SUR / "src" / "mlruns"
HEADS = ("PEACEMANN_HYBRID", "PEACEMANN_FNO_CCR", "PEACEMANN_FNO", "PEACEMANN_CCR")
HEAD_NAME = {"PEACEMANN_HYBRID": "HYBRID well model (per quantity)", "PEACEMANN_FNO_CCR": "FNO + CCR well head", "PEACEMANN_FNO": "FNO well head",
             "PEACEMANN_CCR": "CCR well head"}
_mode = re.search(r'^ *training_mode: *"?([a-z_]+)', (SUR / "src" / "conf" / "DECK_CONFIG.yaml").read_text(encoding="utf-8"), re.M)
LABEL_FREE = (os.environ.get("TRAIN_MODE") or (_mode.group(1) if _mode else "")) == "physics"
if LABEL_FREE:  # no well model: the rates come from the equations
    HEAD_NAME["PEACEMANN_HYBRID"] = "forecast without labels"

CSS = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1400px;margin:auto;padding:16px;color:#222}
h1{color:#1a4f7a;font-size:22px} h2{border-bottom:2px solid #1a4f7a;padding-bottom:4px;margin-top:30px;font-size:18px}
img{max-width:100%;display:block;margin:8px auto} .g2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.g3{display:grid;grid-template-columns:repeat(3,1fr);gap:8px} .note{background:#f3f6fa;border-left:4px solid #1a4f7a;padding:10px 14px}
table{border-collapse:collapse;margin:8px 0;font-variant-numeric:tabular-nums} td,th{border:1px solid #ccc;padding:4px 10px;text-align:right}
th{background:#f3f3f3} td:first-child,th:first-child{text-align:left} details summary{cursor:pointer;font-weight:600;margin:10px 0}
.muted{color:#777}"""


def _jpeg(path, width=1400):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def img(path, cap=None, width=1400):
    if not path or not Path(path).exists():
        return ""
    # c = f"<p class='muted' style='text-align:center'>{html.escape(cap)}</p>" if cap else ""
    # return f"<img src='{_jpeg(path, width)}'>{c}"  (caption under the image read as the next one's title)
    # caption as a heading above its own image, image and caption kept together
    c = (f"<h3 style='margin:22px 0 6px;border-bottom:1px solid #ccc;padding-bottom:4px'>{html.escape(cap)}</h3>"
         if cap else "")
    return f"<figure style='margin:0'>{c}<img src='{_jpeg(path, width)}'></figure>"


def gif(frames, width=900, max_frames=60, ms=450, cap=None):
    """The field evolution as one small GIF: at most max_frames frames (evenly spaced, first and
    last kept), width px wide, 128 colours."""
    from PIL import Image
    if not frames:
        return ""
    n = len(frames)
    if n > max_frames:
        idx = sorted({round(i * (n - 1) / (max_frames - 1)) for i in range(max_frames)})
        frames = [frames[i] for i in idx]
    ims = []
    for f in frames:
        im = Image.open(f).convert("RGB")
        if im.width > width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        ims.append(im.quantize(colors=128, method=Image.MEDIANCUT, dither=Image.NONE))
    buf = io.BytesIO()
    ims[0].save(buf, "GIF", save_all=True, append_images=ims[1:], duration=ms, loop=0, optimize=True)
    # return ("<img src='data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode() + "'>"
    #         f"<p class='muted' style='text-align:center'>{len(ims)} of {n} report steps; columns NVRS-CUDA, "
    #         "PhysicsNeMo, difference; rows pressure and water, oil, gas saturation</p>")
    if cap is None:
        cap = (f"{len(ims)} of {n} report steps; columns NVRS-CUDA, PhysicsNeMo, difference; rows pressure and "
               "water, oil, gas saturation")
    return ("<img src='data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode() + "'>"
            f"<p class='muted' style='text-align:center'>{html.escape(cap)}</p>")


def page(title, body):
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{CSS}</style></head><body><h1>{html.escape(title)}</h1>"
            f"<p class='muted'>Built {time.strftime('%Y-%m-%d %H:%M')}</p>{body}</body></html>")


def write(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.html"
    p.write_text(text, encoding="utf-8")
    print(p, f"{p.stat().st_size / 1e6:.1f} MB")
    return p


def _frames(d):
    fs = glob.glob(str(d / "Dynamic*.png"))
    return sorted(fs, key=lambda f: int(re.findall(r"(\d+)", Path(f).name)[-1]))


def _rock(member, tag):
    """The member's permeability and porosity, drawn as norne_compare.html draws them."""
    import numpy as np
    import scipy.io as sio
    sys.path.insert(0, str(HERE / "viz"))
    import norne3d
    maxK = float(sio.loadmat(SUR / "data" / "conversions.mat")["maxK"].ravel()[0])
    with gzip.open(SUR / "data" / "data_train.pkl.gz", "rb") as f:
        d = pickle.load(f)
    if "Pressure" in d:
        act = np.asarray(d["Pressure"][member, 0]) > 0
    else:  # trained without labels: no simulated states, the deck's active cells
        with gzip.open(SUR / "data" / "static.pkl.gz", "rb") as f:
            st = pickle.load(f)
        shp = norne3d.DIMS[::-1]
        act = np.genfromtxt(SUR / "simulator_data" / "actnum.out").reshape(shp, order="F") > 0
        d = {k: {(member, 0): np.asarray(st[e])[:, member].reshape(shp, order="F")} for k, e in (("permeability", "ensemble"), ("porosity", "ensemblep"))}
        maxK = 1.0  # static.pkl.gz holds mD
    figs = OUT / "_fig"
    figs.mkdir(parents=True, exist_ok=True)
    out = []
    for key, lab, sc in (("permeability", "Permeability (mD)", maxK), ("porosity", "Porosity", 1.0)):
        f = np.where(act, np.asarray(d[key][member, 0], float) * sc, np.nan)
        out.append(norne3d.rock_panel(figs / f"{tag}_{key}.png", lab, [(lab, "jet", f)]))
    return out


def _allsteps_base(st=None):
    """The newest 247-step results folder (.../COMPARE_RESULTS of an ALL_STEPS run), or the saved one of a
    compare_members.sh set (st = "train" / "test"); None when there is none yet."""
    if st is not None:
        b = SAVED / f"allsteps_{st}"
        return b if (b / "PINO").is_dir() else None
    runs = sorted(glob.glob(str(CMP / "PINO" / "ALL_STEPS_*" / "RESULTS" / "COMPARE_RESULTS")), key=os.path.getmtime)
    return Path(runs[-1]) if runs else None


def _forward_body(base, title_note, member, rates_base=None):
    """The compare / all-steps body from one results folder (base = .../COMPARE_RESULTS).
    rates_base: where the well-rate figures come from (Compare: the 247-step run; user rule 2026-12-14,
    pressure and saturations at the 10 trained steps, well rates always on all 247 report steps)."""
    b = f"<p class='note'>{title_note}</p>"
    if member is not None:
        try:
            rk = _rock(member, (base.parent.parent.name if "ALL_STEPS" in str(base) else "compare") + f"_m{member}")
            # b += f"<h2>Rock of training member {member}</h2>..."
            b += (f"<h2>Rock of {_member_set(base)} member {member}</h2>"
                  f"<div class='g2'>{img(rk[0], width=900)}{img(rk[1], width=900)}</div>")
        except Exception as ex:  # the rest of the page still builds
            b += f"<p class='muted'>Rock figure not drawn: {html.escape(str(ex))}</p>"
    heads = [h for h in HEADS if (base / "PINO" / h).is_dir()]
    # the hybrid well model (per quantity) is the one carried to HM, placement and inference: show it
    # alone when it is there (every candidate is on the well-model page)
    if "PEACEMANN_HYBRID" in heads:
        heads = ["PEACEMANN_HYBRID"]
    dyn = next((_frames(base / "PINO" / h) for h in HEADS if _frames(base / "PINO" / h)), [])  # states: any head
    b += "<h2>Pressure and saturations over the report steps</h2>" + (gif(dyn) or "<p class='muted'>No field panels.</p>")
    for i, h in enumerate(heads):
        d = base / "PINO" / h
        # b += (f"<details {'open' if i == 0 else ''}><summary>{HEAD_NAME[h]}: accuracy and well rates</summary>"
        #       f"{img(d / 'R2L2.png', 'Pressure and saturation accuracy per report step')}"
        #       f"{img(d / 'WOPR.png', 'WOPR: oil production rate per well', 1800)}"
        #       f"{img(d / 'WWPR.png', 'WWPR: water production rate per well', 1800)}"
        #       f"{img(d / 'WGPR.png', 'WGPR: gas production rate per well', 1800)}"
        #       f"{img(d / 'Compare_time.png', 'Run time: surrogate against NVRS-CUDA', 800)}</details>")
        rd, tag = d, ""
        if rates_base is not None and (rates_base / "PINO" / h / "WOPR.png").exists():
            rd = rates_base / "PINO" / h
            rm = _member(rates_base)
            tag = (f" (all {_info(rates_base)['steps']} report steps, from the all-steps run"
                   + (f", member {rm}" if rm is not None else "") + ")")
        elif rates_base is not None:
            tag = " (the 10 trained steps: the 247-step run has not finished yet)"
        b += (f"<details {'open' if i == 0 else ''}><summary>{HEAD_NAME[h]}: accuracy and well rates</summary>"
              # f"{img(d / 'R2L2.png', 'Pressure and saturation accuracy per report step')}"
              # movie at the 10 trained steps (above); R2/L2 over all 247 from the all-steps run (user 2026-12-14)
              f"{img((rd if (rd / 'R2L2.png').exists() else d) / 'R2L2.png', 'Pressure and saturation accuracy per report step' + tag)}"
              f"{img(rd / 'WOPR.png', 'WOPR: oil production rate per well' + tag, 1800)}"
              f"{img(rd / 'WWPR.png', 'WWPR: water production rate per well' + tag, 1800)}"
              f"{img(rd / 'WGPR.png', 'WGPR: gas production rate per well' + tag, 1800)}"
              f"{img(d / 'Compare_time.png', 'Run time: surrogate against NVRS-CUDA', 800)}</details>")
    if (base / "Histogram.png").exists():
        b += "<h2>Well-model comparison</h2>" + img(base / "Histogram.png", width=1000)
    return b


SAVED = SUR / "RESULTS" / "COMPARE_SAVED"   # runs/norne_wf/compare_members.sh: one folder per run
SET_NAME = {"train": "training", "test": "held-out"}


def _member_set(base):
    f = base / "member.json"
    if f.exists():
        return json.loads(f.read_text()).get("set", "training")
    return "training"


def _saved_page(kind, title, note_of, rates=False):
    """compare_members.sh runs: the training member first, then the held-out member, one page."""
    parts = []
    for st in ("train", "test"):
        base = SAVED / f"{kind}_{st}"
        if not (base / "PINO").is_dir():
            continue
        m = _member(base)
        info = _info(base)
        parts.append(f"<h1 style='margin-top:28px;border-top:2px solid #333;padding-top:12px'>"
                     f"{SET_NAME[st].capitalize()} member {m}</h1>"
                     + _forward_body(base, note_of(SET_NAME[st], m, info), m,
                                     rates_base=(_allsteps_base(st) or SAVED / f"allsteps_{st}") if rates else None))
    if not parts:
        return None
    return write(kind, page(title, "".join(parts)))


def _info(base):
    """member.json of a run: member, set, steps run, trained steps, deck report steps (inference.py)."""
    f = base / "member.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    d.setdefault("trained_steps", "the")
    d.setdefault("deck_steps", "all")
    d.setdefault("steps", d["trained_steps"])
    return d


def _member(base):
    f = base / "member.json"
    if f.exists():
        return int(json.loads(f.read_text())["member"])
    return None


def build_compare():
    if (SAVED / "compare_train").is_dir() or (SAVED / "compare_test").is_dir():
        return _saved_page("compare", "Norne: surrogate against NVRS-CUDA", lambda st, m, i: (
            f"The surrogate against NVRS-CUDA on the {i['trained_steps']} report steps used in training, {st} member {m}"
            + (" (seen in training)." if st == "training" else " (never seen in training).")), rates=True)
    # while the 247-step run works, inference.py keeps the 10-step results in FORWARD_RESULTS_held_during_all_steps
    held = SUR / "RESULTS" / "FORWARD_RESULTS_held_during_all_steps" / "RESULTS" / "COMPARE_RESULTS"
    CMP = globals()["CMP"]
    if any((held / "PINO" / h).is_dir() for h in HEADS):  # held exists only while the 247-step run works
        CMP = held
    if not (CMP / "PINO").is_dir():
        return None
    m = _member(CMP)
    note = (f"The surrogate against NVRS-CUDA: well rates on every report step, maps on the {_info(CMP)['trained_steps']} "
            + ("steps shown" if LABEL_FREE else "steps it was trained on")
            + (f", {'rock' if LABEL_FREE else _member_set(CMP) + ' member'} {m}." if m is not None else "."))
    # return write("compare", page("Norne: surrogate against NVRS-CUDA", _forward_body(CMP, note, m)))
    return write("compare", page("Norne: surrogate against NVRS-CUDA",
                                 _forward_body(CMP, note, m, rates_base=_allsteps_base() or CMP / "_none")))


def build_allsteps():
    if (SAVED / "allsteps_train").is_dir() or (SAVED / "allsteps_test").is_dir():
        return _saved_page("allsteps", "Norne surrogate: all-steps stress test", lambda st, m, i: (
            f"The surrogate rolled out autoregressively over all {i['steps']} report steps of the deck from the initial "
            f"state, against NVRS-CUDA, {st} member {m}. Training used {i['trained_steps']} of these steps; "
            f"the rest were never seen."))
    runs = sorted(glob.glob(str(CMP / "PINO" / "ALL_STEPS_*" / "RESULTS" / "COMPARE_RESULTS")),
                  key=os.path.getmtime)
    if not runs:
        return None
    base = Path(runs[-1])
    m = _member(base)
    note = ("The surrogate rolled out autoregressively over every simulator report step from the initial state, "
            "against NVRS-CUDA" + (f", {'rock' if LABEL_FREE else _member_set(base) + ' member'} {m}" if m is not None else "") +
            f". Training used {_info(base)['trained_steps']} of these steps; the rest were never seen. Folder: "
            + html.escape(str(base.relative_to(SUR))))
    return write("allsteps", page("Norne surrogate: all-steps stress test", _forward_body(base, note, m)))


def _latest_training_run():
    best = None
    for meta in glob.glob(str(MLR / "*" / "*" / "meta.yaml")):
        d = Path(meta).parent
        f = d / "metrics" / "training_loss"
        if f.exists():
            n = sum(1 for _ in open(f))
            key = (os.path.getmtime(f), n)
            if best is None or key > best[0]:
                best = (key, d)
    return best[1] if best else None


def build_train():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run = _latest_training_run()
    b = ""
    if run is not None:
        def m(name):
            p = run / "metrics" / name
            if not p.exists():
                return [], []
            xs, ys = [], []
            for line in open(p):
                _, v, s = line.split()
                xs.append(int(s)); ys.append(float(v))
            return xs, ys
        x, tr = m("training_loss"); _, va = m("Validation_loss")
        if tr and va:
            i = min(range(len(va)), key=va.__getitem__)
            b += (f"<p class='note'>MLflow run {run.name}: {len(tr)} epochs. Training loss {tr[0]:.3g} to {tr[-1]:.3g}; "
                  f"validation loss {va[0]:.3g} to {va[-1]:.3g}, lowest {va[i]:.3g} at epoch {x[i]}.</p>")
        figs = OUT / "_fig"
        figs.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 4))
        for n_, lab in (("training_loss", "training"), ("Validation_loss", "validation")):
            xs, ys = m(n_)
            if ys:
                ax.semilogy(xs, ys, label=lab, lw=1.6)
        ax.set_xlabel("epoch"); ax.set_ylabel("loss (log)"); ax.grid(alpha=.3); ax.legend()
        fig.savefig(figs / "train_total.png", dpi=90, bbox_inches="tight"); plt.close(fig)
        heads = ["pressure", "water", "oil", "gas", "peacemann"]
        fig, axs = plt.subplots(1, 5, figsize=(18, 3.6))
        for ax, h in zip(axs, heads):
            for n_, lab in ((f"training_data_{h}_loss", "train data"), (f"Validation_data_{h}_loss", "val data"),
                            (f"training_physics_{h}_loss", "physics")):
                xs, ys = m(n_)
                if ys:
                    ax.semilogy(xs, ys, label=lab, lw=1.3)
            ax.set_title(h); ax.set_xlabel("epoch"); ax.grid(alpha=.3)
        axs[0].legend(fontsize=8)
        fig.savefig(figs / "train_heads.png", dpi=90, bbox_inches="tight"); plt.close(fig)
        b += ("<h2>Total loss</h2>" + img(figs / "train_total.png", width=1000) +
              "<h2>Per head: training data, validation data, physics residual</h2>" + img(figs / "train_heads.png"))
    grid = sorted((SUR / "MODELS" / "PINO").glob("metrics_grid_*.png"), key=os.path.getmtime)
    if grid:
        b += "<h2>Metrics grid (plot_metrics_run.py)</h2>" + img(grid[-1])
    arch = []
    for h in ("pressure", "saturation", "oil", "gas"):
        f = SUR / "MODELS" / "PINO" / f"checkpoints_{h}" / "arch.json"
        if f.exists():
            arch.append(f"{h}: {json.loads(f.read_text()).get('model', 'FNO')}")
    if arch:
        b = f"<p>State networks: {', '.join(arch)}</p>" + b
    return write("train", page("Norne surrogate: training", b or "<p class='muted'>No training run yet.</p>"))


def num_s(v):
    return "-" if v is None else f"{float(v):.0f}"


def _hm_rmse_from_log():
    """For a competition.json written before it carried RMSE: the data RMSE read back from the HM log
    (prior and posterior tables, the NVRS-CUDA check lines, the champion line)."""
    import re
    lg = Path(__file__).resolve().parent / "norne110.log"
    if not lg.exists():
        return None
    t = lg.read_text(errors="ignore")
    i = t.rfind("== run_inverse.py start")
    t = t[i:] if i >= 0 else t
    def table(title):
        j = t.rfind(title)
        if j < 0:
            return None, None
        seg = t[j:j + 1500]
        bm = re.search(r"best member\s*\|\s*([0-9.]+)", seg)
        em = re.search(r"ensemble mean\s*\|\s*([0-9.]+)", seg)
        return (float(bm.group(1)) if bm else None), (float(em.group(1)) if em else None)
    nv = {m.group(1): float(m.group(2)) for m in re.finditer(r"NVRS-CUDA run \d+/\d+ \[([^\]]+)\]: data RMSE ([0-9.]+)", t)}
    if not nv:
        return None
    pb, pm = table("Data rmse: shared prior")
    ab, am = table("Data rmse: areki posterior")
    if ab is None:  # the per-iteration table: the row marked BEST is the ensemble that entered
        bm = re.findall(r"\|\s*[^|]+\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*BEST\s*\|", t)
        if bm:
            am, ab = float(bm[-1][0]), float(bm[-1][1])
    ev = [float(x) for x in re.findall(r"\|\s+\d+/\d+ \|\s+([0-9.]+) \|", t)]
    cm = re.search(r"champion: (.+?) \(from", t)
    champ = cm.group(1) if cm else min(nv, key=nv.get)
    ref = {k: dict(surrogate=(min(ev) if ev else None), nvrs=v) for k, v in nv.items() if k == "L-BFGS"}
    meth = {k: dict(best=ab, mean=am, nvrs=v) for k, v in nv.items() if k != "L-BFGS"}
    return dict(prior=dict(best=pb, mean=pm), methods=meth, refiners=ref,
                champion=dict(method=champ, surrogate=(ref.get(champ) or meth.get(champ) or {}).get("surrogate",
                              (meth.get(champ) or {}).get("best")), nvrs=nv.get(champ if champ != "best of the best" else "aREKI")))


# def build_hm():  # one HM_RESULTS folder; now _hm_body(), called per history match by build_hm below (2026-12-15)
def _hm_body():
    f = HM / "COMPETITION" / "competition.json"
    b = ""
    if f.exists() and (json.loads(f.read_text()).get("rmse") or _hm_rmse_from_log()):
        # data RMSE ||g - d|| / n, the unit of every HM table (user 2026-12-12: no raw misfit on the page)
        c = json.loads(f.read_text())
        r = c.get("rmse") or _hm_rmse_from_log()
        n4 = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
        ch = r["champion"]
        b += (f"<p class='note'>Champion: <b>{html.escape(ch['method'])}</b>, data RMSE in NVRS-CUDA {n4(ch['nvrs'])}, "
              f"on the surrogate {n4(ch.get('surrogate'))}. Best of the best: {html.escape(c['best_of_best']['method'])}. "
              f"NVRS-CUDA runs: {c['nvrs_runs']}. Prior data RMSE: best member {n4(r['prior']['best'])}, "
              f"ensemble mean {n4(r['prior']['mean'])}.</p>")
        b += ("<table><tr><th>Method</th><th>Best member, data RMSE (surrogate)</th><th>Members' mean data RMSE</th>"
              "<th>Best member, data RMSE (NVRS-CUDA)</th><th>Time, s</th></tr>"
              + "".join(f"<tr><td>{html.escape(k)}</td><td>{n4(v['best'])}</td><td>{n4(v['mean'])}</td><td>{n4(v['nvrs'])}</td>"
                        f"<td>{num_s(c['methods'].get(k, {}).get('s'))}</td></tr>" for k, v in r["methods"].items())
              + "".join(f"<tr><td>{html.escape(k)} (refiner)</td><td>{n4(v.get('surrogate'))}</td><td></td><td>{n4(v['nvrs'])}</td>"
                        f"<td>{num_s((c.get('refiners') or {}).get(k, {}).get('s'))}</td></tr>"
                        for k, v in (r.get("refiners") or {}).items()) + "</table>")
    elif f.exists():
        c = json.loads(f.read_text())
        num = lambda v: "-" if v is None else f"{v:.5g}"  # noqa: E731
        b += (f"<p class='note'>Champion: <b>{html.escape(c['champion']['method'])}</b>, NVRS misfit {num(c['champion']['nvrs'])}, "
              f"surrogate {num(c['champion']['misfit'])}. Best of the best: {html.escape(c['best_of_best']['method'])}. "
              f"NVRS-CUDA runs: {c['nvrs_runs']}. Prior best {num(c['prior']['best'])}, mean {num(c['prior']['mean'])}.</p>")
        rows = sorted(c["methods"].items(), key=lambda kv: (kv[1]["nvrs"] is None, kv[1]["nvrs"] or kv[1]["best"]))
        b += ("<table><tr><th>Method</th><th>Best member (surrogate)</th><th>Ensemble mean</th><th>Best member in NVRS-CUDA</th><th>Time, s</th></tr>"
              + "".join(f"<tr><td>{html.escape(k)}</td><td>{num(v['best'])}</td><td>{num(v['mean'])}</td><td>{num(v['nvrs'])}</td><td>{num(v['s'])}</td></tr>" for k, v in rows)
              + "".join(f"<tr><td>{html.escape(k)} (refiner)</td><td>{num(v['misfit'])}</td><td></td><td>{num(v['nvrs'])}</td><td>{num(v['s'])}</td></tr>"
                        for k, v in (c.get("refiners") or {}).items()) + "</table>")
    else:
        b += "<p class='muted'>The competition has not finished yet; the figures below are from the running history match.</p>"
    pngs = sorted(HM.glob("*.png"), key=os.path.getmtime)
    for p in pngs:
        b += f"<h2>{html.escape(p.stem.replace('_', ' '))}</h2>" + img(p, width=1200)
    # WOPR, WWPR and WGPR of the P10 / P50 / P90 members, every HM model (best, mean, champions) and the
    # best / mean / aREKI models one by one (user, 2026-12-14: these were in the sub-folders, never on the page)
    Q = ("WOPR", "WWPR", "WGPR")
    groups = [("P10 / P50 / P90 members of the posterior ensemble", "PERCENTILE", [f"{q}.png" for q in Q] + [f"HISTOGRAM_{q}.png" for q in Q]),
              ("Every history-matched model (best, mean, champions) against NVRS-CUDA", "HM_MODELS_PLOTS",
               [f"{q}_models.png" for q in Q] + ["R2_models.png"]),
              ("Best member", "BEST_RESERVOIR_MODEL", [f"{q}_MODEL.png" for q in Q]),
              ("Ensemble mean", "MEAN_RESERVOIR_MODEL", [f"{q}_MODEL.png" for q in Q]),
              ("aREKI", "ADAPT_REKI", [f"{q}_MODEL.png" for q in Q])]
    for title, sub, files in groups:
        have = [HM / sub / f for f in files if (HM / sub / f).exists()]
        if have:
            b += f"<h2>{html.escape(title)}</h2>" + "".join(
                f"<h3>{html.escape(p.stem.replace('_', ' '))}</h3>" + img(p, width=1200) for p in have)
    # return write("hm", page("Norne history matching", b))
    return b


_tt = lambda t: "AI" if t == "AI" else t.title()  # noqa: E731


def build_hm():
    """2026-12-15 (user): the dual HM renames HM_RESULTS to HM_RESULTS_<TAG> when each finishes, so the page
    showed headings with no images.  One page: a comparison table, then each history match in full."""
    global HM
    base, keep = SUR / "RESULTS", HM
    tags = [t for t in ("AI", "INSIDE", "ANALYTIC") if (base / f"HM_RESULTS_{t}").is_dir()]
    if not tags:
        return write("hm", page("Norne history matching", _hm_body()))
    name = {"AI": "AI well models chosen on the out-of-time test", "INSIDE": "well models chosen inside the history",
            "ANALYTIC": "analytical well model"}
    tim = {}
    tsv = base / "HM_DUAL" / "timing.tsv"
    if tsv.exists():
        for ln in tsv.read_text().split("\n"):
            if ln.count("\t") == 3:
                t_, rc_, a_, b_ = ln.split("\t")
                tim[t_.upper()] = int(b_) - int(a_)
    n4 = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
    rows = ""
    for t in tags:
        cj = base / f"HM_RESULTS_{t}" / "COMPETITION" / "competition.json"
        c = json.loads(cj.read_text()) if cj.exists() else {}
        ch, cm = c.get("champion") or {}, c.get("champion_mean") or {}
        wc = base / f"HM_RESULTS_{t}" / f"well_model_choice_oot_{t.lower()}.json"
        w = json.loads(wc.read_text()).get("per_quantity", {}) if wc.exists() else {}
        rows += (f"<tr><td>{_tt(t)}: {html.escape(name.get(t, t))}</td><td>{html.escape(', '.join(f'{k} {v}' for k, v in w.items()))}</td>"
                 f"<td>{n4(ch.get('nvrs'))}</td><td>{n4(cm.get('nvrs'))}</td><td><b>{n4(min([v for v in (ch.get('nvrs'), cm.get('nvrs')) if v is not None], default=None))}</b></td>"
                 f"<td>{num_s(tim.get(t))}</td></tr>")
    b = ("<p class='note'>Each history match is aREKI on the surrogate; its two champions (best member and ensemble mean) are "
         "run once in NVRS-CUDA and scored by data RMSE. Placement uses the lower of the two history matches.</p>"
         "<table><tr><th>History match</th><th>Well model per rate</th><th>Best member, NVRS-CUDA RMSE</th>"
         "<th>Ensemble mean, NVRS-CUDA RMSE</th><th>Best</th><th>Wall clock, s</th></tr>" + rows + "</table>")
    # side by side, AI | Inside, every panel against the true model / true data (user 2026-12-15)
    # (first version: each HM's own CHAMPION / W*PR_models figures in two columns; kept below as comments)
    #     if len(tags) > 1:
    #         pairs = [("Permeability: true, champion, posterior mean, prior mean", "CHAMPION_PERM.png"),
    #                  ("Porosity: true, champion, posterior mean, prior mean", "CHAMPION_PORO.png"),
    #                  ("WOPR: matched models against the true data", "HM_MODELS_PLOTS/WOPR_models.png"),
    #                  ("WWPR: matched models against the true data", "HM_MODELS_PLOTS/WWPR_models.png"),
    #                  ("WGPR: matched models against the true data", "HM_MODELS_PLOTS/WGPR_models.png"),
    #                  ("WOPR posterior ensemble against the true data", "WOPR_OIL_POSTERIOR_ENSEMBLE_WOPR.png"),
    #                  ("WWPR posterior ensemble against the true data", "WWPR_WATER_POSTERIOR_ENSEMBLE_WWPR.png"),
    #                  ("WGPR posterior ensemble against the true data", "WGPR_WATER_POSTERIOR_ENSEMBLE_WGPR.png"),
    #                  ("Data RMSE per entrant", "COMPETITION_RMSE.png"), ("Cost function", "Cost_Function.png")]
    #         b += "<h1>Side by side: " + " | ".join(_tt(t) for t in tags) + "</h1>"
    #         for title, f in pairs:
    #             fs = [base / f"HM_RESULTS_{t}" / f for t in tags]
    #             if any(x.exists() for x in fs):
    #                 b += (f"<h2>{html.escape(title)}</h2><div class='g{len(tags)}'>" + "".join(
    #                     f"<div><h3>{_tt(t)}</h3>" + (img(x, width=1000) if x.exists() else "<p class='muted'>not made</p>") + "</div>"
    #                     for t, x in zip(tags, fs)) + "</div>")
    # second version (user 2026-12-15): runs/norne_wf/hm_side_by_side.py draws PERM and PORO as 2 x 2
    # (prior mean, true, AI, Inside) and WOPR, WWPR, WGPR against the true data, for the best members and
    # then for the mean models; the winner (lowest NVRS-CUDA data RMSE) goes to well placement.
    side = base / "HM_DUAL" / "side"
    sj = side / "side.json"
    if sj.exists():
        sd = json.loads(sj.read_text())
        w = sd["winner"]
        b += (f"<h1>Side by side: AI and Inside against the truth</h1><p class='note'>Winner, by NVRS-CUDA data RMSE: "
              f"<b>{html.escape(name.get(w['hm'], w['hm']))}, {w['model'].lower()} model ({w['nvrs_rmse']:.4f})</b>. "
              "It goes to well placement.</p>")
        b += ("<table><tr><th>Model</th><th>History match</th><th>NVRS-CUDA data RMSE</th><th>WOPR R<sup>2</sup></th>"
              "<th>WWPR R<sup>2</sup></th><th>WGPR R<sup>2</sup></th></tr>" + "".join(
                  f"<tr><td>{m.title()}</td><td>{_tt(tg)}</td><td>{n4(sd['nvrs_rmse'][tg][m])}</td>"
                  + "".join(f"<td>{sd['models'][m][tg][q]:.3f}</td>" for q in ("WOPR", "WWPR", "WGPR")) + "</tr>"
                  for m in ("BEST", "MEAN") for tg in sd["tags"]) + "</table>"
              "<p class='muted'>R<sup>2</sup>: the history match's forward model (surrogate and its well model) on the matched "
              "rock, all 247 steps, against the true NVRS-CUDA data.</p>")
        for m, lab in (("BEST", "Best member"), ("MEAN", "Mean model")):
            b += f"<h2>{lab}: permeability and porosity (prior mean, true, AI, Inside)</h2><div class='g2'>" + "".join(
                img(side / f"{k}_{m}.png", width=1000) for k in ("PERM", "PORO") if (side / f"{k}_{m}.png").exists()) + "</div>"
            for q in ("WOPR", "WWPR", "WGPR"):
                if (side / f"{q}_{m}.png").exists():
                    b += f"<h2>{lab}: {q}, AI and Inside against the true data</h2>" + img(side / f"{q}_{m}.png", width=1400)
        # ensembles (user 2026-12-15): one prior (the same 200 rock members), then the AI and Inside
        # posteriors side by side, their P10 / P50 / P90 members, and alpha and the cost function per iteration
        H0 = base / f"HM_RESULTS_{sd['tags'][0]}"
        qf = {"WOPR": "WOPR_OIL", "WWPR": "WWPR_WATER", "WGPR": "WGPR_WATER"}
        b += "<h1>Ensembles: one prior, AI and Inside posteriors</h1>"
        for q in ("WOPR", "WWPR", "WGPR"):
            f0 = H0 / f"{qf[q]}_PRIOR_ENSEMBLE_{q}.png"
            if f0.exists():
                b += f"<h2>{q}: prior ensemble against the true data</h2>" + img(f0, width=1200)
            b += f"<h2>{q}: posterior ensemble, " + " | ".join(_tt(t) for t in sd["tags"]) + f"</h2><div class='g{len(sd['tags'])}'>" + "".join(
                f"<div><h3>{_tt(t)}</h3>" + img(base / f"HM_RESULTS_{t}" / f"{qf[q]}_POSTERIOR_ENSEMBLE_{q}.png", width=1000) + "</div>"
                for t in sd["tags"] if (base / f"HM_RESULTS_{t}" / f"{qf[q]}_POSTERIOR_ENSEMBLE_{q}.png").exists()) + "</div>"
        for q in ("WOPR", "WWPR", "WGPR"):
            fs = [(t, base / f"HM_RESULTS_{t}" / "PERCENTILE" / f"{q}.png") for t in sd["tags"]]
            if any(f.exists() for _, f in fs):
                b += f"<h2>{q}: P10 / P50 / P90 members, " + " | ".join(_tt(t) for t, _ in fs) + f"</h2><div class='g{len(fs)}'>" + "".join(
                    f"<div><h3>{_tt(t)}</h3>" + (img(f, width=1000) if f.exists() else "<p class='muted'>not made</p>") + "</div>" for t, f in fs) + "</div>"
        for f_, lab in (("alpha.png", "aREKI step size alpha per iteration"), ("Cost_Function.png", "Cost function per iteration")):
            b += f"<h2>{lab}, " + " | ".join(_tt(t) for t in sd["tags"]) + f"</h2><div class='g{len(sd['tags'])}'>" + "".join(
                f"<div><h3>{_tt(t)}</h3>" + img(base / f"HM_RESULTS_{t}" / f_, width=1000) + "</div>"
                for t in sd["tags"] if (base / f"HM_RESULTS_{t}" / f_).exists()) + "</div>"
    for t in tags:
        HM = base / f"HM_RESULTS_{t}"
        b += f"<h1>History match: {html.escape(name.get(t, t))}</h1>" + _hm_body()
    HM = keep
    return write("hm", page("Norne history matching", b))


BUILD = {"train": build_train, "compare": build_compare, "allsteps": build_allsteps, "hm": build_hm}

# ── well models (moe_ccr.py) ────────────────────────────────────────────────────────────────────
ML = SUR / "ML_MACHINE"
LOG = HERE / "norne110.log"


def _pie(path, labels, values, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(values, labels=[f"{l} ({v})" for l, v in zip(labels, values)], autopct="%1.0f%%", startangle=90,
           colors=plt.get_cmap("jet")([0.15, 0.85, 0.5, 0.3, 0.7][:len(values)]), wedgeprops=dict(edgecolor="white"))
    ax.set_title(title)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return path


WM = HERE / "well_models_110"
QNAME = {"WOPR": "Oil rate WOPR (sm3/day)", "WWPR": "Water rate WWPR (sm3/day)", "WGPR": "Gas rate WGPR (sm3/day)"}


def _wm_colours(names):
    """A distinct colour per candidate (no red: red is NVRS-CUDA); the hybrid black."""
    import matplotlib.pyplot as plt
    pal = [c for i, c in enumerate(plt.get_cmap("tab20").colors) if i not in (6, 7)]  # tab20 6, 7 are reds
    out, j = {}, 0
    for n in names:
        if n.startswith("HYBRID"):
            out[n] = "black"
        else:
            out[n] = pal[j % len(pal)]; j += 1
    return out


def _well_panels(names, preds, Y, wells, member, col, fd, label=None):
    """One 5 x 5 figure per quantity: a subplot per producer, the 12 well models (colours, the
    hybrid black dashed) against NVRS-CUDA (red), one held-out member."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    n_pr = len(wells); T = Y.shape[1]; t = np.arange(1, T + 1)
    out = []
    for q, qn in enumerate(("WOPR", "WWPR", "WGPR")):
        fig, axs = plt.subplots(5, 5, figsize=(22, 19))
        for w in range(25):
            ax = axs.flat[w]
            if w >= n_pr:
                ax.axis("off")
                continue
            c = q * n_pr + w
            for n in names:
                hy = n.startswith("HYBRID")
                ax.plot(t, preds[n][member, :, c], color=col[n], lw=2.2 if hy else 1.1, ls="--" if hy else "-",
                        zorder=3 if hy else 2)
            ax.plot(t, Y[member, :, c], color="red", lw=2.6, zorder=4)
            ax.set_title(wells[w], fontsize=11, fontweight="bold")
            ax.tick_params(labelsize=7); ax.grid(alpha=0.3)
            if w % 5 == 0:
                ax.set_ylabel(qn, fontsize=9)
            if w >= 20 or w + 5 >= n_pr:
                ax.set_xlabel("report step", fontsize=8)
        hand = [Line2D([], [], color="red", lw=2.6, label="NVRS-CUDA (true)")] + [
            Line2D([], [], color=col[n], lw=2.2 if n.startswith("HYBRID") else 1.4,
                   ls="--" if n.startswith("HYBRID") else "-", label=n) for n in names]
        axs.flat[24].legend(handles=hand, loc="center", fontsize=10, frameon=True, title="Well model")
        fig.suptitle(f"{QNAME[qn]} per producer: 11 well models and the hybrid against NVRS-CUDA (red), "
                     f"held-out member {member if label is None else label}", fontsize=15)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        p = fd / f"wm_panel_{qn}.png"
        fig.savefig(p, dpi=75); plt.close(fig)
        out.append((qn, p))
    return out


def _perwell_block(fd):
    """Per-well well models (one model for every well, so new wells can be placed): held-out members
    and leave-wells-out errors, from train_well_perwell.py."""
    jf = WM / "perwell.json"
    if not jf.exists():
        return ""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = json.loads(jf.read_text())
    names = list(r["heldout"]) + ["PW-HYBRID"]
    use_r2 = "heldout_R2" in r  # R2 in % (older runs: relative L2 error)
    K_HO, K_LWO = ("heldout_R2", "leave_wells_out_R2") if use_r2 else ("heldout", "leave_wells_out")
    sc = 100.0 if use_r2 else 1.0
    get = lambda n, k: [sc * v for v in (r["hybrid"][k] if n == "PW-HYBRID" else r[k][n])]  # noqa: E731
    fmt = "{:.1f}" if use_r2 else "{:.3f}"
    Q = ("WOPR", "WWPR", "WGPR")
    # surrogate-state scores (the states placement runs on; the hybrid is chosen on them when present)
    sur = use_r2 and "leave_wells_out_sur_R2" in r and "leave_wells_out_sur_R2" in r["hybrid"]
    names = [nm for nm in names if not sur or nm == "PW-HYBRID" or nm in r["heldout_sur_R2"]]
    rows = "".join(f"<tr{WIN if n == 'PW-HYBRID' else ''}><td>{html.escape(n)}</td>" +
                   "".join(f"<td>{fmt.format(v)}</td>" for v in get(n, K_HO)) +
                   "".join(f"<td>{fmt.format(v)}</td>" for v in get(n, K_LWO)) +
                   ("".join(f"<td>{fmt.format(v)}</td>" for v in get(n, "heldout_sur_R2")) +
                    "".join(f"<td>{fmt.format(v)}</td>" for v in get(n, "leave_wells_out_sur_R2")) if sur else "") +
                   "</tr>" for n in names)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    x = np.arange(len(names))
    for q in range(3):
        axs[q].bar(x - 0.2, [get(n, K_HO)[q] for n in names], 0.4, label="held-out members, known wells", color="tab:blue")
        axs[q].bar(x + 0.2, [get(n, K_LWO)[q] for n in names], 0.4, label="wells never seen", color="tab:orange")
        axs[q].set_xticks(x); axs[q].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        axs[q].set_title(f"{Q[q]}: " + ("R2 (%)" if use_r2 else "relative L2 error"))
        if use_r2:
            axs[q].set_ylim(min(0, min(get(n, K_LWO)[q] for n in names) - 5), 105); axs[q].grid(axis="y", alpha=0.3)
    axs[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fd / "wm_perwell.png", dpi=80, bbox_inches="tight"); plt.close(fig)
    pq = r["hybrid"]["per_quantity"]
    return ("<h2>Per-well well models: any well location</h2><p class='note'>One model shared by every well, "
            "fed only that well's own inputs (states and rock at its completion cells, its rate target, open or "
            "shut), so a new well in well placement is just a new row. \"Wells never seen\": fitted without "
            f"those producers (4 folds: {'; '.join(', '.join(f) for f in r['folds'])}) and scored on held-out members. "
            "The per-well hybrid takes, per quantity, the model with the lowest error on wells never seen: "
            + ", ".join(f"<b>{q}</b> {html.escape(m)}" for q, m in pq.items()) + ".</p>"
            "<table><tr><th>Model</th>" + "".join(f"<th>{q} held-out{' R2 %' if use_r2 else ''}</th>" for q in Q) +
            "".join(f"<th>{q} wells never seen{' R2 %' if use_r2 else ''}</th>" for q in Q) +
            ("".join(f"<th>{q} held-out, surrogate states R2 %</th>" for q in Q) +
             "".join(f"<th>{q} wells never seen, surrogate states R2 %</th>" for q in Q) if sur else "") +
            "</tr>" + rows + "</table>"
            + (f"<p class='note'>First six columns: NVRS-CUDA states. The per-well hybrid is chosen on "
               f"<b>{html.escape(r.get('pick_on', 'wells never seen'))}</b>.</p>" if sur else "")
            + img(fd / "wm_perwell.png", width=1400))


def build_ccr():
    """The well-model page: the 12-way competition (11 candidates and the per-quantity hybrid) on
    the held-out members against NVRS-CUDA, and a 5 x 5 panel per quantity (every producer, the 12
    models, NVRS-CUDA in red).  Also written alone as reports/well_models_12way.html."""
    jf, hz, nf = WM / "well_model_choice.json", WM / "well_models_heldout.npz", WM / "well_model_hybrid_heldout.npz"
    if not (jf.exists() and hz.exists() and nf.exists()):
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(HERE))
    from hybrid_well_select import CANDIDATES
    r = json.loads(jf.read_text())
    z0, zh = np.load(hz), np.load(nf)
    Y = zh["Y_true"]; wells = [str(w) for w in z0["wells"]]; n_pr = len(wells)
    members = [int(m) for m in z0["members"]]
    preds = {k: z0[v] for k, v in CANDIDATES.items() if v in z0.files}
    preds["HYBRID (per quantity)"] = zh["hybrid"]
    names = list(preds)
    col = _wm_colours(names)
    fd = OUT / "_fig"; fd.mkdir(parents=True, exist_ok=True)
    Q = ("WOPR", "WWPR", "WGPR")

    def stats(P, sl):
        a, t = P[..., sl], Y[..., sl]
        return (float(np.linalg.norm(a - t) / (np.linalg.norm(t) + 1e-9)),
                float(1 - ((a - t) ** 2).sum() / (((t - t.mean()) ** 2).sum() + 1e-12)),
                float(np.sqrt(((a - t) ** 2).mean())),
                np.linalg.norm(a - t, axis=(0, 2)) / (np.linalg.norm(t, axis=(0, 2)) + 1e-9))
    S = {n: [stats(preds[n], slice(q * n_pr, (q + 1) * n_pr)) for q in range(3)] for n in names}
    pq = r["per_quantity"]
    # b = ("<p class='note'>The 11 candidate well models and the hybrid on the held-out members "
    #      f"{members[0]}-{members[-1]} (never trained on) against NVRS-CUDA. The hybrid takes the best "
    #      "candidate for each quantity and is carried to history matching, well placement and inference: "
    #      + ", ".join(f"<b>{q}</b> {html.escape(m)}" for q, m in pq.items()) + ".</p>")
    # the same facts as a table (user, 2026-12-14)
    _nc = len([n for n in names if not n.startswith("HYBRID")])
    b = ("<h2>Well-model selection</h2><table>"
         f"<tr><th>Candidates</th><td>{_nc} well models and the per-quantity hybrid</td></tr>"
         f"<tr><th>Scored on</th><td>held-out members {members[0]}-{members[-1]} (never trained on), "
         "against NVRS-CUDA</td></tr>"
         "<tr><th>Hybrid</th><td>the best candidate for each quantity</td></tr>"
         "<tr><th>Hybrid used by</th><td>history matching, well placement, inference</td></tr></table>"
         "<table><tr><th>Quantity</th><th>Chosen well model</th></tr>"
         + "".join(f"<tr><td><b>{q}</b></td><td>{html.escape(m)}</td></tr>" for q, m in pq.items()) + "</table>")
    rk = sorted(names, key=lambda n: np.mean([S[n][q][0] for q in range(3)]))
    b += (f"<h2>Competition: {_nc} well models and the hybrid</h2><table><tr><th>rank</th><th>Well model</th>" +
          "".join(f"<th>{q} rel L2</th><th>{q} R\u00b2</th><th>{q} RMSE</th>" for q in Q) + "</tr>" +
          "".join(f"<tr{WIN if n.startswith('HYBRID') else ''}>"
                  f"<td>{i + 1}</td><td><span style='display:inline-block;width:12px;height:12px;margin-right:6px;"
                  f"background:{matplotlib.colors.to_hex(col[n])}'></span>{html.escape(n)}</td>" +
                  "".join(f"<td>{S[n][q][0]:.3f}</td><td>{S[n][q][1]:.3f}</td><td>{S[n][q][2]:.0f}</td>" for q in range(3)) +
                  "</tr>" for i, n in enumerate(rk)) + "</table>")
    # bars: relative L2, R2, RMSE per quantity, the best framed
    fig, axs = plt.subplots(3, 3, figsize=(18, 13))
    for q in range(3):
        for r_, (lab, idx) in enumerate((("relative L2 error", 0), ("R\u00b2", 1), ("RMSE (sm3/day)", 2))):
            ax = axs[r_, q]
            vals = np.array([S[n][q][idx] for n in names])
            ax.bar(range(len(names)), vals, color=[col[n] for n in names])
            best = int(np.flatnonzero(vals == (vals.max() if idx == 1 else vals.min()))[-1])  # ties: the hybrid
            ax.bar([best], [vals[best]], color="none", edgecolor="red", lw=2.5)
            ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
            ax.set_title(f"{Q[q]}: {lab}"); ax.grid(axis="y", alpha=0.3)
            if idx == 1:
                ax.set_ylim(max(-1.0, vals.min() - 0.05), 1.0)
    fig.suptitle("Held-out members: 11 well models and the hybrid (red frame: best)", fontsize=14)
    fig.tight_layout(); fig.savefig(fd / "wm_comp.png", dpi=80, bbox_inches="tight"); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    for q in range(3):
        for n in names:
            hy = n.startswith("HYBRID")
            axs[q].plot(np.arange(1, Y.shape[1] + 1), S[n][q][3], color=col[n], lw=2.4 if hy else 1.2,
                        ls="--" if hy else "-", label=n)
        axs[q].set_title(f"{Q[q]}: relative error per report step"); axs[q].set_xlabel("report step"); axs[q].grid(alpha=0.3)
    axs[2].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout(); fig.savefig(fd / "wm_steps.png", dpi=80, bbox_inches="tight"); plt.close(fig)
    b += img(fd / "wm_comp.png", width=1400) + img(fd / "wm_steps.png", width=1400)
    # 5 x 5 panels, one per quantity
    member = 0
    panels = _well_panels(names, preds, Y, wells, member, col, fd, label=members[member])
    pb = "".join(f"<h2>{QNAME[qn]}: every producer, held-out member {members[member]}</h2>" + img(p, width=1500)
                 for qn, p in panels)
    b += pb
    b += _perwell_block(fd)
    write("well_models_12way", page("Norne well models: 12-way per producer",
                                    f"<p class='note'>Held-out member {members[member]}; NVRS-CUDA in red.</p>" + pb))
    return write("ccr", page("Norne well models", b))


# ── simulate (OPM Flow vs NVRS-CUDA, compare.py) ────────────────────────────────────────────────
def shrink_html(src, dst, width=1400, gif_width=900):
    """A copy of a compare.py report with every embedded PNG re-encoded as JPEG (at most width px)
    and every GIF downscaled, so the page is a fraction of the size."""
    from PIL import Image, ImageSequence
    h = Path(src).read_text(encoding="utf-8", errors="ignore")

    def png(m):
        try:
            im = Image.open(io.BytesIO(base64.b64decode(m.group(1)))).convert("RGB")
            if im.width > width:
                im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80, optimize=True)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        except Exception:
            return m.group(0)

    def gif_(m):
        try:
            g = Image.open(io.BytesIO(base64.b64decode(m.group(1))))
            fr = [f.convert("RGB") for f in ImageSequence.Iterator(g)]
            if len(fr) > 60:
                idx = sorted({round(i * (len(fr) - 1) / 59) for i in range(60)})
                fr = [fr[i] for i in idx]
            fr = [f.resize((gif_width, round(f.height * gif_width / f.width)), Image.LANCZOS) if f.width > gif_width else f
                  for f in fr]
            fr = [f.quantize(colors=128, method=Image.MEDIANCUT, dither=Image.NONE) for f in fr]
            buf = io.BytesIO()
            fr[0].save(buf, "GIF", save_all=True, append_images=fr[1:], duration=g.info.get("duration", 400), loop=0, optimize=True)
            return "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode()
        except Exception:
            return m.group(0)

    h = re.sub(r"data:image/png;base64,([A-Za-z0-9+/=]+)", png, h)
    h = re.sub(r"data:image/gif;base64,([A-Za-z0-9+/=]+)", gif_, h)
    OUT.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(h, encoding="utf-8")
    print(dst, f"{Path(dst).stat().st_size / 1e6:.1f} MB (from {Path(src).stat().st_size / 1e6:.1f} MB)")
    return Path(dst)


def simulate_sources():
    runs = ROOT / "runs"
    fs = list((runs / "nvrs" / "compare").glob("compare_*.html")) + list(runs.glob("norne_wf/ablation_report/compare_*.html")) \
        + list(runs.glob("norne_orig/report/compare_*.html"))
    return sorted(fs, key=os.path.getmtime)


def build_simulate():
    fs = simulate_sources()
    if not fs:
        return None
    return shrink_html(fs[-1], OUT / "simulate.html")


# ── well placement (live movie, NPV progress, NVRS check) ──────────────────────────────────────
OPT = ROOT / "runs" / "optimise"


def _place_log():
    """GA generations and SLSQP iterations from runs/norne_wf/placement.log (PowerShell writes it UTF-16)."""
    import re
    f = ROOT / "runs" / "norne_wf" / "placement.log"
    if not f.exists():
        return [], []
    raw = f.read_bytes()
    t = raw.decode("utf-16", errors="replace") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode(errors="replace")
    t = t.replace("\x00", "")
    ga, sq, stage = [], [], ""
    for ln in t.splitlines():
        if "Stage 1" in ln:
            stage = "GA"
        elif "Stage 2" in ln:
            stage = "SQP"
        elif "Placement answer" in ln:
            stage = ""
        m = re.match(r"^\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+(\d+)/(\d+)\s+(\d+)\s+([\d.]+)\s*$", ln)
        if stage == "GA" and m:
            ga.append(dict(n=int(m[1]), best=float(m[2]), mean=float(m[3]), feas=f"{m[4]}/{m[5]}", runs=int(m[6]), mins=float(m[7])))
        m = re.match(r"^\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+(\d+)\s+(\d+)\s+(yes|no)\s+(\d+)\s+([\d.]+)\s*$", ln)
        if stage == "SQP" and m:
            sq.append(dict(n=int(m[1]), npv=float(m[2]), raw=float(m[3]), qw=int(m[4]), qi=int(m[5]), feas=m[6],
                           runs=int(m[7]), mins=float(m[8])))
    return ga, sq


def build_place():
    """Well placement page (NVRS-CUDA forward, GA then SLSQP): summary, NPV per generation / iteration, the search
    log, water against the limits, the final controls and the live movie. Values at the bar tips."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = OUT / "_fig"
    figs.mkdir(parents=True, exist_ok=True)
    chk = json.loads((OPT / "nvrs_check.json").read_text()) if (OPT / "nvrs_check.json").exists() else {}
    pj = json.loads((OPT / "placement_nvrs.json").read_text()) if (OPT / "placement_nvrs.json").exists() else {}
    if not (chk or pj or (OPT / "live.json").exists()):
        return None
    try:
        import yaml
        ec = (yaml.safe_load((ROOT / "runs" / "norne_wf" / "placement.yaml").read_text()) or {}).get("optimisation", {})
    except Exception:
        ec = {}
    W, I = float(ec.get("water_treatment_capacity", 9500.0)), float(ec.get("injection_capacity", 14300.0))
    ga, sq = _place_log()
    info = chk.get("nvrs_info", {})
    b = ""
    tr = lambda k, v: f"<tr><td>{html.escape(k)}</td><td style='text-align:right'>{html.escape(v)}</td></tr>"  # noqa: E731
    rows = []
    if chk.get("nvrs_npv") is not None:
        rows.append(tr("NPV", f"{chk['nvrs_npv'] / 1e6:,.1f} M$"))
    if info:
        rows += [tr("within the water limits", "yes" if info.get("feasible") else "no"),
                 tr("revenue", f"{info['revenue'] / 1e6:,.1f} M$"), tr("water cost", f"{info['water_cost'] / 1e6:,.1f} M$"),
                 tr("penalty", f"{info['penalty'] / 1e6:,.1f} M$"), tr("well cost", f"{info['capex'] / 1e6:,.1f} M$"),
                 tr("peak water produced / limit", f"{info['max_water_prod']:,.0f} / {W:,.0f} sm3/day"),
                 tr("peak water injected / limit", f"{info['max_water_inj']:,.0f} / {I:,.0f} sm3/day")]
    if pj:
        rows += [tr("found by", str(pj.get("best_stage", ""))), tr("SLSQP stopped", str(pj.get("stop", ""))),
                 tr("NVRS-CUDA runs", f"{pj.get('nvrs_runs', 0)} (mean {pj.get('run_seconds_mean', 0):.0f} s each)"),
                 tr("wall clock", f"{pj.get('minutes', 0):.1f} min"),
                 tr("GPUs", f"{', '.join(map(str, pj.get('gpus', [])))} ({pj.get('slots_per_gpu', '')} runs per GPU at once)")]
    if chk.get("forward"):  # the competition: a forecast searches, NVRS-CUDA runs the final plan of each entrant
        rows += [tr("search by", str(chk["forward"])),
                 tr("NPV the search expected", f"{float(chk.get('optimiser_npv') or 0) / 1e6:,.1f} M$"),
                 tr("NVRS-CUDA runs", f"{chk.get('nvrs_runs', 1)} (the final plan of each entrant)")]
    else:
        rows.append(tr("forward model", "NVRS-CUDA, every plan (history wells kept)"))
    b += "<h2>Placement answer (an NVRS-CUDA result)</h2><table>" + "".join(rows) + "</table>"
    if any(k in str(chk.get("forward", "")).lower() for k in ("per-well", "analytical")):
        b += ("<p>Use the NVRS-CUDA NPV. The search expects more, because its pressures and saturations are those of the "
              "matched model with the field's own wells: a new well does not drain the oil around it there. For a final "
              "plan, search with NVRS-CUDA itself (runs/norne_wf/placement_nvrs.py).</p>")

    if ga or sq:
        lab = [f"GA {g['n']}" for g in ga] + [f"SQP {q['n']}" for q in sq]
        val = [g["best"] for g in ga] + [q["npv"] for q in sq]
        fig, ax = plt.subplots(figsize=(10, 3.8))
        bb = ax.bar(range(len(val)), val, color=["0.6"] * len(ga) + ["#1f5fbf"] * len(sq))
        ax.bar_label(bb, fmt="%.1f", fontsize=9, padding=2)
        ax.set_xticks(range(len(val))); ax.set_xticklabels(lab)
        ax.set_ylabel("best NPV, M$"); ax.set_ylim(min(0, min(val)) * 1.1, max(val) * 1.15)
        ax.set_title("Best plan after each GA generation (grey) and SLSQP iteration (blue)")
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(figs / "place_npv.png", dpi=90, bbox_inches="tight"); plt.close(fig)
        b += "<h2>Real-time decisions: NPV of the best plan</h2>" + img(figs / "place_npv.png", width=1000)
        b += ("<h3>Stage 1, locations (GA)</h3><table><tr><th>gen</th><th>best NPV, M$</th><th>mean NPV, M$</th>"
              "<th>feasible</th><th>runs</th><th>min</th></tr>"
              + "".join(f"<tr><td>{g['n']}</td><td>{g['best']:,.1f}</td><td>{g['mean']:,.1f}</td><td>{g['feas']}</td>"
                        f"<td>{g['runs']}</td><td>{g['mins']:.1f}</td></tr>" for g in ga) + "</table>")
        b += ("<h3>Stage 2, rates (SLSQP)</h3><table><tr><th>iter</th><th>NPV, M$</th><th>peak water produced</th>"
              "<th>peak water injected</th><th>feasible</th><th>runs</th><th>min</th></tr>"
              + "".join(f"<tr><td>{q['n']}</td><td>{q['npv']:,.1f}</td><td>{q['qw']:,}</td><td>{q['qi']:,}</td>"
                        f"<td>{q['feas']}</td><td>{q['runs']}</td><td>{q['mins']:.1f}</td></tr>" for q in sq) + "</table>")
        if sq:
            x = np.arange(len(sq)); w = 0.38
            fig, ax = plt.subplots(figsize=(8, 3.6))
            b1 = ax.bar(x - w / 2, [q["qw"] for q in sq], w, color="#2e7d32", label="water produced")
            b2 = ax.bar(x + w / 2, [q["qi"] for q in sq], w, color="#1f5fbf", label="water injected")
            ax.bar_label(b1, fmt="%.0f", fontsize=9, padding=2); ax.bar_label(b2, fmt="%.0f", fontsize=9, padding=2)
            ax.axhline(W, color="#2e7d32", ls="--", lw=1); ax.axhline(I, color="#1f5fbf", ls="--", lw=1)
            ax.text(len(sq) - 0.5, W, f"limit {W:,.0f}", ha="right", va="bottom", color="#2e7d32", fontsize=9)
            ax.text(len(sq) - 0.5, I, f"limit {I:,.0f}", ha="right", va="bottom", color="#1f5fbf", fontsize=9)
            ax.set_xticks(x); ax.set_xticklabels([f"SQP {q['n']}" for q in sq]); ax.set_ylim(0, 1.2 * max(I, W))
            ax.set_ylabel("peak, sm3/day"); ax.set_title("New wells' peak water against the limits")
            ax.legend(frameon=False, loc="upper left", ncol=2); ax.spines[["top", "right"]].set_visible(False)
            fig.savefig(figs / "place_water.png", dpi=90, bbox_inches="tight"); plt.close(fig)
            b += img(figs / "place_water.png", width=800)

    wl = chk.get("wells") or pj.get("wells") or []
    if chk.get("prod_orat"):  # a producer without a rate of its own runs on the forward's oil target
        wl = [{**w, "rate": w["rate"] or chk["prod_orat"]} if w["kind"] == "PROD" else w for w in wl]
    if wl:
        b += ("<h2>Final plan</h2><table><tr><th>well</th><th>type</th><th>i</th><th>j</th><th>layers</th><th>control</th></tr>"
              + "".join(f"<tr><td>{html.escape(w['name'])}</td><td>{'producer' if w['kind'] == 'PROD' else 'injector'}</td>"
                        f"<td>{w['i']}</td><td>{w['j']}</td><td>{w['k1']}-{w['k2']}</td><td>"
                        + ((f"oil target {w['rate']:,.0f} sm3/day" if w["rate"] else "the schedule's oil target")
                           + ", BHP floor 150 bar" if w["kind"] == "PROD"
                           else f"water {w['rate']:,.0f} sm3/day") + "</td></tr>" for w in wl) + "</table>")
        fig, ax = plt.subplots(figsize=(7, 3.6))
        bb = ax.bar([w["name"] for w in wl], [w["rate"] for w in wl],
                    color=["#2e7d32" if w["kind"] == "PROD" else "#1f5fbf" for w in wl])
        ax.bar_label(bb, fmt="%.0f", fontsize=9, padding=2)
        ax.set_ylabel("sm3/day"); ax.set_title("Final controls: oil targets (green), injection rates (blue)")
        ax.set_ylim(0, 1.15 * max(w["rate"] for w in wl)); ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(figs / "place_rates.png", dpi=90, bbox_inches="tight"); plt.close(fig)
        b += img(figs / "place_rates.png", width=700)

    live = OPT / "live.json"
    if live.exists():
        d = json.loads(live.read_text())
        fr = d.get("frames", [])
        if fr:
            m = np.array([[np.nan if v is None else v for v in row] for row in d["map"]], float)
            frames = []
            for k, f in enumerate(fr):
                fig, ax = plt.subplots(figsize=(4.6, 8))
                im = ax.imshow(m, origin="lower", cmap="jet", interpolation="nearest")
                for w in f["wells"]:
                    inj = w["kind"] == "INJ"
                    # the map is 0-based, the well indices 1-based (cells i, j)
                    ax.plot(w["i"] - 1, w["j"] - 1, "^" if inj else "o", ms=10, mec="k", mfc="white")
                    ax.text(w["i"] + 0.6, w["j"] + 0.6, w["name"], fontsize=9, color="k", weight="bold",
                            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
                ax.set_title(f"{f['phase']} {f['step']}: NPV {f['npv'] / 1e6:,.1f} M$", fontsize=11)
                ax.set_xlabel("i"); ax.set_ylabel("j")
                fig.colorbar(im, ax=ax, shrink=0.6, label="column mean log10 k (mD)")
                p = figs / f"place_{k:04d}.png"
                fig.savefig(p, dpi=80, bbox_inches="tight"); plt.close(fig)
                frames.append(str(p))
            b += ("<h2>Movie: the plan as the optimiser decides</h2>"
                  + gif(frames, 420, 60, 700, cap=f"{len(frames)} decisions, the best plan after each GA generation and "
                                                  "SLSQP iteration; circles producers, triangles injectors, on the "
                                                  "matched model's column mean of log10 k (jet)"))
    return write("place", page("Well placement", b))


def _build_place_old():
    """The placement page before 2026-12-15 (generic optimiser output), kept."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    live = OPT / "live.json"
    b = ""
    figs = OUT / "_fig"
    figs.mkdir(parents=True, exist_ok=True)
    if live.exists():
        d = json.loads(live.read_text())
        fr = d.get("frames", [])
        b += (f"<p class='note'>Optimiser {html.escape(str(d.get('optimiser')))}, status {html.escape(str(d.get('status')))}: "
              f"{len(fr)} decisions recorded (the best plan of every generation / iteration).</p>")
        if fr:
            npv = [f["npv"] / 1e6 for f in fr]
            fig, ax = plt.subplots(figsize=(9, 3.6))
            ax.plot(range(1, len(npv) + 1), npv, "-o", ms=3, color="#1a4f7a")
            ph = [f["phase"] for f in fr]
            for i in range(1, len(ph)):
                if ph[i] != ph[i - 1]:
                    ax.axvline(i + 0.5, color="#b33", ls="--", lw=1)
                    ax.text(i + 0.6, min(npv), ph[i], color="#b33", fontsize=9)
            ax.set_xlabel("decision"); ax.set_ylabel("NPV, M$"); ax.set_title("NPV of the best plan, decision by decision"); ax.grid(alpha=.3)
            fig.savefig(figs / "place_npv.png", dpi=90, bbox_inches="tight"); plt.close(fig)
            b += "<h2>Real-time decisions: NPV of the best plan</h2>" + img(figs / "place_npv.png", width=1000)
            m = np.array([[np.nan if v is None else v for v in row] for row in d["map"]], float)
            frames = []
            idx = sorted({round(i * (len(fr) - 1) / max(1, min(60, len(fr)) - 1)) for i in range(min(60, len(fr)))})
            for k in idx:
                f = fr[k]
                fig, ax = plt.subplots(figsize=(6.4, 6.4 * d["ny"] / max(d["nx"], 1) if d["ny"] < 2 * d["nx"] else 8))
                ax.imshow(m, origin="lower", cmap="jet", interpolation="nearest")
                for w in f["wells"]:
                    inj = w["kind"] == "INJ"
                    ax.plot(w["i"], w["j"], "v" if inj else "o", ms=9, mec="white", mfc="#1f4fff" if inj else "#ff2020")
                    ax.text(w["i"] + 0.8, w["j"] + 0.8, w["name"], fontsize=7, color="white", weight="bold")
                ax.set_title(f"{f['phase']} step {f['step']}: NPV {f['npv'] / 1e6:.1f} M$", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
                p = figs / f"place_{k:04d}.png"
                fig.savefig(p, dpi=80, bbox_inches="tight"); plt.close(fig)
                frames.append(str(p))
            b += ("<h2>Movie: the plan as the optimiser decides</h2><p class='muted'>Top view, log10 of the mean "
                  "permeability (jet); red circles producers, blue triangles injectors.</p>" + gif(frames, 700, 60, 350))
            last = fr[-1]["wells"]
            kinds = [sum(w["kind"] != "INJ" for w in last), sum(w["kind"] == "INJ" for w in last)]
            b += "<h2>Final plan</h2>" + img(_pie(figs / "place_pie.png", ["producers", "injectors"], kinds, "Wells in the best plan"), width=420)
            rates = [w["rate"] for w in last if w["kind"] == "INJ"]
            if rates:
                fig, ax = plt.subplots(figsize=(6, 3.4))
                ax.hist(rates, bins=min(10, len(rates)), color="#1a4f7a", edgecolor="white")
                ax.set_xlabel("injection rate"); ax.set_ylabel("wells"); ax.set_title("Injection rates in the best plan")
                fig.savefig(figs / "place_rates.png", dpi=90, bbox_inches="tight"); plt.close(fig)
                b += img(figs / "place_rates.png", width=700)
    chk = OPT / "nvrs_check.json"
    if chk.exists():
        c = json.loads(chk.read_text())
        b += ("<h2>Best plan checked in NVRS-CUDA</h2><table><tr><th>Quantity</th><th>Value</th></tr>"
              + "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
                        for k, v in c.items() if not isinstance(v, (list, dict))) + "</table>")
        if c.get("wells"):
            b += ("<table><tr><th>Well</th><th>Type</th><th>i</th><th>j</th><th>Layers</th><th>Rate</th></tr>"
                  + "".join(f"<tr><td>{html.escape(w['name'])}</td><td>{w['kind']}</td><td>{w['i']}</td><td>{w['j']}</td>"
                            f"<td>{w['k1']}-{w['k2']}</td><td>{w.get('rate', '')}</td></tr>" for w in c["wells"]) + "</table>")
    for r in sorted(OPT.glob("result*.json"), key=os.path.getmtime):
        try:
            c = json.loads(r.read_text())
        except ValueError:
            continue
        hist = c.get("history") or c.get("npv_history")
        if isinstance(hist, list) and hist and all(isinstance(v, (int, float)) for v in hist):
            fig, ax = plt.subplots(figsize=(8, 3.2))
            ax.plot(np.asarray(hist) / 1e6, color="#1a4f7a"); ax.set_title(r.stem); ax.set_ylabel("NPV, M$"); ax.grid(alpha=.3)
            fig.savefig(figs / f"{r.stem}.png", dpi=90, bbox_inches="tight"); plt.close(fig)
            b += img(figs / f"{r.stem}.png", width=900)
    if not b:
        return None
    return write("place", page("Well placement", b))


BUILD.update({"ccr": build_ccr, "simulate": build_simulate, "place": build_place})


# ── out-of-time inference (oot_extrapolate.py, 2026-12-15) ─────────────────────────────────────────
def _oot_r2l2_dual(d, dd, last):
    """The Compare tab's accuracy-over-time graph for both oil sources on one figure (2026-12-15, user): R2 (top)
    and L2 accuracy (bottom) of pressure, water, oil and gas at every report step on ACTNUM, with the Compare
    tab's formula (compare/sequential/misc_model.compute_metrics); oil network solid, oil = 1 - Sw - Sg dashed,
    black dashed line at the end of the trained range.  Cached as r2l2_dual.png in the member's folder."""
    out = d / "r2l2_dual.png"
    if out.exists() and out.stat().st_mtime > max((d / "states.npz").stat().st_mtime, (dd / "states.npz").stat().st_mtime):
        return out
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def cm(y, p_):
        t = np.sum((y - y.mean()) ** 2)
        r = np.sum((y - p_) ** 2)
        return 1 - r / t, 1 - np.sqrt(r) / np.sqrt(t)
    act = None
    an = SUR / "simulator_data" / "actnum.out"
    curves = {}
    for lab_, dir_ in (("oil network", d), ("1 - Sw - Sg", dd)):
        z = np.load(dir_ / "states.npz")
        nx, ny, nz = int(z["nx"]), int(z["ny"]), int(z["nz"])
        fx = lambda a: (np.asarray(a, np.float32).reshape(a.shape[0], nx, ny, nz) if np.asarray(a).ndim == 2  # noqa: E731
                        else (np.moveaxis(np.asarray(a, np.float32), 1, -1) if np.asarray(a).shape[1:] == (nz, nx, ny)
                              else np.asarray(a, np.float32)))
        if act is None:
            act = np.reshape(np.genfromtxt(an, dtype=float), (nx, ny, nz), "F") > 0
        days = np.asarray(z["days"], float)
        T = {k: fx(z[f"{k}_true"]) for k in ("pressure", "water", "gas")}
        T["oil"] = fx(z["oil_true"]) if "oil_true" in z.files else np.clip((T["pressure"] > 0) * (1 - T["water"] - T["gas"]), 0, 1)
        res = {}
        for k in ("pressure", "water", "oil", "gas"):
            Pk = fx(z[f"{k}_pred"])
            res[k] = np.array([cm(T[k][i][act].astype(float), Pk[i][act].astype(float)) for i in range(len(days))])
        curves[lab_] = (days, res)
    clr = {"pressure": "#C0392B", "water": "#2471A3", "oil": "#1E8449", "gas": "#D68910"}
    ttl = {"pressure": "Pressure", "water": "Water Saturation", "oil": "Oil Saturation", "gas": "Gas Saturation"}
    fig, axs = plt.subplots(2, 4, figsize=(18, 9), constrained_layout=True)
    for c, k in enumerate(("pressure", "water", "oil", "gas")):
        for r, met in enumerate(("R\u00b2", "L\u00b2")):
            ax = axs[r, c]
            for lab_, ls in (("oil network", "-"), ("1 - Sw - Sg", "--")):
                dys, res = curves[lab_]
                ax.plot(dys, res[k][:, r], ls, color=clr[k], lw=2.0 if ls == "-" else 1.6, marker="o" if ls == "-" else None,
                        ms=3.5, markeredgecolor="white", markeredgewidth=0.6,
                        label=f"oil {lab_}: mean {np.nanmean(res[k][:, r]):.3f}")
            ax.axvline(last, color="black", ls="--", lw=1.6)
            ax.set_title(ttl[k], fontsize=13, fontweight="bold")
            ax.set_xlabel("Time (days)", fontsize=11, fontweight="bold")
            ax.set_ylabel(met, fontsize=11, fontweight="bold")
            ax.grid(True, ls="--", lw=0.6, alpha=0.45, color="#AAAAAA")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="lower left", fontsize=8.5)
    fig.suptitle(f"PhysicsNeMo vs NVRS-CUDA, accuracy over time: oil from the oil network (solid) and oil = 1 - Sw - Sg "
                 f"(dashed); black line day {last:g}, inside | extrapolation", fontsize=14, fontweight="bold", color="#1A5276")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def _oot_rank_dual(d, dd, j, jd, rank, name_of):
    """The ranking bar chart with both oil sources (2026-12-15, user): per model and rate, R2 past the trained
    range with oil from the oil network (solid) and oil = 1 - Sw - Sg (hatched), inside as black ticks; rows in
    the order of the table (ranked on N).  Cached as ranking_dual.png."""
    out = d / "ranking_dual.png"
    if out.exists() and out.stat().st_mtime > max((d / "oot.json").stat().st_mtime, (dd / "oot.json").stat().st_mtime):
        return out
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    clr = {"WOPR": "#2CA02C", "WWPR": "#1F77B4", "WGPR": "#D62728"}
    lab = {"WOPR": "oil", "WWPR": "water", "WGPR": "gas"}
    n = len(rank)
    fig, ax = plt.subplots(figsize=(13, 0.95 * n + 1.6), constrained_layout=True)
    cl = lambda v: float(np.clip(100 * v, -100, 100)) if v is not None else np.nan  # noqa: E731
    h = 0.13
    for i, k in enumerate(rank):
        y0 = n - 1 - i
        r, rd = j["scores"][k], jd["scores"].get(k, {})
        for qi, q in enumerate(("WGPR", "WWPR", "WOPR")):
            yy = y0 + (qi - 1) * 2.2 * h
            ax.barh(yy + h / 2, cl(r[f"{q}_R2_oot"]), height=h, color=clr[q])
            ax.barh(yy - h / 2, cl(rd.get(f"{q}_R2_oot")), height=h, color="white", edgecolor=clr[q], hatch="////", lw=0.8)
            ax.plot([cl(r[f"{q}_R2_in"])] * 2, [yy - h, yy + h], "k-", lw=1.8)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{i + 1}. {name_of(k)}  (N {100 * j['scores'][k]['score_oot']:.0f} %, "
                        f"D {100 * jd['scores'].get(k, {}).get('score_oot', float('nan')):.0f} %)" for i, k in enumerate(rank)][::-1],
                       fontsize=10)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_xlim(-100, 100)
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_xlabel("R\u00b2 against NVRS-CUDA (%), clipped to \u00b1100", fontsize=11)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    hd = [Patch(color=clr[q], label=f"{lab[q]} past, oil network (N)") for q in ("WOPR", "WWPR", "WGPR")]
    hd += [Patch(facecolor="white", edgecolor="0.3", hatch="////", label="past, oil = 1 - Sw - Sg (D)"),
           Line2D([0], [0], color="k", lw=1.8, label="inside the trained range (N)")]
    ax.legend(handles=hd, loc="lower left", fontsize=9)
    ax.set_title(f"Well models on R\u00b2 past day {j['last_trained_day']:g} (to day {j['end_day']:g}), member {j['member']}: "
                 f"oil network (solid) and 1 - Sw - Sg (hatched)", fontsize=12)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def build_oot():
    """Out-of-time page (2026-12-15, user: all 10 held-out members, not the newest one): the pooled tables once,
    then one section per member, each opening on click."""
    # runs = sorted((SUR / "RESULTS" / "OOT").glob("oot_d*_m*/oot.json"), key=os.path.getmtime)
    O_ = SUR / "RESULTS" / "OOT"
    runs = []
    for f in O_.glob("oot_d*_m*/oot.json"):
        m = f.parent.name.split("_m")[-1]
        if m.isdigit():
            runs.append((int(m), f))
    if not runs:
        return None
    end = json.loads(max(runs, key=lambda x: x[1].stat().st_mtime)[1].read_text())["end_day"]
    runs = sorted((m, f) for m, f in runs if json.loads(f.read_text())["end_day"] == end)
    parts = []
    for i, (m, f) in enumerate(runs):
        sec = _oot_page(f.parent, json.loads(f.read_text()), member_only=i > 0)
        if i == 0:
            k = sec.find(f"<h2>Member {m}</h2>")
            head, sec = (sec[:k], sec[k:]) if k >= 0 else ("", sec)
            parts.append(head)
        sec = sec.replace(f"<h2>Member {m}</h2>", "", 1)
        parts.append(f"<details><summary><b>Member {m}</b> (click to open)</summary>{sec}</details>")
    return write("oot", page("Norne: out-of-time inference", "".join(parts)))


def _oot_page(d, j, member_only=False):
    """One member's out-of-time section (with the pooled tables in front unless member_only): the well models
    ranked on extrapolation, the states' R2 against time, the field maps and every report step of the rates."""
    sc, rank, last = j["scores"], j["ranking"], j["last_trained_day"]
    pc = lambda v: "" if v is None or v != v else f"{100 * v:.1f}"  # noqa: E731
    sys.path.insert(0, str(HERE))
    from oot_pool import name_of
    pooled = SUR / "RESULTS" / "OOT" / f"pooled_d{j['end_day']:g}.json"
    pb = ""
    # if pooled.exists():
    if pooled.exists() and not member_only:
        P = json.loads(pooled.read_text())
        S, Qs = P["scores"], ("WOPR", "WWPR", "WGPR")
        pb += (f"<h2>Well models out of time, held-out members {', '.join(map(str, P['members']))}</h2>"
               f"<p>Scored as the Well-models competition: the rows of every member pooled ({P['n_rows_inside']} inside, "
               f"{P['n_rows_past']} past day {last:g}), relative L2, R<sup>2</sup> and RMSE per rate against NVRS-CUDA, "
               f"on the surrogate's states. <b>Inside</b> is the competition's own test; <b>past</b> is every anchor step "
               f"after day {last:g}.</p>")
        # oil source, pooled over the held-out members both ways (oil_pick.py, 2026-12-15)
        _os = OOT_DIR / "oil_source.json" if "OOT_DIR" in globals() else None
        _os = _os if (_os and _os.exists()) else (HERE.parents[1] / "surrogate" / "RESULTS" / "OOT" / "oil_source.json")
        if _os.exists():
            try:
                _o = json.loads(_os.read_text())
                pb += ("<h2>Oil source: oil network against 1 &minus; Sw &minus; Sg</h2><p>Every held-out member run out of "
                       "time both ways and pooled like the competition (" + str(len(_o.get("members_head", []))) + " and "
                       + str(len(_o.get("members_derived", []))) + " members). For each oil source the best ML combo (per rate, the "
                       "best mean of inside and past R<sup>2</sup>); the hybrid is the better combo with its oil source: <b>"
                       + ("1 &minus; Sw &minus; Sg" if _o["winner"] == "derived" else "oil network") + "</b>.</p>"
                       + "".join(f"<p><b>{lab}</b>: " + ", ".join(f"{q} {html.escape(m)}" for q, m in (c or {}).items())
                                 + (f", mean R<sup>2</sup> {v:.3f}" if v is not None else "") + "</p>"
                                 for lab, c, v in (("oil network", _o.get("combo_head"), _o.get("score_head")),
                                                   ("1 &minus; Sw &minus; Sg", _o.get("combo_derived"), _o.get("score_derived"))))
                       + "<p><table><tr><th rowspan=2>Well model</th><th rowspan=2>rate</th><th colspan=2>oil network</th>"
                       "<th colspan=2>oil = 1 &minus; Sw &minus; Sg</th></tr><tr><th>R<sup>2</sup> inside</th><th>R<sup>2</sup> past</th>"
                       "<th>R<sup>2</sup> inside</th><th>R<sup>2</sup> past</th></tr>")
                for nm, v in _o["head"].items():
                    if nm not in _o["derived"]:
                        continue
                    for q in ("WOPR", "WWPR", "WGPR"):
                        a_, b_ = v[q], _o["derived"][nm][q]
                        sty = " style='background:#d5f5e3'" if nm.startswith("HYBRID") else ""
                        pb += (f"<tr{sty}><td>{html.escape(nm)}</td><td>{q}</td><td>{pc(a_['R2_in'])}</td><td><b>{pc(a_['R2_past'])}</b></td>"
                               f"<td>{pc(b_['R2_in'])}</td><td><b>{pc(b_['R2_past'])}</b></td></tr>")
                pb += "</table>"
            except Exception:
                pass
        # what the hybrid is (user, 2026-12-15)
        try:
            _pq = json.loads((WM / "well_model_choice.json").read_text())["per_quantity"]
            # pb += ("<p class='note'><b>HYBRID (per quantity)</b> is not a separate model. It is the well model the "
            #        "history match, placement and inference use: ...")
            # 2026-12-15 (user): two combos exist; say which one each HM uses
            _ai = {}
            try:
                _ai = json.loads((WM / "well_model_choice_oot_ai.json").read_text())
            except Exception:
                pass
            pb += ("<p class='note'><b>HYBRID (per quantity)</b> is the competition's hybrid: for each rate, the candidate "
                   "that scored best <i>inside</i> the trained range on the held-out members ("
                   + ", ".join(f"<b>{q}</b> {html.escape(m)}" for q, m in _pq.items())
                   + "). Its rows here are the rates the inference chain produced, out of time. It is the well model of "
                   "the <b>inside-only</b> history match.")
            if _ai.get("per_quantity"):
                pb += (" The <b>AI combo</b> is picked on the mean of inside and past R<sup>2</sup> with the better oil "
                       "source (" + ", ".join(f"<b>{q}</b> {html.escape(m)}" for q, m in _ai["per_quantity"].items())
                       + f", oil {'1 - Sw - Sg' if _ai.get('oil_source') == 'derived' else 'from the oil network'}); "
                       "it is the well model of the <b>AI</b> history match. Placement uses the well model of whichever "
                       "history match has the lowest NVRS-CUDA RMSE.")
            pb += "</p>"
        except Exception:
            pass
        ck = P.get("check_vs_competition") or {}
        if ck:
            dmax = max(abs(a - b_) for v in ck.values() for a, b_ in v.values())
            pb += (f"<p class='note'>Inside against the competition's predictions of the same members: largest R<sup>2</sup> "
                   f"difference {100 * dmax:.2f} points.</p>")
        # for part, lab in (("in", f"Inside the trained range (to day {last:g})"), ("past", f"Past day {last:g}")):
        #     rk = sorted(S, key=lambda nm: np.mean([S[nm][q][part][0] for q in Qs]))
        #     pb += (f"<h3>{lab}</h3><table><tr><th>rank</th><th>Well model</th>" +
        #            "".join(f"<th>{q} rel L2</th><th>{q} R\u00b2</th><th>{q} RMSE</th>" for q in Qs) + "</tr>" +
        #            "".join(f"<tr{WIN if nm.startswith('HYBRID') else ''}>"
        #                    f"<td>{i + 1}</td><td>{html.escape(nm)}</td>" +
        #                    "".join(f"<td>{S[nm][q][part][0]:.3f}</td><td>{S[nm][q][part][1]:.3f}</td>"
        #                            f"<td>{S[nm][q][part][2]:.0f}</td>" for q in Qs) + "</tr>"
        #                    for i, nm in enumerate(rk)) + "</table>")
        # mr = lambda nm, q: 0.5 * (S[nm][q]["in"][1] + S[nm][q]["past"][1])  # noqa: E731
        # rk = sorted(S, key=lambda nm: -np.mean([mr(nm, q) for q in Qs]))
        # pb += ("<h3>Inside and past together: R<sup>2</sup> (the HM combos are picked on the mean)</h3><table><tr>"
        #        "<th>Well model</th>" + "".join(f"<th>{q} inside</th><th>{q} past</th><th>{q} mean</th>" for q in Qs) + "</tr>" +
        #        "".join(f"<tr><td>{html.escape(nm)}</td>" + "".join(
        #            f"<td>{S[nm][q]['in'][1]:.3f}</td><td>{S[nm][q]['past'][1]:.3f}</td><td><b>{mr(nm, q):.3f}</b></td>"
        #            for q in Qs) + "</tr>" for nm in rk) + "</table>")
        # for tag, pq in (P.get("picks") or {}).items():
        #     pb += (f"<p><b>{'AI' if tag == 'ai' else 'Analytical'} combo:</b> " +
        #            ", ".join(f"{q} {html.escape(m)}" for q, m in pq.items()) + "</p>")
        # 2026-12-15 (user): every pooled table dual, N = oil from the oil network, D = oil = 1 - Sw - Sg
        _pd = SUR / "RESULTS" / "OOT" / f"pooled_d{j['end_day']:g}_oil_derived.json"
        PD = json.loads(_pd.read_text()) if _pd.exists() else None
        SD = PD["scores"] if PD else {}
        if PD:
            pb += (f"<p class='note'>Each table below gives <b>N</b> (oil from the oil network) next to <b>D</b> "
                   f"(oil = 1 &minus; Sw &minus; Sg), every held-out member run both ways (D members "
                   f"{', '.join(map(str, PD['members']))}). Ranked on N.</p>")
        hl = lambda nm: " style=\"font-weight:bold;background:#d6f5d6\"" if nm.startswith("HYBRID") else ""  # noqa: E731
        def _v(SS, nm, q, part, k, fmt):
            try:
                return fmt.format(SS[nm][q][part][k])
            except Exception:
                return ""
        for part, lab in (("in", f"Inside the trained range (to day {last:g})"), ("past", f"Past day {last:g}")):
            rk = sorted(S, key=lambda nm: np.mean([S[nm][q][part][0] for q in Qs]))
            if PD:
                hdr = ("<tr><th rowspan=2>rank</th><th rowspan=2>Well model</th>" +
                       "".join(f"<th colspan=2>{q} rel L2</th><th colspan=2>{q} R\u00b2</th><th colspan=2>{q} RMSE</th>" for q in Qs)
                       + "</tr><tr>" + "<th>N</th><th>D</th>" * 9 + "</tr>")
                pb += (f"<h3>{lab}</h3><table>" + hdr + "".join(
                    f"<tr{hl(nm)}><td>{i_ + 1}</td><td>{html.escape(nm)}</td>" + "".join(
                        f"<td>{_v(S, nm, q, part, k, f)}</td><td>{_v(SD, nm, q, part, k, f)}</td>"
                        for q in Qs for k, f in ((0, "{:.3f}"), (1, "{:.3f}"), (2, "{:.0f}"))) + "</tr>"
                    for i_, nm in enumerate(rk)) + "</table>")
                continue
            pb += (f"<h3>{lab}</h3><table><tr><th>rank</th><th>Well model</th>" +
                   "".join(f"<th>{q} rel L2</th><th>{q} R\u00b2</th><th>{q} RMSE</th>" for q in Qs) + "</tr>" +
                   "".join(f"<tr{WIN if nm.startswith('HYBRID') else ''}>"
                           f"<td>{i + 1}</td><td>{html.escape(nm)}</td>" +
                           "".join(f"<td>{S[nm][q][part][0]:.3f}</td><td>{S[nm][q][part][1]:.3f}</td>"
                                   f"<td>{S[nm][q][part][2]:.0f}</td>" for q in Qs) + "</tr>"
                           for i, nm in enumerate(rk)) + "</table>")
        mr = lambda nm, q: 0.5 * (S[nm][q]["in"][1] + S[nm][q]["past"][1])  # noqa: E731
        rk = sorted(S, key=lambda nm: -np.mean([mr(nm, q) for q in Qs]))
        if PD:
            mrd = lambda nm, q: 0.5 * (SD[nm][q]["in"][1] + SD[nm][q]["past"][1])  # noqa: E731
            f3 = lambda fn: (lambda *a: (f"{fn(*a):.3f}" if True else ""))  # noqa: E731
            def _g(fn, *a):
                try:
                    return f"{fn(*a):.3f}"
                except Exception:
                    return ""
            pb += ("<h3>Inside and past together: R<sup>2</sup> (the HM combos are picked on the mean)</h3><table><tr>"
                   "<th rowspan=2>Well model</th>" + "".join(f"<th colspan=2>{q} inside</th><th colspan=2>{q} past</th><th colspan=2>{q} mean</th>" for q in Qs)
                   + "</tr><tr>" + "<th>N</th><th>D</th>" * 9 + "</tr>" +
                   "".join(f"<tr{hl(nm)}><td>{html.escape(nm)}</td>" + "".join(
                       f"<td>{_v(S, nm, q, 'in', 1, '{:.3f}')}</td><td>{_v(SD, nm, q, 'in', 1, '{:.3f}')}</td>"
                       f"<td>{_v(S, nm, q, 'past', 1, '{:.3f}')}</td><td>{_v(SD, nm, q, 'past', 1, '{:.3f}')}</td>"
                       f"<td><b>{_g(mr, nm, q)}</b></td><td><b>{_g(mrd, nm, q)}</b></td>" for q in Qs) + "</tr>" for nm in rk)
                   + "</table>")
            for lab_, PP in (("N", P), ("D", PD)):
                for tag, pq in (PP.get("picks") or {}).items():
                    pb += (f"<p><b>{'AI' if tag == 'ai' else 'Analytical'} combo ({lab_}):</b> " +
                           ", ".join(f"{q} {html.escape(m)}" for q, m in pq.items()) + "</p>")
        else:
            pb += ("<h3>Inside and past together: R<sup>2</sup> (the HM combos are picked on the mean)</h3><table><tr>"
                   "<th>Well model</th>" + "".join(f"<th>{q} inside</th><th>{q} past</th><th>{q} mean</th>" for q in Qs) + "</tr>" +
                   "".join(f"<tr><td>{html.escape(nm)}</td>" + "".join(
                       f"<td>{S[nm][q]['in'][1]:.3f}</td><td>{S[nm][q]['past'][1]:.3f}</td><td><b>{mr(nm, q):.3f}</b></td>"
                       for q in Qs) + "</tr>" for nm in rk) + "</table>")
            for tag, pq in (P.get("picks") or {}).items():
                pb += (f"<p><b>{'AI' if tag == 'ai' else 'Analytical'} combo:</b> " +
                       ", ".join(f"{q} {html.escape(m)}" for q, m in pq.items()) + "</p>")
    b = (f"<p>Member {j['member']} run with the surrogate and with NVRS-CUDA to day {j['end_day']:g}: report steps "
         f"every {j['dt']:g} days past day {last:g}, the end of the time range the surrogate and the well models "
         f"were trained on, with the last well controls held. {j['n_steps']} report steps in all, "
         f"{j['n_steps'] - j['n_trained_range']} of them past the trained range. Every well model is scored on "
         f"them against NVRS-CUDA; R<sup>2</sup> in %, <b>score</b> = mean R<sup>2</sup> past the trained range "
         f"over oil, water and gas. State models read the surrogate's states, as the inference chain runs. Every model is read at the anchor steps inference uses "
         f"({j.get('anchor_steps')}): the trained report steps (inside) and one every 60 days past the trained range "
         f"(past). The deployed hybrid's oil and gas come from the 1-D FNO run "
         f"in the chain; the 1-D FNO and LSTM run outside the chain are not ranked, as they did not reproduce it.</p>")
    b = pb + b.replace("<p>Member", f"<h2>Member {j['member']}</h2><p>Member", 1)
    dd = d.parent / (d.name + "_oil_derived")
    jd = json.loads((dd / "oot.json").read_text()) if (dd / "oot.json").exists() else None
    if jd:
        # 2026-12-15 (user): one table, inside and past for each rate, oil network next to oil = 1 - Sw - Sg
        b += ("<h3>Well models on this member</h3><p>N = oil from the oil network; D = oil = 1 &minus; Sw &minus; Sg "
              "(the same member run both ways).</p><table><tr><th rowspan=2>#</th><th rowspan=2>Model</th>"
              + "".join(f"<th colspan=4>{q}</th>" for q in ("oil", "water", "gas"))
              + "<th colspan=2>score</th></tr><tr>"
              + "<th>N inside</th><th>D inside</th><th>N past</th><th>D past</th>" * 3 + "<th>N</th><th>D</th></tr>")
        for i, k in enumerate(rank, 1):
            r, rd = sc[k], jd["scores"].get(k, {})
            b += (f"<tr><td>{i}</td><td>{html.escape(name_of(k))}</td>" + "".join(
                f"<td>{pc(r[f'{q}_R2_in'])}</td><td>{pc(rd.get(f'{q}_R2_in'))}</td>"
                f"<td><b>{pc(r[f'{q}_R2_oot'])}</b></td><td><b>{pc(rd.get(f'{q}_R2_oot'))}</b></td>"
                for q in ("WOPR", "WWPR", "WGPR"))
                + f"<td><b>{pc(r['score_oot'])}</b></td><td><b>{pc(rd.get('score_oot'))}</b></td></tr>")
        b += "</table>"
    else:
        b += ("<h3>Well models on this member</h3><table><tr><th>#</th><th>Model</th>"
              "<th>oil inside</th><th>oil past</th><th>water inside</th><th>water past</th><th>gas inside</th>"
              "<th>gas past</th><th>score</th></tr>")
        for i, k in enumerate(rank, 1):
            r = sc[k]
            b += (f"<tr><td>{i}</td><td>{html.escape(name_of(k))}</td>" + "".join(
                f"<td>{pc(r[f'{q}_R2_in'])}</td><td><b>{pc(r[f'{q}_R2_oot'])}</b></td>" for q in ("WOPR", "WWPR", "WGPR"))
                + f"<td><b>{pc(r['score_oot'])}</b></td></tr>")
        b += "</table>"
    # b += img(d / "ranking.png", "R2 past the trained range per rate (bars) and inside it (black ticks)", width=1300)
    if jd:
        try:
            b += img(_oot_rank_dual(d, dd, j, jd, rank, name_of), "R2 past the trained range per rate: oil network "
                     "(solid) and oil = 1 - Sw - Sg (hatched); black ticks: inside; same order as the table", width=1300)
        except Exception as e:
            b += f"<p class='note'>dual ranking chart not drawn: {html.escape(str(e))}</p>"
    else:
        b += img(d / "ranking.png", "R2 past the trained range per rate (bars) and inside it (black ticks)", width=1300)
    # b += "<h2>States: pressure and saturations</h2><table><tr><th>Field</th><th>R<sup>2</sup> inside</th><th>R<sup>2</sup> past</th></tr>"
    # for lab, v in j["fields"].items():
    #     b += f"<tr><td>{html.escape(lab)}</td><td>{pc(v['mean_in'])}</td><td><b>{pc(v['mean_oot'])}</b></td></tr>"
    # 2026-12-15 (user): dual, oil from the oil network and oil = 1 - Sw - Sg (the same member run both ways; the
    # oil feeds the next step of every state network, so pressure, water and gas change too)
    if jd:
        b += ("<h2>States: pressure and saturations</h2><p>The same member run twice: oil from the oil network, and oil "
              "= 1 &minus; Sw &minus; Sg (as NVRS-CUDA defines it). The oil feeds the next step of all four state networks, "
              "so pressure, water and gas change too.</p><table><tr><th rowspan=2>Field</th><th colspan=2>oil network</th>"
              "<th colspan=2>oil = 1 &minus; Sw &minus; Sg</th></tr><tr><th>R<sup>2</sup> inside</th><th>R<sup>2</sup> past</th>"
              "<th>R<sup>2</sup> inside</th><th>R<sup>2</sup> past</th></tr>")
        for lab, v in j["fields"].items():
            w = jd["fields"].get(lab, {})
            b += (f"<tr><td>{html.escape(lab)}</td><td>{pc(v['mean_in'])}</td><td><b>{pc(v['mean_oot'])}</b></td>"
                  f"<td>{pc(w.get('mean_in'))}</td><td><b>{pc(w.get('mean_oot'))}</b></td></tr>")
        # b += "</table><h3>Well models on this member, oil = 1 &minus; Sw &minus; Sg</h3><table><tr><th>Model</th>"
        # b += "".join(f"<th>{q} inside</th><th>{q} past</th>" for q in ("oil", "water", "gas")) + "</tr>"
        # for k in rank:
        # r = jd["scores"].get(k)
        # if r:
        # b += (f"<tr><td>{html.escape(name_of(k))}</td>" + "".join(
        # f"<td>{pc(r[f'{q}_R2_in'])}</td><td><b>{pc(r[f'{q}_R2_oot'])}</b></td>" for q in ("WOPR", "WWPR", "WGPR"))
        # + "</tr>")
        b += "</table><table>"          # the empty table closed below, as in the single-run layout
    else:
        b += "<h2>States: pressure and saturations</h2><table><tr><th>Field</th><th>R<sup>2</sup> inside</th><th>R<sup>2</sup> past</th></tr>"
        for lab, v in j["fields"].items():
            b += f"<tr><td>{html.escape(lab)}</td><td>{pc(v['mean_in'])}</td><td><b>{pc(v['mean_oot'])}</b></td></tr>"
    # b += "</table>" + img(d / "fields_r2.png", "R2 of the surrogate states at every report step", width=1200)
    # the Compare tab's accuracy-over-time graph (inference's R2L2.png) for this run's 259 report steps (user, 2026-12-15)
    _dd = d.parent / (d.name + "_oil_derived")
    if (_dd / "states.npz").exists() and (d / "states.npz").exists():
        try:
            b += "</table>" + img(_oot_r2l2_dual(d, _dd, last), "R\u00b2 (top) and L\u00b2 accuracy (bottom) of the "
                                  "surrogate states at every report step, Compare-tab formula on ACTNUM; oil network solid, "
                                  "oil = 1 - Sw - Sg dashed; black line: end of the trained range", width=1400) + "<table>"
        except Exception as e:
            b += f"</table><p class='note'>dual accuracy graph not drawn: {html.escape(str(e))}</p><table>"
    _rl = sorted(d.joinpath("allsteps").rglob("R2L2.png"))
    b += "</table>" + (img(_rl[0], f"R\u00b2 (top) and L\u00b2 (bottom) of the surrogate states at every report step, "
                               f"as on the Compare tab; the trained range ends at day {last:g}", width=1400) if _rl else
                       img(d / "fields_r2.png", "R2 of the surrogate states at every report step", width=1200))
    if (d / "fields_vs_wellcells.png").exists():
        b += ("<h3>Why a good field R<sup>2</sup> and weaker well rates go together</h3><p>The field R<sup>2</sup> is taken "
              "over every active cell; a well model reads only the cells its producers are completed in. The black curves "
              "are the same states scored on the producer completion cells alone. There the saturations are clearly worse "
              "than over the field, and past the trained range the oil saturation in those cells falls much further than "
              "the field average shows. Norne's producers are on rate control, so the total rate is set by the control and "
              "the well-cell saturations decide how it splits into oil, water and gas: errors in those few cells go straight "
              "into the rates. (Pressure in the producer cells has a small spread, so its R<sup>2</sup> there swings a lot; "
              "with rate control it moves the rates little.)</p>"
              + img(d / "fields_vs_wellcells.png", "R\u00b2 per report step: whole field (colour) against the producer "
                    "completion cells (black); dashed line: end of the trained range", width=1400))
    fr = []
    for hd in sorted(d.joinpath("allsteps").rglob("Dynamic*.png")):
        fr.append(hd)
    fr = sorted({f.name: f for f in fr}.values(), key=lambda f: int(re.findall(r"(\d+)", f.name)[-1]))
    if fr:
        b += (f"<h2>Field maps at {len(fr)} report steps</h2><p class='muted'>Steps {j['map_steps']}; "
              f"past the trained range from step {j['n_trained_range'] + 1}. Columns NVRS-CUDA, surrogate, difference.</p>")
        b += gif([str(f) for f in fr], width=1000, ms=900)
        # b += "".join(img(f, f"report step {int(re.findall(r'(\d+)', f.name)[-1]) + 1}", width=1200) for f in fr)
        # (user, 2026-12-15: the GIF alone, no static maps)
    b += "<h2>Well rates at every report step</h2>"
    for q in ("WOPR", "WWPR", "WGPR"):
        # b += img(d / f"production_{q}.png", f"{q}: NVRS-CUDA (dots), the deployed hybrid and the best extrapolator",
        #          width=1400)
        b += img(d / f"production_{q}.png", f"{q}: NVRS-CUDA (red dots and line) and the deployed hybrid (blue dashed) "
                 f"at every report step; dashed line: end of the trained range", width=1400)
    # return write("oot", page("Norne: out-of-time inference", b))
    return b


BUILD["oot"] = build_oot


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k in (BUILD if which == "all" else [which]):
        BUILD[k]()
