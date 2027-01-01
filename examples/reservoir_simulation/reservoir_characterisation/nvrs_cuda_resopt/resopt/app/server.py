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

"""NVRS_CUDA_RESOPT server: one page, a JSON API, background jobs with live logs.

    python -m resopt.app.server            # http://127.0.0.1:8770
    python -m resopt.app.server --host 0.0.0.0 --port 8770   # serve to the LAN
    python -m resopt.app.server --nvrs-home /root/nvrs_build # NVRS built outside ~/.resopt/nvrs

Everything heavy (NVRS runs, training, history matching, optimisation) runs as a
job: a subprocess whose stdout is captured line by line and streamed to the page
over Server-Sent Events, so the browser can be closed and reopened mid-run.
"""

from __future__ import annotations

import re  # _tidy (2026-12-15)
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

# --nvrs-home must be in the environment before resopt.paths is imported (it fixes the build
# paths at import), and the jobs this server starts inherit it.
if "--nvrs-home" in sys.argv[:-1]:
    os.environ["RESOPT_NVRS_HOME"] = sys.argv[sys.argv.index("--nvrs-home") + 1]
elif not (os.environ.get("RESOPT_NVRS_HOME") or os.environ.get("RESOPT_NVRS_BUILD")):
    # No build named: take the first usual location that holds nvrs_cuda (one WSL call).
    _cands = ["$HOME/.resopt/nvrs", "/root/nvrs_build", "/opt/nvrs"]
    _probe = " ".join(f'[ -x "{c}/full_reservoir_simulator/GPU_reservoir_simulator/cuda/nvrs_cuda" ] && '
                      f'{{ echo "{c}"; exit 0; }};' for c in _cands)
    try:
        _cmd = (["wsl", "-d", os.environ.get("RESOPT_WSL_DISTRO", "Ubuntu-24.04"), "--", "bash", "-c", _probe] if sys.platform == "win32" else ["bash", "-c", _probe])
        _home = subprocess.run(_cmd, capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        if _home and not _home[0].startswith("$"):
            os.environ["RESOPT_NVRS_HOME"] = _home[0]
    except Exception:
        pass

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from resopt import paths
from resopt.app import config_schema
from resopt.deckassist import lint as deck_lint
from resopt.deckassist import llm_help

app = FastAPI(title="NVRS_CUDA_RESOPT")
from resopt.app.simview import router as _simview_router, build_run as _simview_build  # noqa: E402  run viewer (2026-12-17)
app.include_router(_simview_router)
STATIC = Path(__file__).with_name("static")


# ------------------------------------------------------------------- jobs
class Job:
    def __init__(self, name: str, cmd: list[str], cwd: Path, env: dict | None = None):
        self.id = uuid.uuid4().hex[:8]
        self.name, self.cmd, self.cwd = name, cmd, cwd
        self.lines: deque[str] = deque(maxlen=20000)
        self.status, self.rc = "running", None
        self.t0, self.t1 = time.time(), None
        self.proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, env={**os.environ, **(env or {}), "PYTHONUNBUFFERED": "1",
                                                                "RESOPT_JOB": self.id,      # found again by stop()
                                                                "WSLENV": (os.environ.get("WSLENV", "") + ":RESOPT_JOB").lstrip(":")})
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for ln in self.proc.stdout:
            self.lines.append(ln.rstrip("\n"))
        self.rc = self.proc.wait()
        self.status = "done" if self.rc == 0 else ("stopped" if self.status == "stopping" else "failed")
        self.t1 = time.time()

    def stop(self):
        """End the script and everything it started, torchrun's workers and the simulator included: every process that
        carries this job's RESOPT_JOB is asked to end, and killed if it is still there ten seconds later."""
        self.status = "stopping"
        find = f"for d in /proc/[0-9]*; do grep -qsz '^RESOPT_JOB={self.id}$' $d/environ && echo ${{d#/proc/}}; done"
        script = f"kill -TERM $({find}) 2>/dev/null; for i in 1 2 3 4 5 6 7 8 9 10; do sleep 1; [ -z \"$({find})\" ] && exit 0; done; kill -KILL $({find}) 2>/dev/null"
        clean = {k: v for k, v in os.environ.items() if k != "RESOPT_JOB"}
        if os.name == "nt":                  # the Linux side through WSL, then the Windows programs
            subprocess.run(["wsl", "-d", os.environ.get("RESOPT_WSL_DISTRO", "Ubuntu-24.04"), "-e", "bash", "-c", script],
                           env=clean, capture_output=True, timeout=60)
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)], capture_output=True, timeout=30)
        else:
            subprocess.run(["bash", "-c", script], env=clean, capture_output=True, timeout=60)
        if self.proc.poll() is None:
            self.proc.terminate()

    def info(self):
        return {"id": self.id, "name": self.name, "status": self.status, "rc": self.rc,
                "cmd": " ".join(self.cmd), "elapsed": (self.t1 or time.time()) - self.t0, "t0": self.t0,
                "nlines": len(self.lines)}


JOBS: dict[str, Job] = {}


def start_job(name, cmd, cwd=None, env=None) -> dict:
    j = Job(name, cmd, Path(cwd or paths.ROOT), env)
    JOBS[j.id] = j
    return j.info()


def py(*args) -> list[str]:
    return [sys.executable, "-u", *args]


# ------------------------------------------------------------------- pages
@app.get("/", response_class=HTMLResponse)
def index():
    # return (STATIC / "index.html").read_text(encoding="utf-8")
    # no-store: a browser must not keep an old copy of the app after an update (2026-12-17)
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/static/{name}")
def static(name: str):
    f = (STATIC / name).resolve()
    if STATIC.resolve() not in f.parents or not f.exists():
        raise HTTPException(404)
    return FileResponse(f)


# ------------------------------------------------------------------ system
@app.get("/api/system")
def system():
    gpus = []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        for ln in out.strip().splitlines():
            i, n, mt, mu, u = [x.strip() for x in ln.split(",")]
            gpus.append({"index": int(i), "name": n, "mem_total": int(mt), "mem_used": int(mu), "util": int(u)})
    except Exception:
        pass
    wsl = paths.wsl_status()
    return {"gpus": gpus, "wsl": wsl, "nvrs_bin": paths.nvrs_binary(), "opm_flow": paths.opm_binary(),
            "llm": llm_help._client() is not None, "repos": {k: str(v) for k, v in paths.REPOS.items()},
            "python": sys.version.split()[0]}


# -------------------------------------------------------------- deck assist
class LintReq(BaseModel):
    text: str


class AskReq(BaseModel):
    question: str
    excerpt: str | None = None


class CompleteReq(BaseModel):
    before: str
    after: str = ""
    kind: str = "deck"


@app.post("/api/complete")
def complete(req: CompleteReq):
    """LLM ghost-text completion at the cursor (Deck Studio)."""
    return llm_help.complete(req.before, req.after, req.kind)


GUIDE = paths.ROOT / "docs" / "GUI_AND_YAML_GUIDE.md"


@app.get("/api/guide")
def guide():
    return {"text": GUIDE.read_text(encoding="utf-8") if GUIDE.exists() else "Guide not found."}


@app.get("/api/keywords")
def keywords():
    return llm_help.keyword_db()


@app.post("/api/lint")
def lint(req: LintReq):
    return deck_lint.lint(req.text)


@app.post("/api/ask")
def ask(req: AskReq):
    return llm_help.ask(req.question, req.excerpt)


@app.get("/api/browse")
def browse(dir: str, base: str = "", linux: int = 0):
    """One folder for the file pickers: its subfolders and files (names only), anywhere on the machine.

    Each entry carries the value to write. Inside the folder tree of ``base`` (the folder the code
    reads the setting from) it is a relative path, as the configs use; elsewhere an absolute path,
    in the WSL form (/mnt/c/...) when the config is read on the Linux side (``linux``)."""
    d = Path(dir).resolve()
    if not d.is_dir():
        raise HTTPException(404, f"no folder {dir}")
    b = Path(base).resolve() if base else None

    def val(p: Path) -> str:
        if b is not None and p.drive == b.drive:
            return os.path.relpath(p, b).replace("\\", "/")
        return paths.to_wsl(p) if linux and sys.platform == "win32" else p.as_posix()
    try:
        ents = [e for e in d.iterdir() if not e.name.startswith((".", "__", "$"))]
    except PermissionError:
        ents = []
    dirs, files = [], []
    for e in ents:
        try:
            (dirs if e.is_dir() else files).append(e)
        except OSError:
            pass
    dirs.sort(key=lambda e: e.name.lower()); files.sort(key=lambda e: e.name.lower())
    at_top = d.parent == d
    drives = ([f"{c}:/" for c in "CDEFGHIJKLMNOPQRSTUVWXYZ" if Path(f"{c}:/").exists()]
              if at_top and sys.platform == "win32" else [])
    return {"dir": str(d), "shown": d.as_posix().rstrip("/"), "here": val(d),
            "parent": None if at_top else str(d.parent),
            "dirs": [{"name": x.rstrip("/"), "path": x} for x in drives if Path(x).resolve() != d]
                    + [{"name": e.name, "path": str(e)} for e in dirs][:500],
            "files": [{"name": e.name, "value": val(e)} for e in files][:800]}


@app.get("/api/decks")
def decks():
    out = []
    groups = [(paths.DECKS, "workflow cases"), (paths.NORNE / "simulator_data", "Norne surrogate decks"),
              (paths.USER_DECKS, "saved from Deck Studio")]
    for base, what in groups:
        if base.exists():
            rel = base.resolve().relative_to(paths.ROOT.resolve()).as_posix()
            out += [{"name": f.name, "path": str(f), "rel": f"{rel}/{f.name}", "group": f"{rel}/ ({what})"}
                    for f in sorted(base.glob("*.DATA"))]
    return out


@app.get("/api/deck")
def read_deck(path: str):
    p = Path(path)
    if p.suffix.upper() != ".DATA" or not p.exists():
        raise HTTPException(404)
    return {"path": str(p), "text": p.read_text(errors="replace")}


class SaveDeck(BaseModel):
    name: str
    text: str


@app.post("/api/deck")
def save_deck(req: SaveDeck):
    name = Path(req.name).name
    if not name.upper().endswith(".DATA"):
        name += ".DATA"
    paths.USER_DECKS.mkdir(parents=True, exist_ok=True)
    p = paths.USER_DECKS / name
    p.write_text(req.text)
    return {"path": str(p)}


# ---------------------------------------------------------------- configs
CONFIGS = {"norne": lambda: paths.NORNE_CONFIG, "resopt": lambda: paths.RESOPT_CONFIG,
           "placement": lambda: paths.ROOT / "runs" / "norne_wf" / "placement.yaml"}


@app.get("/api/config/{which}")
def get_config(which: str):
    if which not in CONFIGS:
        raise HTTPException(404)
    p = CONFIGS[which]()
    return {"path": str(p), "fields": config_schema.schema(p)}


@app.get("/api/deck_files")
def deck_files(deck: str):
    """DECK_CONFIG's file settings read off a deck (its INCLUDE files), for the Fill from deck button."""
    return config_schema.deck_files(CONFIGS["norne"](), deck)


@app.get("/api/summary_info")
def summary_info(summary: str, completions: str):
    return config_schema.summary_info(CONFIGS["norne"](), summary, completions)


@app.post("/api/summary_file")
def summary_file(body: dict):
    try:
        return config_schema.write_summary(CONFIGS["norne"](), body.get("folder", ""), body["name"], body["text"],
                                           body["deck"], body.get("old", ""))
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/config/{which}")
def put_config(which: str, updates: dict):
    if which not in CONFIGS:
        raise HTTPException(404)
    n = config_schema.save(CONFIGS[which](), updates)
    return {"saved": n}


# ------------------------------------------------------------------- runs
class RunReq(BaseModel):
    stage: str
    args: dict = {}


@app.post("/api/run")
def run(req: RunReq):
    """Run a pipeline stage (see resopt.pipeline STAGES) as a job."""
    from resopt.pipeline import STAGES
    if req.stage not in STAGES and req.stage != "all":
        raise HTTPException(400, f"unknown stage {req.stage}")
    argv = ["-m", "resopt.pipeline", req.stage]
    for k, v in req.args.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return start_job(req.stage, py(*argv))


class NvrsReq(BaseModel):
    deck: str
    backends: str = "amgx"
    extra: str = ""
    gpu: int = 0
    no_opm: bool = True
    compare: bool = False


@app.post("/api/nvrs")
def nvrs(req: NvrsReq):
    argv = ["-m", "resopt.pipeline", "nvrs", "--deck", req.deck, "--backends", req.backends,
            "--gpu", str(req.gpu)]
    if req.extra:
        argv += ["--extra", req.extra]
    if req.no_opm:
        argv += ["--no-opm"]
    if req.compare:
        argv += ["--compare"]
    return start_job(f"nvrs:{Path(req.deck).stem}:{req.backends}", py(*argv))


class SimLaunch(BaseModel):
    """A run from the Simulate viewer: a deck, extra wells (history kept) and its own end time."""
    deck: str
    wells: list = []
    t_end: float = 3313.0
    prod_bhp: float = 150.0
    gpu: int = 1
    name: str = ""
    dry_run: bool = False


@app.post("/api/sim/launch")
def sim_launch(req: SimLaunch):
    from resopt.pipeline import _nvrs_cmd
    run = _simview_build(req.deck, req.wells, req.t_end, req.prod_bhp, name=req.name)
    rid = f"simview/{run.name}/OUTPUT/"  # prefix: the page opens the first run found under it
    if req.dry_run:
        fd = next((run / "field").glob("*.DATA"), None)
        sch = ""
        if fd is not None:  # the start of the field schedule, where the new wells go
            t = fd.read_text(errors="replace")
            i = t.find("\nSCHEDULE")
            sch = t[i + 1:i + 1200] if i >= 0 else ""
        return {"run": rid, "dir": str(run), "schedule": sch, "deck": (run / "CASE.DATA").read_text()[-600:]}
    cmd = f"cd {paths.to_wsl(run)} && {_nvrs_cmd(run / 'CASE.DATA', req.gpu, autoplot=False)} 2>&1 | tee {paths.to_wsl(run / 'nvrs.log')}"
    info = start_job(f"sim:{run.name}", paths.shell(cmd), cwd=run)
    info["run"] = rid
    return info


_REPORT_SKIP = ("/data/", "/MODELS/", "/mlruns/", "/outputs/", "/panels/", "/frames/")


@app.get("/api/reports")
def reports():
    """Every HTML report under runs/, newest first: the NVRS run reports (OUTPUT/index.html),
    the OPM Flow comparisons (compare_<CASE>.html) and the other study reports."""
    out = []
    for f in paths.RUNS.rglob("*.html"):
        p = f.as_posix()
        if any(s in p for s in _REPORT_SKIP):
            continue
        try:
            st = f.stat()
        except OSError:
            continue
        if st.st_size < 2000:
            continue
        rel = f.relative_to(paths.RUNS).as_posix()
        kind = ("OPM Flow vs NVRS-CUDA" if f.name.startswith("compare_") else
                "NVRS run" if f.name == "index.html" and f.parent.name == "OUTPUT" else
                "ablations" if "ablation" in f.name.lower() else "report")
        out.append({"path": str(f), "rel": rel, "kind": kind, "mtime": st.st_mtime, "mb": round(st.st_size / 1e6, 1)})
    out.sort(key=lambda r: -r["mtime"])
    return out[:200]


@app.get("/api/report")
def report(path: str):
    """One report, opened in the browser (only HTML under runs/)."""
    f = Path(path).resolve()
    if f.suffix.lower() != ".html" or not f.is_file() or not f.is_relative_to(paths.RUNS.resolve()):
        raise HTTPException(404)
    return FileResponse(f, media_type="text/html")


# One self-contained HTML per Norne section (runs/norne_wf/section_reports.py), rebuilt when its
# results are newer than the page.  The GUI shows that page, never loose PNGs.
SECTION_SH = paths.ROOT / "runs" / "norne_wf" / "section_reports.py"
_SECTION_LOCK = threading.Lock()


def _section_sources(name: str) -> list[Path]:
    N = paths.NORNE
    cmp = N / "RESULTS" / "FORWARD_RESULTS" / "RESULTS" / "COMPARE_RESULTS"
    if name == "train":
        return list((N / "MODELS" / "PINO").glob("metrics_grid_*.png")) + list((N / "src" / "mlruns").glob("*/*/metrics/training_loss"))
    saved = N / "RESULTS" / "COMPARE_SAVED"  # compare_members.sh: training and held-out member runs
    if name == "compare":
        if list(saved.glob("compare_*/member.json")):
            return list(saved.glob("compare_*/member.json")) + list(saved.glob("compare_*/PINO/PEACEMANN_HYBRID/*.png"))
        return [f for f in cmp.glob("PINO/PEACEMANN_*/*.png")] + list(cmp.glob("member.json"))
    if name == "allsteps":
        if list(saved.glob("allsteps_*/member.json")):
            return list(saved.glob("allsteps_*/member.json")) + list(saved.glob("allsteps_*/PINO/**/R2L2.png"))
        return list(cmp.glob("PINO/ALL_STEPS_*/RESULTS/COMPARE_RESULTS/**/R2L2.png"))
    if name == "oot":  # out-of-time inference (runs/norne_wf/oot_extrapolate.py)
        return list((N / "RESULTS" / "OOT").glob("oot_d*_m*/oot.json"))
    if name == "ccr":  # the 12-way well-model competition (moe_ccr.py -> hybrid_well_select.py)
        wm = N.parent / "runs" / "norne_wf" / "well_models_110"
        return [wm / f for f in ("well_model_choice.json", "well_models_heldout.npz", "well_model_hybrid_heldout.npz", "perwell.json")
                if (wm / f).exists()]
    if name == "simulate":
        R = paths.RUNS
        return list((R / "nvrs" / "compare").glob("compare_*.html")) + list(R.glob("norne_wf/ablation_report/compare_*.html")) \
            + list(R.glob("norne_orig/report/compare_*.html"))
    if name == "place":
        return [f for f in (paths.RUNS / "optimise" / "live.json", paths.RUNS / "optimise" / "nvrs_check.json") if f.exists()]
    if name == "hm":
        # return list((N / "RESULTS" / "HM_RESULTS").glob("*.png")) + list((N / "RESULTS" / "HM_RESULTS").glob("COMPETITION/competition.json"))
        return [f for d in _hm_dirs() for f in list(d.glob("*.png")) + list(d.glob("COMPETITION/competition.json"))]
    raise HTTPException(404, f"unknown section {name}")


def _hm_dirs():
    """2026-12-15: the dual HM renames HM_RESULTS to HM_RESULTS_<TAG> (AI, INSIDE, ANALYTIC) when each finishes;
    the HM tab reads every one of them, and HM_RESULTS while an HM is running."""
    R = paths.NORNE / "RESULTS"
    return [d for d in [R / "HM_RESULTS"] + sorted(R.glob("HM_RESULTS_*")) if d.is_dir()]


def _hm_main():
    """The folder whose competition.json the summary shows: the running HM, else the newest finished one."""
    ds = [d for d in _hm_dirs() if (d / "COMPETITION" / "competition.json").exists()]
    return max(ds, key=lambda d: (d / "COMPETITION" / "competition.json").stat().st_mtime) if ds else paths.NORNE / "RESULTS" / "HM_RESULTS"


def _inference_running():
    """Sections whose inference.py run is working now, in the chain, by hand or from this page:
    "compare" for the 10-step run, "allsteps" for the 247-step one (norne_ps.sh, polled by _ext_poll)."""
    return set(_EXT.get("steps") or []) & {"compare", "allsteps"}


@app.get("/api/norne/section/{name}")
def norne_section(name: str):
    """The section's one HTML page, rebuilt first if its results are newer.  While a run that rebuilds
    the page works, the earlier page is not served: it would be taken for the new results."""
    out = paths.ROOT / "runs" / "norne_wf" / "reports" / f"{name}.html"
    if name in ("compare", "allsteps") and name in _inference_running():
        return {"path": None, "running": True}
    src = _section_sources(name)
    if not src:
        return {"path": None}
    newest = max(f.stat().st_mtime for f in src)
    if not out.exists() or out.stat().st_mtime < newest:
        with _SECTION_LOCK:
            venv = os.environ.get("NORNE_VENV", "/root/physicsnemo_venv")
            cmd = f"cd {paths.to_wsl(SECTION_SH.parent)} && {venv}/bin/python {SECTION_SH.name} {name}"
            subprocess.run(paths.shell(cmd), capture_output=True, timeout=900)
    return {"path": str(out) if out.exists() else None, "built": out.stat().st_mtime if out.exists() else None}


@app.get("/api/jobs")
def jobs():
    return [j.info() for j in sorted(JOBS.values(), key=lambda j: -j.t0)]


@app.get("/api/jobs/{jid}/log")
def job_log(jid: str, since: int = 0):
    j = JOBS.get(jid) or (_ for _ in ()).throw(HTTPException(404))
    lines = list(j.lines)
    return {"lines": lines[since:], "next": len(lines), **j.info()}


@app.get("/api/jobs/{jid}/stream")
def job_stream(jid: str):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404)

    def gen():
        sent = 0
        while True:
            lines = list(j.lines)
            for ln in lines[sent:]:
                yield f"data: {json.dumps(ln)}\n\n"
            sent = len(lines)
            if j.status != "running" and sent >= len(j.lines):
                yield f"event: end\ndata: {json.dumps(j.info())}\n\n"
                return
            time.sleep(0.4)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/jobs/{jid}/stop")
def stop_job(jid: str):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404)
    if j.status == "running":
        threading.Thread(target=j.stop, daemon=True).start()
        j.status = "stopping"
    return j.info()


# ------------------------------------------------------- Norne stages
# One tab per step of the Norne surrogate workflow (surrogate/src/well_modeling.sh), each run on its own by
# resopt/app/norne_stage.sh with the environment and overrides of the full chain.
NORNE_STAGE_SH = Path(__file__).with_name("norne_stage.sh")
# NORNE_STEPS = ["preview", "label", "train", "metrics", "ccr", "compare", "allsteps", "truedata", "hm", "place"]
NORNE_STEPS = ["workflow", "preview", "label", "train", "metrics", "ccr", "compare", "allsteps", "oot", "truedata", "hm", "place"]
NORNE_DEFAULTS = {"ntrain": 110, "val_frac": 0.0909091, "gpu": 1, "train_gpus": [0, 1],
                  "pressure_model": "UFNO", "saturation_model": "UFNO",  # state networks: FNO or UFNO
                  # 2026-12-17 (user): the HM forward's well models (INSIDE: chosen inside the history, AI: chosen
                  # out of time), Bayesian samplers after aREKI (any of SMC, pCN, MCMC, from the prior) and whether
                  # the NVRS-CUDA adjoint refines before placement (off: the aREKI mean goes straight to placement)
                  "hm_forward": "INSIDE", "hm_samplers": [], "hm_adjoint": False}


def _norne_settings_file() -> Path:
    return paths.RUNS / "norne_gui.json"


def _norne_deck() -> dict:
    """The deck the Norne steps use (DECK_CONFIG custom.DECK), as written and in full."""
    try:
        from ruamel.yaml import YAML
        v = str(YAML().load(paths.NORNE_CONFIG.read_text(encoding="utf-8"))["custom"]["DECK"])
        full = Path(v) if Path(v).is_absolute() else (paths.NORNE_CONFIG.resolve().parents[1] / v).resolve()
        return {"value": v, "full": str(full), "exists": full.is_file()}
    except Exception as e:
        return {"value": "", "full": str(e), "exists": False}


def _norne_settings() -> dict:
    f = _norne_settings_file()
    s = dict(NORNE_DEFAULTS)
    if f.exists():
        try:
            s.update(json.loads(f.read_text()))
        except ValueError:
            pass
    s["deck"] = _norne_deck()
    return s


@app.get("/api/norne/settings")
def norne_settings():
    return _norne_settings()


@app.post("/api/norne/settings")
def put_norne_settings(upd: dict):
    s = _norne_settings()
    s.update({k: v for k, v in upd.items() if k in NORNE_DEFAULTS})
    s["hm_forward"] = "AI" if str(s.get("hm_forward", "INSIDE")).upper() == "AI" else "INSIDE"
    s["hm_samplers"] = [m for m in ("SMC", "pCN", "MCMC") if m in (s.get("hm_samplers") or [])]
    s["hm_adjoint"] = bool(s.get("hm_adjoint", False))
    s.pop("deck", None)
    paths.RUNS.mkdir(parents=True, exist_ok=True)
    _norne_settings_file().write_text(json.dumps(s, indent=1))
    return s


class NorneRun(BaseModel):
    step: str
    force: bool = False
    # out-of-time inference (step "oot"): the last day to predict, the report-step spacing past the
    # trained range and the member
    end_day: float | None = None
    dt: float | None = None
    member: int | None = None


@app.post("/api/norne/run")
def norne_run(req: NorneRun):
    if req.step not in NORNE_STEPS:
        raise HTTPException(400, f"unknown step {req.step}")
    s = _norne_settings()
    running = [j for j in JOBS.values() if j.status == "running" and j.name.startswith("norne:")]
    if running and req.step not in ("metrics", "preview"):
        raise HTTPException(409, f"{running[0].name} is still running; wait for it or stop it in Jobs")
    ps1 = paths.ROOT / "runs" / "norne_wf" / "placement.ps1"
    if req.step == "place" and sys.platform == "win32" and ps1.exists():
        # return start_job("norne:place", ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1)])
        # 2026-12-17 (user): adjoint off -> the aREKI mean straight to placement; on -> AUTO (best matched model)
        return start_job("norne:place", ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1),
                                         "-Which", "AUTO" if s.get("hm_adjoint") else "MEAN"])
    kv = {"NTRAIN": int(s["ntrain"]), "NORNE_VAL_FRAC": float(s["val_frac"]), "GPU": int(s["gpu"]),
          "TRAIN_GPUS": ",".join(str(int(g)) for g in s["train_gpus"]) or str(int(s["gpu"])),
          "SOLVER": _norne_solver(),
          "NORNE_PRESSURE_MODEL": "FNO" if str(s.get("pressure_model", "UFNO")).upper() == "FNO" else "UFNO",
          "NORNE_SATURATION_MODEL": "FNO" if str(s.get("saturation_model", "UFNO")).upper() == "FNO" else "UFNO"}
    if os.environ.get("RESOPT_NVRS_HOME"):
        kv["RESOPT_NVRS_HOME"] = os.environ["RESOPT_NVRS_HOME"]
    kv.update({"HM_FORWARD": s.get("hm_forward", "INSIDE").lower(),
               "HM_SAMPLERS": ",".join(s.get("hm_samplers") or []) or "none",
               "HM_ADJOINT": 1 if s.get("hm_adjoint") else 0})
    if req.force:
        kv["FORCE"] = 1
    if req.step == "oot":
        kv.update({"OOT_END_DAY": float(req.end_day or 3650), "OOT_DT": float(req.dt or 30),
                   "OOT_MEMBER": int(req.member if req.member is not None else 105)})
    cmd = f"bash {paths.to_wsl(NORNE_STAGE_SH)} {req.step} " + " ".join(f"{k}={v}" for k, v in kv.items())
    return start_job(f"norne:{req.step}", paths.shell(cmd))


def _norne_solver() -> str:
    """The labelling simulator, custom.numerical_solver in the surrogate's DECK_CONFIG.yaml."""
    try:
        import yaml
        v = str((yaml.safe_load(paths.NORNE_CONFIG.read_text(encoding="utf-8")).get("custom") or {})
                .get("numerical_solver", "nvrs"))
    except Exception:
        v = "nvrs"
    return v if v in ("nvrs", "flow") else "nvrs"


@app.get("/api/norne/summary")
def norne_summary():
    """What the tabs show next to their Run buttons: training curves, the HM competition, the placement check."""
    N = paths.NORNE
    out = {}
    pngs = sorted((N / "MODELS" / "PINO").glob("metrics_grid_*.png"), key=lambda f: f.stat().st_mtime)
    out["metrics_png"] = str(pngs[-1]) if pngs else None
    # f = N / "RESULTS" / "HM_RESULTS" / "COMPETITION" / "competition.json"
    f = _hm_main() / "COMPETITION" / "competition.json"
    out["competition"] = json.loads(f.read_text()) if f.exists() else None
    f = paths.RUNS / "optimise" / "nvrs_check.json"
    out["placement"] = json.loads(f.read_text()) if f.exists() else None
    out["allsteps"] = [str(p) for p in sorted((N / "RESULTS" / "COMPARE_RESULTS").glob("*/ALL_STEPS_*/index.html"))]
    out["solver"] = _norne_solver()
    f = N / "data" / "mps_preview.png"
    out["mps_preview"] = str(f) if f.exists() else None
    return out


def _newest(p: Path, pattern="*"):
    fs = [f for f in p.glob(pattern) if f.is_file()] if p.is_dir() else ([p] if p.is_file() else [])
    return max((f.stat().st_mtime for f in fs), default=None)


@app.get("/api/norne/status")
def norne_status():
    N = paths.NORNE
    # hm = N / "RESULTS" / "HM_RESULTS"
    hm = _hm_main()
    allsteps = sorted((N / "RESULTS" / "COMPARE_RESULTS").glob("*/ALL_STEPS_*/index.html"))
    out = {
        "workflow": _newest(paths.ROOT / "nvrs_wf" / ".done", "9_place"),
        "preview": _newest(N / "data" / "mps_preview.png"),
        "label": _newest(N / "data" / "data_train.pkl.gz"),
        "train": _newest(N / "MODELS" / "PINO" / "checkpoints_pressure", "pino_pressure_forward_model.pth"),
        "metrics": _newest(N / "MODELS" / "PINO", "metrics_grid_*.png"),
        "ccr": _newest(N / "ML_MACHINE"),
        # "compare": _newest(N / "RESULTS" / "FORWARD_RESULTS", "**/*.png"),
        # "allsteps": allsteps[-1].stat().st_mtime if allsteps else None,
        # also the training + held-out runs filed by runs/norne_wf/compare_members.sh
        # the Compare page's well rates come from the 247-step run: rebuild it when that run is newer
        "compare": max([v for v in (_newest(N / "RESULTS" / "FORWARD_RESULTS", "**/*.png"),
                                    _newest(N / "RESULTS" / "COMPARE_SAVED", "compare_*/member.json"),
                                    _newest(N / "RESULTS" / "COMPARE_SAVED", "allsteps_*/member.json"))
                        if v] or [None], key=lambda v: v or 0),
        "allsteps": max([v for v in ((allsteps[-1].stat().st_mtime if allsteps else None),
                                     _newest(N / "RESULTS" / "COMPARE_SAVED", "allsteps_*/member.json"))
                         if v] or [None], key=lambda v: v or 0),
        "oot": _newest(N / "RESULTS" / "OOT", "oot_d*_m*/oot.json"),
        "truedata": _newest(N / "TRUE_MODEL_NVRS" / "FULLNORNE.UNSMRY"),
        "hm": _newest(hm / "COMPETITION" / "competition.json") or _newest(hm / "CHAMPION_RESERVOIR_MODEL"),
        "place": _newest(paths.RUNS / "optimise" / "nvrs_check.json"),
    }
    jobs = {j.name.split(":", 1)[1]: j.info() for j in sorted(JOBS.values(), key=lambda j: j.t0)
            if j.name.startswith("norne:")}
    mine = {j.proc.pid for j in JOBS.values() if j.status == "running"}
    return {"done": out, "jobs": jobs, "settings": _norne_settings(), "external": _EXT["steps"], "gui_pids": sorted(mine)}


# Norne steps running anywhere (also norne110.sh / post_train.sh outside the GUI), refreshed by one
# background thread every 20 s so the status calls never wait on WSL.
_EXT = {"lines": [], "steps": [], "t": 0.0}
# the out-of-time test first: its inference.py run (deck simulator_data_oot_gui) is not the Compare step
_EXT_STEP = [("oot_extrapolate.py", "oot"), ("simulator_data_oot_gui", "oot"), ("extract_data.py", "label"), ("train.py", "train"), ("moe_ccr.py", "ccr"), ("NORNE_ALL_STEPS", "allsteps"),
             ("inference.py", "compare"), ("make_true_data.py", "truedata"), ("run_inverse.py", "hm"),
             ("placement.ps1", "place"),  # placement.ps1 added 2026-12-15
             ("adjoint_check", "adjoint")]  # the well-control adjoint check, 2026-12-16


def _ext_poll():
    cmd = f"bash {paths.to_wsl(Path(__file__).with_name('norne_ps.sh'))}"
    while True:
        try:
            r = subprocess.run(paths.shell(cmd), capture_output=True, text=True, timeout=25)
            lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
            steps = []
            for ln in lines:
                for key, step in _EXT_STEP:
                    if key in ln:
                        steps.append(step)
                        break
            _EXT.update(lines=lines, steps=sorted(set(steps)), t=time.time())
        except Exception:
            pass
        time.sleep(20)


threading.Thread(target=_ext_poll, daemon=True).start()


# start and exit markers of each step in runs/norne_wf/norne110.log (norne110.sh, post_train.sh)
_EXT_MARK = {"train": ("== train:", "== train exit"),
             "metrics": ("== plot_metrics_run.py start", "== plot_metrics_run.py exit"),
             "ccr": ("== moe_ccr.py start", "== moe_ccr.py exit"),
             "compare": ("== inference.py start", "== inference.py exit"),
             "allsteps": ("== all_steps start", "== all_steps exit"),
             "truedata": ("== make_true_data.py start", "== make_true_data.py exit"),
             "hm": ("== run_inverse.py start", "== run_inverse.py exit"),
             "place": ("== placement start", "== placement exit")}


@app.get("/api/norne/adjoint")
def norne_adjoint(n: int = 200):
    """The well-control adjoint check (runs/norne_wf/adjoint_controls_check.py): running or not, the
    tail of its log and its newest report page (2026-12-16)."""
    wf = paths.RUNS / "norne_wf"
    f = wf / "adjoint_check.log"
    lines = _undouble(f.read_text(encoding="utf-8", errors="replace").splitlines()[-int(n):]) if f.exists() else []
    rep = sorted((wf / "adjoint_ctrl_check").glob("*/report.html"), key=lambda p: p.stat().st_mtime)
    return {"running": "adjoint" in (_EXT.get("steps") or []), "lines": lines, "file": str(f),
            "report": str(rep[-1]) if rep else None, "built": rep[-1].stat().st_mtime if rep else 0}


@app.get("/api/norne/bayes_hm")
def norne_bayes_hm(n: int = 200):
    """Bayesian history matching from the prior (runs/norne_wf/bayes_hm.sh): SMC with pCN moves, pCN-MCMC and
    random-walk MCMC on the HM surrogate; log tail (the sampler lines) and the comparison page (2026-12-17)."""
    wf = paths.RUNS / "norne_wf"
    f = wf / "bayes_hm.log"
    lines = _undouble(f.read_text(encoding="utf-8", errors="replace").splitlines()) if f.exists() else []
    # post_train.sh writes the HM's own lines to norne110.log (bayes_<m>.log stays short): the sampler lines of
    # the current run are read from there, after the last "Bayesian HM from the prior" start
    _t0 = f.stat().st_mtime - 60 if f.exists() else 0
    for m in ("SMC", "pCN", "MCMC"):
        g = wf / f"bayes_{m}.log"
        if (not g.exists() or g.stat().st_size < 2000) and (wf / "norne110.log").exists():
            g = wf / "norne110.log"
        if g.exists():
            _all = g.read_text(encoding="utf-8", errors="replace").splitlines()[-40000:]
            _st = [i for i, x in enumerate(_all) if f"COMPETITION ENTRANT: {m.upper()} " in x.upper()]
            _all = _all[_st[-1]:] if _st else []  # this sampler's last run only
            ls_ = [x.strip() for x in _all if f"{m}:" in x or "COMPETITION ENTRANT" in x or f"RMSE: {m}" in x]
            if ls_:
                lines += ["", f"---- {m} ----"] + _undouble(ls_)
    lines = lines[-int(n):]
    rep = wf / "reports" / "bayes.html"
    txt = "\n".join(lines)
    running = bool(lines) and "Bayesian HM done" not in txt and f.exists() and time.time() - max(
        [f.stat().st_mtime] + [(wf / f"bayes_{m}.log").stat().st_mtime for m in ("SMC", "pCN", "MCMC")
                                if (wf / f"bayes_{m}.log").exists()]) < 1800
    return {"running": running, "lines": lines, "file": str(f),
            "report": str(rep) if rep.exists() else None, "built": rep.stat().st_mtime if rep.exists() else 0}


@app.get("/api/norne/adjoint_hm")
def norne_adjoint_hm(n: int = 200):
    """Single-model history matching with the NVRS-CUDA adjoint (runs/norne_wf/adjoint_hm.py): log tail
    and the newest comparison page against aREKI (adjoint_hm_compare.py) (2026-12-16)."""
    wf = paths.RUNS / "norne_wf"
    # both matches (adjoint_hm_chain.py): from the prior mean, then from the champion
    f = wf / "adjoint_hm.log"
    lines = []
    for g in (f, wf / "adjoint_hm_champion.log"):
        if g.exists():
            lines += _undouble(g.read_text(encoding="utf-8", errors="replace").splitlines())
    lines = lines[-int(n):]
    rep = sorted((wf / "adjoint_hm").glob("2*/report.html"), key=lambda p: p.stat().st_mtime)
    newest = max((g.stat().st_mtime for g in (f, wf / "adjoint_hm_champion.log") if g.exists()), default=0)
    running = bool(lines) and time.time() - newest < 1800
    done = bool(lines) and "champion match" not in " ".join(lines) and any("pooled R2" in x for x in lines[-6:]) \
        and (wf / "adjoint_hm_champion.log").exists()
    # the NVRS-CUDA run in progress: newest run folder of the newest match, report step reached
    # (state_NNNN.bin) or the backward pass once the forward is done (2026-12-16)
    now = ""
    try:
        runs_ = sorted((wf / "adjoint_hm").glob("2*/*/out"), key=lambda p: p.stat().st_mtime)
        if runs_ and running:
            o_ = runs_[-1]
            st_ = sorted(o_.glob("state_*.bin"))
            k_ = int(st_[-1].stem.split("_")[1]) if st_ else 0
            back = (o_.parent / "nvrs.log").exists() is False and "dt_sequence.txt" in {q.name for q in o_.iterdir()}
            now = f"{o_.parent.parent.name} / {o_.parent.name}: " + \
                ("forward done, backward (adjoint) pass" if back else f"forward, report step {k_}")
    except OSError:
        pass
    return {"running": running and not done, "lines": lines, "file": str(f), "now": now,
            "report": str(rep[-1]) if rep else None, "built": rep[-1].stat().st_mtime if rep else 0}


@app.get("/api/norne/extlog/{step}")
def norne_extlog(step: str, n: int = 150, section: int = 0):
    """The last n lines of the log of a Norne step started outside the GUI (norne110.sh, post_train.sh):
    labelling writes runs/norne_wf/label*.log, every other step runs/norne_wf/norne110.log."""
    wf = paths.RUNS / "norne_wf"
    if step == "oot":  # oot_extrapolate.py: its own summary log, and inference.py's while that runs
        f = wf / "oot_run.log"
        lines = _undouble(f.read_text(errors="replace").splitlines()[-int(n):]) if f.exists() else []
        inf = wf / "inference_oot.log"
        if lines and "running the surrogate" in lines[-1] and inf.exists():
            with open(inf, "rb") as fh:
                fh.seek(0, 2); size = fh.tell(); fh.seek(max(0, size - 100_000))
                txt = fh.read().decode(errors="replace")
            lines += ["", f"---- {inf.name} (the run in progress) ----"] + \
                _undouble([x.split("\r")[-1] for x in txt.splitlines()][-int(n):])
        return {"file": str(f), "lines": lines}
    if step == "label":
        logs = sorted(wf.glob("label*.log"), key=lambda f: f.stat().st_mtime)
        f = logs[-1] if logs else wf / "norne110.log"
    else:
        f = wf / "norne110.log"
    if step in ("compare", "allsteps") and f.exists():
        # an inference rerun outside the chain (runs/norne_wf/inference_*.log) newer than the chain's
        # own compare section: show that one, it wrote the figures on the page
        import datetime as _dt
        # man = sorted((g for g in wf.glob("inference_*.log") if ("allsteps" in g.name) == (step == "allsteps")),
        man = sorted((g for g in wf.glob("inference_*.log") if ("allsteps" in g.name) == (step == "allsteps")
                      and "oot" not in g.name),
                     key=lambda g: g.stat().st_mtime)
        if man:
            k = f.read_bytes().rfind(_EXT_MARK[step][1].encode())
            t_chain = 0.0
            if k >= 0:
                ln = f.read_bytes()[k:k + 200].split(b"\n")[0].decode(errors="replace")
                try:
                    t_chain = _dt.datetime.strptime(ln[ln.index("(") + 1:ln.rindex(")")].replace(" GMT", ""),
                                                    "%a %b %d %H:%M:%S %Y").replace(tzinfo=_dt.timezone.utc).timestamp()
                except ValueError:
                    t_chain = 0.0
            if man[-1].stat().st_mtime > t_chain:
                with open(man[-1], "rb") as fh:
                    fh.seek(0, 2); size = fh.tell(); fh.seek(max(0, size - 200_000))
                    txt = fh.read().decode(errors="replace")
                lines = _undouble([x.split("\r")[-1] for x in txt.splitlines()][-3 * int(n):])
                return {"file": str(man[-1]), "lines": lines[-int(n):]}
    if not f.exists():
        return {"file": str(f), "lines": []}
    if step in _EXT_MARK and f.name == "norne110.log":
        # a step restarted or stopped by hand gets "== log cleared: <step> (date)" in the chain log
        # (runs/norne_wf/clear_logs.sh): nothing of the earlier run is shown after it
        data = f.read_bytes()
        if data.rfind(f"== log cleared: {step} ".encode()) > data.rfind(_EXT_MARK[step][0].encode()):
            return {"file": str(f), "lines": []}
    if section and step in _EXT_MARK and step != "label":
        # a finished step: its own section of the chain log, the newest one (start marker to exit marker)
        a, b = _EXT_MARK[step]
        data = f.read_bytes()
        i = data.rfind(a.encode())
        if i < 0:
            return {"file": str(f), "lines": []}
        j = data.find(b.encode(), i)
        j = len(data) if j < 0 else data.find(b"\n", j) + 1 or len(data)
        txt = data[max(i, j - 400_000):j].decode(errors="replace")
    else:
        with open(f, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 200_000))
            txt = fh.read().decode(errors="replace")
        # a running step: only its newest section, not the end of an earlier run before it
        if step in _EXT_MARK and step != "label":
            k = txt.rfind(_EXT_MARK[step][0])
            if k >= 0:
                txt = txt[k:]
    lines = _undouble([ln.split("\r")[-1] for ln in txt.splitlines()][-3 * int(n):])
    # return {"file": str(f), "lines": lines[-int(n):]}
    return {"file": _TIDY_ROOT.sub("", str(f)),
            "lines": _tidy(lines[-int(n):])}  # tidied for the page (2026-12-15)


_TIDY_ROOT = re.compile(r"(/mnt/g/|G:[\\/])NVIDIA[\\/]DevTech_work[\\/]physicsnemo_src[\\/]examples[\\/]"
                        r"reservoir_simulation[\\/]nvrs_cuda_resopt[\\/]")
_PS_NOISE = ("python.exe :", "At ", "char:", "+ ", "    + CategoryInfo", "    + FullyQualifiedErrorId")


def _tidy(lines):
    """2026-12-15 (user: the placement log does not look elegant): paths relative to nvrs_cuda_resopt, and no
    PowerShell stderr wrapping or Python warnings (the file:line, the warning and its source line)."""
    out, drop_src = [], False
    for ln in lines:
        s = ln.rstrip()
        if s.startswith(_PS_NOISE) or s == "At":
            continue
        if re.search(r"\.py:\d+:\s*$", s) or re.search(r"\.py:\d+: \w*Warning", s) or re.search(r"\.ps1:\d+\s*$", s):
            continue
        if re.match(r"^\s*\w*Warning: ", s):
            drop_src = True
            continue
        if drop_src and s.strip():
            drop_src = False
            continue
        if not s.strip() and out and not out[-1].strip():
            continue
        out.append(_TIDY_ROOT.sub("", s))
    while out and not out[0].strip():
        out.pop(0)
    return _box_matched(out)


def _box_matched(lines):
    """hm_to_deck.py's summary from before 2026-12-15 (loose lines) as the aligned box it prints now"""
    rows, keep, i0 = [], [], None
    for ln in lines:
        m = re.match(r"^matched model: (\S+) from (\S+)(.*)$", ln)
        if m:
            i0 = len(keep) if i0 is None else i0
            rows += [("matched model", m.group(1) + m.group(3).rstrip()), ("from", m.group(2))]
            continue
        m = re.match(r"^\s+posterior ensemble: (\d+) members -> (\S+)", ln)
        if m:
            rows.append(("posterior ensemble", f"{m.group(1)} members -> {m.group(2)}"))
            continue
        if rows and re.match(r"^\S+\.joblib:\w+\s*$", ln):
            continue
        m = re.match(r"^\s+-> (\S+)\s*$", ln)
        if rows and m:
            rows.append(("deck", m.group(1)))
            continue
        m = re.match(r"^\s+perm (\S+)\.\.(\S+) mD, poro (\S+)\.\.(\S+), faults (\S+)\.\.(\S+) \((\d+)\)", ln)
        if rows and m:
            g = m.groups()
            rows += [("permeability", f"{g[0]} to {g[1]} mD"), ("porosity", f"{g[2]} to {g[3]}"),
                     ("fault multipliers", f"{g[4]} to {g[5]} ({g[6]} faults)")]
            continue
        keep.append(ln)
    if not rows:
        return lines
    box = ["-" * 78, "  Matched model for well placement", "-" * 78] + [f"  {a:<35}{b}" for a, b in rows] + ["-" * 78]
    return keep[:i0] + box + keep[i0:]


def _undouble(lines, kmax=400):
    """Drop a block of lines repeated straight after itself (a log written twice, e.g. tee -a onto a
    file that is also the tee's own output, as the restart of 2026-12-11 14:28 left norne110.log)."""
    out, i, n = [], 0, len(lines)
    while i < n:
        for k in range(1, min(kmax, (n - i) // 2) + 1):
            if lines[i:i + k] == lines[i + k:i + 2 * k]:
                out.extend(lines[i:i + k]); i += 2 * k
                break
        else:
            out.append(lines[i]); i += 1
    return out


@app.get("/api/norne/running")
def norne_running():
    """Norne steps running anywhere, also outside the GUI (norne110.sh, post_train.sh)."""
    return _EXT


# ------------------------------------------------------------- MLflow
MLRUNS = paths.NORNE / "src" / "mlruns"
_ML_STATUS = {"1": "running", "2": "scheduled", "3": "finished", "4": "failed", "5": "killed"}


def _meta(f: Path) -> dict:
    out = {}
    for ln in f.read_text(errors="replace").splitlines():
        if ":" in ln and not ln.startswith(" "):
            k, v = ln.split(":", 1)
            out[k.strip()] = v.strip().strip("'\"")
    return out


def _last(f: Path):
    try:
        with open(f, "rb") as fh:
            fh.seek(0, 2)
            n = fh.tell()
            fh.seek(max(0, n - 400))
            ln = fh.read().decode(errors="replace").strip().splitlines()[-1].split()
        return float(ln[1]), int(ln[2])
    except Exception:
        return None, None


@app.get("/api/mlflow")
def mlflow_runs(limit: int = 40):
    runs = []
    if not MLRUNS.is_dir():
        return {"runs": [], "store": str(MLRUNS)}
    for e in MLRUNS.iterdir():
        if not (e / "meta.yaml").exists() or e.name == ".trash":
            continue
        em = _meta(e / "meta.yaml")
        if em.get("lifecycle_stage") == "deleted":
            continue
        for r in e.iterdir():
            if not (r / "meta.yaml").exists() or not (r / "metrics").is_dir():
                continue
            m = _meta(r / "meta.yaml")
            if m.get("lifecycle_stage") == "deleted":
                continue
            last = {}
            for k in ("selection_score", "training_loss", "Validation_loss"):
                v, st = _last(r / "metrics" / k)
                if v is not None:
                    last[k] = v
                    last["step"] = max(last.get("step", 0), st)
            upd = max((f.stat().st_mtime for f in (r / "metrics").iterdir()), default=0)
            st = _ML_STATUS.get(m.get("status", ""), m.get("status", ""))
            if st == "running" and time.time() - upd > 3600:  # never closed (killed or crashed)
                st = "ended"
            runs.append({"exp": e.name, "exp_name": em.get("name", e.name), "run": r.name, "updated": upd,
                         "name": m.get("run_name", r.name), "status": st,
                         "start": int(m.get("start_time") or 0) / 1000, "last": last,
                         "metrics": sorted(f.name for f in (r / "metrics").iterdir())})
    runs.sort(key=lambda x: -x["start"])
    return {"runs": runs[:limit], "store": str(MLRUNS)}


@app.get("/api/mlflow/{exp}/{run}")
def mlflow_series(exp: str, run: str, metrics: str = "training_loss,Validation_loss,selection_score"):
    d = (MLRUNS / exp / run / "metrics").resolve()
    if MLRUNS.resolve() not in d.parents or not d.is_dir():
        raise HTTPException(404)
    out = {}
    for k in metrics.split(","):
        f = d / Path(k).name
        if f.is_file():
            pts = []
            for ln in f.read_text(errors="replace").splitlines():
                p = ln.split()
                if len(p) >= 3:
                    try:
                        pts.append([int(p[2]), float(p[1])])
                    except ValueError:
                        pass
            out[k] = pts
    return out


# ------------------------------------------------- live well placement
@app.get("/api/opt/live")
def opt_live():
    f = paths.RUNS / "optimise" / "live.json"
    if not f.exists():
        return {"frames": [], "status": "none"}
    try:
        return json.loads(f.read_text())
    except ValueError:  # being written: the next poll gets it
        return {"frames": [], "status": "busy"}


# ---------------------------------------------------------------- results
@app.get("/api/results")
def results(under: str = ""):
    """Figures and reports the stages wrote; `under` keeps those whose path contains one of its
    comma-separated parts (a tab shows only its own step's results)."""
    out = []
    parts = [u for u in under.split(",") if u]
    for base in paths.RESULT_DIRS():
        if not base.exists():
            continue
        for f in base.rglob("*"):
            if parts and not any(u in f.as_posix() for u in parts):
                continue
            if f.suffix.lower() in (".png", ".gif", ".html", ".json", ".csv", ".txt", ".jpg") and f.stat().st_size < 50e6:
                out.append({"path": str(f), "name": f.name, "group": f.parent.name,
                            "mtime": f.stat().st_mtime, "size": f.stat().st_size})
    return sorted(out, key=lambda r: -r["mtime"])[:500]


@app.get("/api/file")
def get_file(path: str):
    f = Path(path).resolve()
    models = (paths.NORNE / "MODELS").resolve()  # the training-curve figures live next to the models
    if f.suffix.lower() == ".png" and (f.is_relative_to(models) or f == (paths.NORNE / "data" / "mps_preview.png").resolve()):
        return FileResponse(f)
    if not any(f.is_relative_to(b.resolve()) for b in paths.RESULT_DIRS() if b.exists()):
        raise HTTPException(403)
    return FileResponse(f)


def main():
    ap = argparse.ArgumentParser()
    # In the container the port is published to the host, which needs 0.0.0.0 inside.
    ap.add_argument("--host", default="0.0.0.0" if os.environ.get("NVRS_IN_CONTAINER") else "127.0.0.1")
    ap.add_argument("--port", type=int, default=8765 if os.environ.get("NVRS_IN_CONTAINER") else 8770)
    ap.add_argument("--nvrs-home", default=None,
                    help="NVRS build tree when it is not ~/.resopt/nvrs (same as RESOPT_NVRS_HOME)")
    a = ap.parse_args()
    import uvicorn
    print(f"NVRS_CUDA_RESOPT on http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
