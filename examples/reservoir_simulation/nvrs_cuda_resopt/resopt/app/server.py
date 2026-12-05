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

"""NVRS_CUDA_RESOPT server: one page, a JSON API, background jobs with live logs.

    python -m resopt.app.server            # http://127.0.0.1:8770
    python -m resopt.app.server --host 0.0.0.0 --port 8770   # serve to the LAN

Everything heavy (NVRS runs, training, history matching, optimisation) runs as a
job: a subprocess whose stdout is captured line by line and streamed to the page
over Server-Sent Events, so the browser can be closed and reopened mid-run.
"""

from __future__ import annotations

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

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from resopt import paths
from resopt.app import config_schema
from resopt.deckassist import lint as deck_lint
from resopt.deckassist import llm_help

app = FastAPI(title="NVRS_CUDA_RESOPT")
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
                                     text=True, bufsize=1, env={**os.environ, **(env or {}),
                                                                "PYTHONUNBUFFERED": "1"})
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for ln in self.proc.stdout:
            self.lines.append(ln.rstrip("\n"))
        self.rc = self.proc.wait()
        self.status = "done" if self.rc == 0 else ("stopped" if self.status == "stopping" else "failed")
        self.t1 = time.time()

    def info(self):
        return {"id": self.id, "name": self.name, "status": self.status, "rc": self.rc,
                "cmd": " ".join(self.cmd), "elapsed": (self.t1 or time.time()) - self.t0,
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
    return (STATIC / "index.html").read_text(encoding="utf-8")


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


@app.get("/api/keywords")
def keywords():
    return llm_help.keyword_db()


@app.post("/api/lint")
def lint(req: LintReq):
    return deck_lint.lint(req.text)


@app.post("/api/ask")
def ask(req: AskReq):
    return llm_help.ask(req.question, req.excerpt)


@app.get("/api/decks")
def decks():
    out = []
    for base in (paths.DECKS, paths.NORNE / "simulator_data", paths.USER_DECKS):
        if base.exists():
            out += [{"name": f.name, "path": str(f)} for f in sorted(base.glob("*.DATA"))]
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
CONFIGS = {"norne": lambda: paths.NORNE_CONFIG, "resopt": lambda: paths.RESOPT_CONFIG}


@app.get("/api/config/{which}")
def get_config(which: str):
    if which not in CONFIGS:
        raise HTTPException(404)
    p = CONFIGS[which]()
    return {"path": str(p), "fields": config_schema.schema(p)}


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


@app.post("/api/nvrs")
def nvrs(req: NvrsReq):
    argv = ["-m", "resopt.pipeline", "nvrs", "--deck", req.deck, "--backends", req.backends,
            "--gpu", str(req.gpu)]
    if req.extra:
        argv += ["--extra", req.extra]
    if req.no_opm:
        argv += ["--no-opm"]
    return start_job(f"nvrs:{Path(req.deck).stem}:{req.backends}", py(*argv))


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
    j.status = "stopping"
    j.proc.terminate()
    return j.info()


# ---------------------------------------------------------------- results
@app.get("/api/results")
def results():
    out = []
    for base in paths.RESULT_DIRS():
        if not base.exists():
            continue
        for f in base.rglob("*"):
            if f.suffix.lower() in (".png", ".gif", ".html", ".json", ".csv", ".txt", ".jpg") and f.stat().st_size < 50e6:
                out.append({"path": str(f), "name": f.name, "group": f.parent.name,
                            "mtime": f.stat().st_mtime, "size": f.stat().st_size})
    return sorted(out, key=lambda r: -r["mtime"])[:500]


@app.get("/api/file")
def get_file(path: str):
    f = Path(path).resolve()
    if not any(f.is_relative_to(b.resolve()) for b in paths.RESULT_DIRS() if b.exists()):
        raise HTTPException(403)
    return FileResponse(f)


def main():
    ap = argparse.ArgumentParser()
    # In the container the port is published to the host, which needs 0.0.0.0 inside.
    ap.add_argument("--host", default="0.0.0.0" if os.environ.get("NVRS_IN_CONTAINER") else "127.0.0.1")
    ap.add_argument("--port", type=int, default=8765 if os.environ.get("NVRS_IN_CONTAINER") else 8770)
    a = ap.parse_args()
    import uvicorn
    print(f"NVRS_CUDA_RESOPT on http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
