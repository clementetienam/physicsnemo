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

"""Forward models for the well optimiser.

``nvrs_forward``  splices the candidate SCHEDULE into a base deck and runs
                  NVRS-CUDA (inside WSL on Windows), then reads field rates
                  from the ECLIPSE-format RSM summary it writes.
``crm_forward``   a capacitance-resistance proxy (Sayarpour et al. 2009) whose
                  inter-well connectivities come from the permeability field.
                  Seconds per evaluation, for screening and for tests.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from .npv import Profile
from .wells import Plan


# --------------------------------------------------------------------------- CRM
class CRMProxy:
    """q_j(t) = q_j(t0) e^{-dt/tau_j} + (1 - e^{-dt/tau_j}) sum_i f_ij I_i  (CRMP),
    fractional flow f_o = 1 / (1 + a W_i^b)  (Gentil power law on cumulative injection).
    Connectivity f_ij proportional to harmonic-mean permeability along the line
    i -> j divided by distance, normalised so sum_j f_ij <= 1 per injector."""

    def __init__(self, perm: np.ndarray, actnum: np.ndarray, t_end=3650.0, n_steps=40,
                 tau=60.0, primary_rate=8000.0, a=4e-10, b=1.4, pv_scale=1.0):
        # a: f_o = 1/(1 + a W^b) reaches 0.5 at W = a^(-1/b) ~ 5e6 sm3 of water routed
        # to the producer, about one Norne producer-drainage pore volume.
        self.perm = np.where(actnum, perm, np.nan)
        self.t = np.linspace(t_end / n_steps, t_end, n_steps)
        self.tau, self.q0, self.a, self.b = tau, primary_rate, a, b
        self.pv = pv_scale

    def _kline(self, p, q, n=24):
        ii = np.linspace(p[0], q[0], n).round().astype(int)
        jj = np.linspace(p[1], q[1], n).round().astype(int)
        k = self.perm[ii, jj, :]
        k = k[np.isfinite(k).any(axis=1)]                  # columns with at least one active cell
        col = np.nanmean(k, axis=1) if len(k) else np.empty(0)
        return 0.0 if col.size == 0 else len(col) / np.sum(1.0 / np.maximum(col, 1e-3))

    def __call__(self, plan: Plan) -> Profile:
        prods = [w for w in plan.wells if w.kind == "PROD"]
        injs = [w for w in plan.wells if w.kind == "INJ"]
        K = len(self.t)
        dt = np.diff(np.concatenate([[0.0], self.t]))
        F = np.zeros((len(injs), len(prods)))
        for a_, w in enumerate(injs):
            for b_, p in enumerate(prods):
                d = np.hypot(w.i - p.i, w.j - p.j) + 1.0
                F[a_, b_] = self._kline((w.i - 1, w.j - 1), (p.i - 1, p.j - 1)) / d
            s = F[a_].sum()
            if s > 0:
                F[a_] *= min(1.0, 0.95) / s
        inj = np.array([w.rate for w in injs])
        # producer quality: mean completed-interval permeability
        qual = np.array([np.nanmean(self.perm[p.i - 1, p.j - 1, p.k1 - 1:p.k2]) for p in prods])
        qual = np.nan_to_num(qual / np.nanmean(self.perm), nan=0.1)
        q_liq = self.q0 * qual
        qo = np.zeros(K); qw = np.zeros(K)
        Wi = np.zeros(len(prods))
        for k in range(K):
            e = np.exp(-dt[k] / self.tau)
            supported = inj @ F if len(injs) else np.zeros(len(prods))
            q_liq = q_liq * e + (1 - e) * (supported + 0.15 * self.q0 * qual)
            Wi += supported * dt[k]
            fo = 1.0 / (1.0 + self.a * Wi ** self.b)
            qo[k] = np.sum(q_liq * fo)
            qw[k] = np.sum(q_liq * (1 - fo))
        return Profile(self.t, qo, 0.5 * qo, qw, np.full(K, inj.sum()), len(prods), len(injs))


# ----------------------------------------------------------------- per-well hybrid
class PerWellForward:
    """Producer rates from the per-well hybrid well model (PW-HYBRID) on the history-matched model, for
    any number of wells at any location: surrogate/src/perwell_service.py runs once inside WSL on the GPU
    and answers one plan per call.  Its report times (the training steps, days) are stretched over the
    horizon.  Injected water is costed from the plan's injection rates; the per-well states are those of
    the matched model, so injectors do not change the producers' predicted rates."""

    SERVICE, LABEL = "perwell_service.py", "per-well hybrid"

    # def __init__(self, t_end=3650.0, venv="/root/physicsnemo_venv", src=None, gpu="1"):
    def __init__(self, t_end=3650.0, venv=None, src=None, gpu="1"):
        import sys as _sys
        import threading
        # the environment the service runs in: NORNE_VENV if set; from Windows the WSL venv; on Linux the
        # Python running this (a venv or the container's own); activated only if it has bin/activate
        venv = venv or os.environ.get("NORNE_VENV") or ("/root/physicsnemo_venv" if os.name == "nt" else _sys.prefix)
        src = src or _wsl_path(Path(__file__).resolve().parents[2] / "surrogate" / "src")
        # cmd = (f"source {venv}/bin/activate && cd {src} && CUDA_DEVICE_ORDER=PCI_BUS_ID "
        #        f"CUDA_VISIBLE_DEVICES={gpu} python -u perwell_service.py")
        # cmd = (f"source {venv}/bin/activate && cd {src} && CUDA_DEVICE_ORDER=PCI_BUS_ID "
        #        f"CUDA_VISIBLE_DEVICES={gpu} python -u {self.SERVICE}")
        cmd = (f"{{ [ -f {venv}/bin/activate ] && source {venv}/bin/activate; true; }} && cd {src} && "
               f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} python -u {self.SERVICE}")
        argv = ["wsl", "-e", "bash", "-lc", cmd] if os.name == "nt" else ["bash", "-lc", cmd]
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        import json as _json
        self._json = _json
        head = self._json.loads(self.proc.stdout.readline() or "{}")
        if not head.get("ready"):
            raise RuntimeError(f"{self.SERVICE} did not start (see its stderr)")
        self.model = head["model"]
        t = np.asarray(head["t_days"], float)
        # self.t = t / t[-1] * t_end
        # the report days as they are (the matched model's states end at the history, 3312 days): stretching
        # them over the horizon put day 3312's rates at 3650 and gave NVRS-CUDA a different time axis
        self.t = t
        self.orat, self.wrat, self.grat = (head.get(k) for k in ("orat", "wrat", "grat"))
        self._lock = threading.Lock()
        self.seconds = head.get("seconds")

    def summary(self):
        """(setting, value) rows for the log"""
        rows = [("Forward model", f"{self.LABEL} ({self.model})"),
                ("Report days", f"{len(self.t)}, day {self.t[0]:g} to {self.t[-1]:g}"),
                ("New producers", f"oil-rate target {self.orat or 0:,.0f} sm3/day")]
        cards = getattr(self, "_cards", None)
        if cards:
            rows += [("GPUs", str(len(cards))), ("First forecast, with start-up", f"{max(c.seconds or 0 for c in cards):.0f} s")]
        return rows

    def request(self, plan):
        return [dict(i=w.i, j=w.j, k1=w.k1, k2=w.k2) for w in plan.wells if w.kind == "PROD"]

    def rates(self, plan: Plan) -> np.ndarray:
        """(n_producers, T, 3) WOPR, WWPR, WGPR in sm3/day."""
        if not plan.n_prod:
            return np.zeros((0, len(self.t), 3))
        prods = self.request(plan)
        with self._lock:  # the GA evaluates plans on threads; one request at a time
            self.proc.stdin.write(self._json.dumps({"wells": prods}) + "\n")
            self.proc.stdin.flush()
            r = self._json.loads(self.proc.stdout.readline())
        if "error" in r:
            raise RuntimeError(f"{self.SERVICE}: {r['error']}")
        return np.asarray(r["rates"], float)

    def __call__(self, plan: Plan) -> Profile:
        q = self.rates(plan)
        K = len(self.t)
        inj = sum(w.rate for w in plan.wells if w.kind == "INJ")
        qo, qw, qg = (q[..., i].sum(0) if len(q) else np.zeros(K) for i in range(3))
        return Profile(self.t, qo, qg, qw, np.full(K, float(inj)), plan.n_prod, plan.n_inj,
                       extra={"per_well": q, "model": self.model})

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()


class AnalyticForward(PerWellForward):
    """Producer rates from the analytical well model (NVRS-CUDA's producer equations, method A) on the
    history-matched model's states, for any number of new wells (surrogate/src/analytic_service.py)."""
    SERVICE, LABEL = "analytic_service.py", "analytical well model (A)"


class LabelFreeForward(PerWellForward):
    """The label-free forecast (training_mode physics) with the plan's wells inside the equations: they change the
    pressure and saturations of the matched model, and injectors count (surrogate/src/label_free_service.py)."""
    LABEL = "label-free forecast"

    def __init__(self, base_deck, t_end=3650.0, gpu="1", **k):
        """gpu: one card or a list "0,1,2,3"; each card runs its own service and a population is shared between them"""
        from concurrent.futures import ThreadPoolExecutor
        self.SERVICE = f"label_free_service.py '{_wsl_path(Path(base_deck))}'"
        cards = [g.strip() for g in str(gpu).split(",") if g.strip()]
        self._done, self._pool = {}, ThreadPoolExecutor(len(cards))     # plans already forecast: their rates
        others = [self._pool.submit(LabelFreeForward, base_deck, t_end, g, **k) for g in cards[1:]]
        super().__init__(t_end=t_end, gpu=cards[0], **k)
        self._cards = [self] + [o.result() for o in others]

    def _ask(self, plans):
        with self._lock:
            self.proc.stdin.write(self._json.dumps({"plans": plans}) + "\n")
            self.proc.stdin.flush()
            r = self._json.loads(self.proc.stdout.readline() or '{"error": "the service ended"}')
        if "error" in r:
            raise RuntimeError(f"{self.SERVICE}: {r['error']}")
        return [np.asarray(q, float) for q in r["rates"]]

    def many(self, plans):
        """the profiles of a whole population: each new plan is forecast once, in batches over the cards"""
        asked = {}
        for p in plans:
            key = self._json.dumps(self.request(p))
            if p.n_prod and key not in self._done:
                asked[key] = self.request(p)
        keys = list(asked)
        shares = [keys[g::len(self._cards)] for g in range(len(self._cards))]
        runs = [(s, self._pool.submit(c._ask, [asked[v] for v in s])) for c, s in zip(self._cards, shares) if s]
        for s, r in runs:
            self._done.update(zip(s, r.result()))
        return [self(p) for p in plans]

    def rates(self, plan):
        if not plan.n_prod:
            return np.zeros((0, len(self.t), 3))
        key = self._json.dumps(self.request(plan))
        if key not in self._done:
            self._done[key] = self._ask([self.request(plan)])[0]
        return self._done[key]

    def close(self):
        for c in self._cards[1:]:
            c.close()
        super().close()

    def request(self, plan):
        return [dict(name=w.name, kind=w.kind, i=w.i, j=w.j, k1=w.k1, k2=w.k2, rate=float(w.rate or 0)) for w in plan.wells]


# ------------------------------------------------------------------------- NVRS
_SCHED = re.compile(r"^\s*SCHEDULE\b", re.M)


def _wsl_path(p: Path) -> str:
    p = p.resolve()
    if os.name != "nt":          # already a Linux path (a cluster or bare-metal run): no drive letter to map
        return p.as_posix()
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


def _deck_text(deck: Path) -> str:
    """Deck text with a data-relative FIELDDECK made absolute (resopt decks/)."""
    from resopt.paths import deck_text
    return deck_text(deck)


class NVRSForward:
    """Run NVRS-CUDA on ``base_deck`` with the candidate's wells.

    The base deck's SCHEDULE is replaced by the plan's WELSPECS/COMPDAT/controls
    followed by a TSTEP block covering ``t_end`` in ``n_report`` steps.  Runs are
    pinned round-robin to the visible GPUs (CUDA_VISIBLE_DEVICES), so a
    population of size 2N keeps two GPUs busy.
    """

    def __init__(self, base_deck: Path, nvrs_bin: str = "nvrs_cuda", t_end=3650.0, n_report=40,
                 prod_bhp=150.0, inj_bhp_max=450.0, gpus=(0, 1), extra_keywords: str = "",
                 use_wsl: bool | None = None, workdir: Path | None = None, keep_history: bool = False,
                 prod_orat: float | None = None):
        self.base = Path(base_deck)
        self.bin = nvrs_bin
        self.t_end, self.n = t_end, n_report
        self.prod_bhp, self.inj_bhp = prod_bhp, inj_bhp_max
        self.gpus = list(gpus)
        self.extra = extra_keywords
        # keep_history: the plan's wells are ADDED to the field deck's history schedule (the case the
        # per-well forward models: the matched model's states come from the history wells), instead of
        # replacing it; the profile is then the plan's wells only. prod_orat: the producers' oil target.
        self.keep_history, self.prod_orat = keep_history, prod_orat
        self.use_wsl = (os.name == "nt") if use_wsl is None else use_wsl
        self.workdir = Path(workdir or tempfile.gettempdir()) / "resopt_runs"
        self.progress = 0  # seconds between progress lines; 0: none
        self._next = 0

    def deck_text(self, plan: Plan) -> str:
        base = _deck_text(self.base)
        m = _SCHED.search(base)
        head = base[: m.start()] if m else base
        step = self.t_end / self.n
        tstep = f"TSTEP\n  {self.n}*{step:g} /\n"
        return f"{head}\n{self.extra}\nSCHEDULE\n{plan.schedule(self.prod_bhp, self.inj_bhp)}\n{tstep}END\n"

    @staticmethod
    def _link_dir(src: Path, dst: Path, skip=()):
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():  # INCLUDE files resolve relative to the deck
            if f.is_file() and f not in skip and not (dst / f.name).exists():
                try:
                    os.link(f, dst / f.name)
                except OSError:
                    shutil.copy2(f, dst / f.name)

    def _field_deck(self, run: Path, plan: Plan):
        """A wrapper deck with FIELDDECK (Norne) takes its wells and schedule from the field deck,
        so the plan goes there: the field deck's SCHEDULE section is replaced by the plan's wells
        and a TSTEP block, in a copy beside its include files.  Returns the wrapper text, or None
        when the base deck has no FIELDDECK."""
        base = _deck_text(self.base)
        m = re.search(r"^FIELDDECK\s+(\S+)", base, re.M)
        if not m:
            return None
        fd = m[1]
        if os.name == "nt" and fd.startswith("/mnt/"):  # the wrapper holds a WSL path
            fd = f"{fd[5].upper()}:{fd[6:]}"
        fd = Path(fd) if Path(fd).is_absolute() else self.base.parent / fd
        fdir = run / "field"
        self._link_dir(fd.parent, fdir, skip=(fd,))
        txt = fd.read_text(errors="replace").replace("\r", "")
        s = _SCHED.search(txt)
        head = txt[: s.start()] if s else txt
        step = self.t_end / self.n
        if self.keep_history and s:
            # the history schedule kept, the plan's wells opened at its start
            tail = txt[s.end():]
            (fdir / fd.name).write_text(f"{head}SCHEDULE\n{plan.schedule(self.prod_bhp, self.inj_bhp, self.prod_orat)}\n"
                                        f"{tail}", newline="\n")
        else:
            (fdir / fd.name).write_text(f"{head}SCHEDULE\n{plan.schedule(self.prod_bhp, self.inj_bhp, self.prod_orat)}\n"
                                        f"TSTEP\n  {self.n}*{step:g} /\nEND\n", newline="\n")
        new = _wsl_path(fdir / fd.name) if self.use_wsl else str(fdir / fd.name)
        base = re.sub(r"^FIELDDECK\s+\S+", f"FIELDDECK  {new}", base, count=1, flags=re.M)
        base = re.sub(r"^OUTDIR\s+.*$", "", base, flags=re.M)  # OUTDIR is set per run below
        # return f"{base}\n{self.extra}\n"
        # the Norne template ends runs at TEND 3312 (the history): run to the placement horizon instead
        # (an appended TEND takes effect, as the out-of-time test's 258-step run showed)
        return f"{base}\n{self.extra}\nTEND      {self.t_end:g}\n"

    def __call__(self, plan: Plan) -> Profile:
        run = self.workdir / uuid.uuid4().hex[:10]
        run.mkdir(parents=True, exist_ok=True)
        self._link_dir(self.base.parent, run, skip=(self.base,))
        deck = run / "CASE.DATA"
        wrapped = self._field_deck(run, plan)
        if wrapped is not None:
            deck.write_text(wrapped + f"\nOUTDIR {run.name}_out\n")
        else:
            deck.write_text(self.deck_text(plan) + f"\nOUTDIR {run.name}_out\n")
        gpu = self.gpus[self._next % len(self.gpus)]
        self._next += 1
        if self.use_wsl:
            cmd = ["wsl", "-d", "Ubuntu-24.04", "--", "bash", "-lc",
                   f"cd {_wsl_path(run)} && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} "
                   f"mpirun --bind-to none -n 1 {self.bin} CASE.DATA"]
            env = None
        else:
            # always through mpirun: a program started without it can wait forever for the job's MPI server
            cmd = ["mpirun", "--bind-to", "none", "-n", "1", self.bin, "CASE.DATA"]
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu), "NVRS_AUTOPLOT": "0"}
        with open(run / "nvrs.log", "w") as out:      # written as it runs, so a slow run can be followed
            r = subprocess.Popen(cmd, cwd=run, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
            t0 = time.time()
            while True:
                try:
                    r.wait(timeout=self.progress or None)
                    break
                except subprocess.TimeoutExpired:
                    step = re.findall(r"^ +(\d+/\d+) +[\d.]+ ", (run / "nvrs.log").read_text(errors="replace"), re.M)
                    print(f"    NVRS-CUDA running: report step {step[-1] if step else 'not started yet'}, "
                          f"{time.time() - t0:.0f} s (log: {run / 'nvrs.log'})", flush=True)
        rsm = next((run / f"{run.name}_out").rglob("*.RSM"), None)
        if r.returncode != 0 or rsm is None:
            raise RuntimeError(f"NVRS failed in {run} (exit {r.returncode}); see nvrs.log")
        if self.keep_history:
            return read_plan_wells(rsm.parent, plan)
        return read_rsm_profile(rsm, plan)


_CWD_LOCK = threading.Lock()  # os.chdir is process-wide: one summary read at a time


def read_plan_wells(out: Path, plan: Plan) -> Profile:
    """The plan's own wells from the run's UNSMRY (METRIC, sm3/day, the per-well forward's units): oil,
    gas and water summed over its producers, water injection over its injectors, at every report day."""
    import sys as _sys
    src = Path(__file__).resolve().parents[2] / "surrogate" / "src"
    if str(src) not in _sys.path:
        _sys.path.insert(0, str(src))
    from utils.ecl_binary import EclBinaryParser
    from utils.array_utils import find_first_numeric_row
    smry = next(Path(out).glob("*.UNSMRY"))
    # here = os.getcwd()
    # os.chdir(smry.parent)
    # try:
    #     vec = EclBinaryParser(smry.stem).read_vectors()
    # finally:
    #     os.chdir(here)
    # (2026-12-16) The working directory is per process: with several runs read at once from threads
    # (placement's pool), one thread's chdir sent another to a different run's FULLNORNE.UNSMRY, so a plan
    # could be scored with another plan's rates. The chdir and the read are now one critical section.
    with _CWD_LOCK:
        here = os.getcwd()
        os.chdir(smry.parent)
        try:
            vec = EclBinaryParser(smry.stem).read_vectors()
        finally:
            os.chdir(here)

    def col(key, names):
        v = vec.get(key)
        if v is None:
            return None
        names = [n for n in names if n in v.columns]
        if not names:
            return None
        r0 = find_first_numeric_row(v[names])
        return v[names].iloc[r0:].to_numpy(float).sum(1)
    tv = vec["TIME"]
    t = tv.iloc[find_first_numeric_row(tv):].to_numpy(float).ravel()
    pr = [w.name for w in plan.wells if w.kind == "PROD"]
    ij = [w.name for w in plan.wells if w.kind == "INJ"]
    z = np.zeros(len(t))
    qo, qg, qw = (col(k, pr) for k in ("WOPR", "WGPR", "WWPR"))
    qi = col("WWIR", ij)
    # if qo is None:
    #     raise RuntimeError(f"the plan's producers {pr} are not in {smry} (summary section)")
    # return Profile(t, qo, z if qg is None else qg, z if qw is None else qw, z if qi is None else qi,
    #                plan.n_prod, plan.n_inj)
    if qo is None and pr:
        raise RuntimeError(f"the plan's producers {pr} are not in {smry} (summary section)")
    # (2026-12-16) the field's rates from the same file, for a field-level objective (the new wells take oil from
    # the history producers, so their own NPV is not the field's gain); a plan with no wells gives the field alone

    def fcol(key):
        v = vec.get(key)
        if v is None:
            return z
        return v.iloc[find_first_numeric_row(v):].to_numpy(float)[:, 0]
    fld = {"t": t, **{k: fcol(k) for k in ("FOPR", "FGPR", "FWPR", "FWIR")}}
    return Profile(t, z if qo is None else qo, z if qg is None else qg, z if qw is None else qw,
                   z if qi is None else qi, plan.n_prod, plan.n_inj, extra={"field": fld})


def read_rsm_profile(rsm: Path, plan: Plan) -> Profile:
    """Parse an ECLIPSE RSM file for TIME, FOPR, FGPR, FWPR, FWIR."""
    cols: dict[str, list[float]] = {}
    lines = rsm.read_text(errors="replace").splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("TIME") or " TIME " in f" {lines[i]} ":
            names = lines[i].split()
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or not re.match(r"^\s*-?\d", lines[j])):
                j += 1
            while j < len(lines) and re.match(r"^\s*-?\d", lines[j]):
                vals = lines[j].split()
                for n, v in zip(names, vals):
                    try:
                        cols.setdefault(n, []).append(float(v))
                    except ValueError:
                        pass
                j += 1
            i = j
        else:
            i += 1
    # get = lambda k: np.asarray(cols.get(k, [0.0] * len(cols.get("TIME", [0.0]))))  # noqa: E731
    # t = get("TIME")
    # return Profile(t, get("FOPR"), get("FGPR"), get("FWPR"), get("FWIR"), plan.n_prod, plan.n_inj)
    # Per column, a value that does not parse is skipped, so the columns can end up with different
    # lengths (40 vs 37 on a 2026-12-13 placement run). Key every value by its row's TIME instead:
    # all vectors share one time axis, a missing value is 0.
    by_t: dict[float, dict[str, float]] = {}
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("TIME") or " TIME " in f" {lines[i]} ":
            names = lines[i].split()
            j = i + 1
            # the header has units, well numbers ("5 5 5 6") and well names under it, then a dashed
            # line: the data start after the dashes (a well-number line would otherwise read as data)
            k = j
            while k < len(lines) and k < i + 8 and not lines[k].strip().startswith("---"):
                k += 1
            if k < len(lines) and lines[k].strip().startswith("---"):
                j = k + 1
            while j < len(lines) and (not lines[j].strip() or not re.match(r"^\s*-?\d", lines[j])):
                j += 1
            while j < len(lines) and re.match(r"^\s*-?\d", lines[j]):
                row = {}
                for n, v in zip(names, lines[j].split()):
                    try:
                        row[n] = float(v)
                    except ValueError:
                        pass
                if "TIME" in row:
                    by_t.setdefault(row["TIME"], {}).update(row)
                j += 1
            i = j
        else:
            i += 1
    if not by_t:  # no TIME column parsed: the old per-column reading
        get = lambda k: np.asarray(cols.get(k, [0.0] * len(cols.get("TIME", [0.0]))))  # noqa: E731
        return Profile(get("TIME"), get("FOPR"), get("FGPR"), get("FWPR"), get("FWIR"), plan.n_prod, plan.n_inj)
    ts = sorted(by_t)
    get = lambda k: np.asarray([by_t[x].get(k, 0.0) for x in ts], float)  # noqa: E731
    return Profile(np.asarray(ts, float), get("FOPR"), get("FGPR"), get("FWPR"), get("FWIR"),
                   plan.n_prod, plan.n_inj)
