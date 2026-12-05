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

"""Learn the timestep that converges without chopping, and impose it via DTSEQFILE.

Data (from ordinary NVRS runs, no instrumentation needed)
  * OUTDIR/dt_sequence.txt   accepted substeps  "t_start dt"   -> lower bounds
  * the run log              "[chop] step N: X days did not converge"
                              and "step N did not converge" lines -> upper bounds
  * the deck SCHEDULE        report times and well-control events -> features

Target
  For report step k, y_k = log(max accepted substep length in k).  Steps with a
  recorded failure at length f_k are *censored*: the safe length is below f_k.
  We regress a low quantile tau of y (pinball loss), so the prediction errs short:
  P(chop) ~ tau if the model is calibrated, while each correct step saves
  (dt_rep / dt_pred) - (dt_rep / dt_controller) substeps.

Models
  * ``QuantileGBM``  gradient-boosted trees, scikit-learn, quantile loss (the
                     "simple ML" baseline; trains in seconds on CPU)
  * ``FNO1dDt``      Fourier neural operator over the report-step axis:
                     input channels = schedule features per step, output =
                     log dt per step; spectral layers see the whole schedule,
                     so an upcoming control change can shorten steps ahead of
                     it.  Pinball loss, plus a hinge on censored failures:
                     max(0, yhat - log f_k).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "JLY", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}
MONTHS["JLY"] = 7
MONTHS.update({"AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12})

CONTROL_KWS = ("WCONHIST", "WCONINJH", "WCONPROD", "WCONINJE", "WELOPEN", "COMPDAT", "WELSPECS",
               "GCONINJE", "WECON", "WTEST")
FEATURES = ["log_dt_rep", "t_frac", "n_events", "n_open", "n_shut", "n_new_wells",
            "log_prod_rate", "log_inj_rate", "d_log_prod", "d_log_inj", "events_next", "events_prev",
            "since_event"]


# ----------------------------------------------------------------- deck parsing
def _expand_includes(path: Path, seen=None) -> list[str]:
    seen = seen or set()
    path = path.resolve()
    if path in seen or not path.exists():
        return []
    seen.add(path)
    out, lines = [], path.read_text(errors="replace").splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].split("--", 1)[0].strip()
        if s.upper() == "INCLUDE":
            j = i + 1
            while j < len(lines) and not lines[j].split("--", 1)[0].strip():
                j += 1
            inc = lines[j].split("--", 1)[0].strip().rstrip("/").strip().strip("'\"")
            out += _expand_includes(path.parent / inc, seen)
            i = j + 1
            continue
        out.append(lines[i])
        i += 1
    return out


def _records(lines, i):
    """Collect records after a keyword at lines[i] until a lone '/'. Returns (records, next_i)."""
    recs, j = [], i + 1
    while j < len(lines):
        s = lines[j].split("--", 1)[0].strip()
        j += 1
        if not s:
            continue
        if s == "/":
            break
        recs.append(s.rstrip("/").strip())
    return recs, j


def _num(tok: str) -> float:
    tok = tok.strip("'\"")
    if "*" in tok:
        return float("nan")
    try:
        return float(tok)
    except ValueError:
        return float("nan")


@dataclass
class ReportStep:
    t0: float
    t1: float
    n_events: int = 0
    n_open: int = 0
    n_shut: int = 0
    n_new_wells: int = 0
    prod_rate: float = 0.0
    inj_rate: float = 0.0


def schedule_steps(deck: Path) -> list[ReportStep]:
    """Report steps of an ECLIPSE deck with the well events that precede each one."""
    lines = _expand_includes(Path(deck))
    start = None
    for i, ln in enumerate(lines):
        if ln.split("--", 1)[0].strip().upper() == "START":
            recs, _ = _records(lines, i)
            if recs:
                d, m, y = recs[0].replace("'", "").split()[:3]
                start = datetime(int(y), MONTHS[m.upper()[:3]], int(d))
            break
    try:
        i0 = next(i for i, ln in enumerate(lines) if ln.split("--", 1)[0].strip().upper() == "SCHEDULE")
    except StopIteration:
        return []
    t, steps = 0.0, []
    pend = ReportStep(0, 0)
    prod, inj = {}, {}
    i = i0 + 1
    while i < len(lines):
        kw = lines[i].split("--", 1)[0].strip().upper()
        if kw in CONTROL_KWS:
            recs, i = _records(lines, i)
            pend.n_events += len(recs)
            for r in recs:
                tok = r.split()
                name = tok[0].strip("'\"")
                status = tok[1].strip("'\"").upper() if len(tok) > 1 else ""
                if kw == "WELSPECS":
                    pend.n_new_wells += 1
                elif kw == "WELOPEN":
                    pend.n_open += status == "OPEN"
                    pend.n_shut += status in ("SHUT", "STOP")
                elif kw in ("WCONHIST", "WCONPROD"):
                    q = np.nansum([_num(x) for x in tok[3:5]])  # liquid: ORAT + WRAT
                    prod[name] = 0.0 if status in ("SHUT", "STOP") else q
                    pend.n_shut += status in ("SHUT", "STOP")
                elif kw in ("WCONINJH", "WCONINJE"):
                    st = (tok[2] if len(tok) > 2 else "").strip("'\"").upper()
                    q = _num(tok[3]) if kw == "WCONINJH" else _num(tok[4]) if len(tok) > 4 else float("nan")
                    inj[name] = 0.0 if st in ("SHUT", "STOP") else (0.0 if math.isnan(q) else q)
            continue
        if kw in ("TSTEP", "DATES"):
            recs, i = _records(lines, i)
            if kw == "TSTEP":
                lens = []
                for r in recs:
                    for tok in r.split():
                        if "*" in tok:
                            n, v = tok.split("*")
                            lens += [float(v)] * int(n)
                        else:
                            lens.append(float(tok))
            else:
                lens = []
                for r in recs:
                    d, m, y = r.replace("'", "").split()[:3]
                    when = datetime(int(y), MONTHS[m.upper()[:3]], int(d))
                    lens.append((when - (start + timedelta(days=t + sum(lens)))).days)
            for L in lens:
                if L <= 0:
                    continue
                pend.t0, pend.t1 = t, t + L
                pend.prod_rate = float(sum(prod.values()))
                pend.inj_rate = float(sum(inj.values()))
                steps.append(pend)
                t += L
                pend = ReportStep(t, t)
            continue
        if kw == "END":
            break
        i += 1
    return steps


def feature_matrix(steps: list[ReportStep]) -> np.ndarray:
    T = steps[-1].t1 if steps else 1.0
    ev = np.array([s.n_events for s in steps], float)
    lp = np.log1p([s.prod_rate for s in steps])
    li = np.log1p([s.inj_rate for s in steps])
    since, last = [], -1
    for k, s in enumerate(steps):
        if s.n_events:
            last = k
        since.append(k - last if last >= 0 else k + 1)
    X = np.column_stack([
        np.log([s.t1 - s.t0 for s in steps]),
        [s.t0 / T for s in steps],
        ev, [s.n_open for s in steps], [s.n_shut for s in steps], [s.n_new_wells for s in steps],
        lp, li, np.diff(lp, prepend=lp[:1]), np.diff(li, prepend=li[:1]),
        np.concatenate([ev[1:], [0]]), np.concatenate([[0], ev[:-1]]), np.log1p(since),
    ])
    return X


# ------------------------------------------------------------- run log parsing
_CHOP_A = re.compile(r"\[chop\] step (\d+): ([0-9.eE+-]+) days did not converge")
_CHOP_B = re.compile(r"\[chop\] step (\d+) did not converge; retrying with[^0-9]*([0-9.eE+-]+)")


def labels_from_run(steps: list[ReportStep], dt_seq: Path, log: Path | None):
    """y[k] = log(max accepted substep in step k); f[k] = log(min failed length) or +inf."""
    seq = np.loadtxt(dt_seq, comments="#", ndmin=2)
    y = np.full(len(steps), np.nan)
    for k, s in enumerate(steps):
        m = (seq[:, 0] >= s.t0 - 1e-6) & (seq[:, 0] < s.t1 - 1e-6)
        if m.any():
            y[k] = math.log(seq[m, 1].max())
    f = np.full(len(steps), np.inf)
    if log and Path(log).exists():
        for ln in Path(log).read_text(errors="replace").splitlines():
            mm = _CHOP_A.search(ln)
            if mm:
                k, L = int(mm.group(1)), float(mm.group(2))
                if 0 <= k < len(f):
                    f[k] = min(f[k], math.log(L))
                elif 1 <= k <= len(f):  # 1-based step numbering
                    f[k - 1] = min(f[k - 1], math.log(L))
    return y, f


# ---------------------------------------------------------------------- models
class QuantileGBM:
    def __init__(self, tau=0.2, **kw):
        from sklearn.ensemble import GradientBoostingRegressor
        self.tau = tau
        self.m = GradientBoostingRegressor(loss="quantile", alpha=tau, n_estimators=kw.get("n", 400),
                                           max_depth=kw.get("depth", 3), learning_rate=0.05,
                                           subsample=0.8, random_state=0)

    def fit(self, X, y, f=None):
        ok = np.isfinite(y)
        yy = y[ok].copy()
        if f is not None:  # a recorded failure caps the label just below it
            yy = np.minimum(yy, f[ok] - 0.05)
        self.m.fit(X[ok], yy)
        return self

    def predict(self, X):
        return self.m.predict(X)


def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def make_fno1d(in_ch: int, width=32, modes=16, layers=4):
    torch, nn = _torch()

    class Spectral1d(nn.Module):
        def __init__(self, c, m):
            super().__init__()
            self.m = m
            self.w = nn.Parameter(torch.randn(c, c, m, dtype=torch.cfloat) / (c * c))

        def forward(self, x):  # (B, C, N)
            X = torch.fft.rfft(x)
            m = min(self.m, X.shape[-1])
            out = torch.zeros_like(X)
            out[..., :m] = torch.einsum("bin,ion->bon", X[..., :m], self.w[..., :m])
            return torch.fft.irfft(out, n=x.shape[-1])

    class FNO1dDt(nn.Module):
        def __init__(self):
            super().__init__()
            self.lift = nn.Conv1d(in_ch, width, 1)
            self.spec = nn.ModuleList(Spectral1d(width, modes) for _ in range(layers))
            self.loc = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in range(layers))
            self.proj = nn.Sequential(nn.Conv1d(width, 64, 1), nn.GELU(), nn.Conv1d(64, 1, 1))

        def forward(self, x):  # x: (B, F, N steps) -> (B, N) log dt
            h = self.lift(x)
            for s, l in zip(self.spec, self.loc):
                h = torch.nn.functional.gelu(s(h) + l(h))
            return self.proj(h).squeeze(1)

    return FNO1dDt()


def pinball(yhat, y, tau):
    torch, _ = _torch()
    d = y - yhat
    return torch.mean(torch.maximum(tau * d, (tau - 1) * d))


class FNODt:
    """Train on one or more runs: each run is a sequence (F, N) with labels (N,)."""

    def __init__(self, tau=0.2, width=32, modes=16, layers=4, epochs=2000, lr=3e-3, device=None):
        torch, _ = _torch()
        self.tau, self.epochs, self.lr = tau, epochs, lr
        self.kw = dict(width=width, modes=modes, layers=layers)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mu = self.sd = None

    def fit(self, runs: list[tuple[np.ndarray, np.ndarray, np.ndarray]]):
        torch, _ = _torch()
        Xall = np.concatenate([r[0] for r in runs])
        self.mu, self.sd = Xall.mean(0), Xall.std(0) + 1e-6
        self.net = make_fno1d(Xall.shape[1], **self.kw).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        data = []
        for X, y, f in runs:
            xt = torch.tensor(((X - self.mu) / self.sd).T[None], dtype=torch.float32, device=self.device)
            yt = torch.tensor(y, dtype=torch.float32, device=self.device)
            ft = torch.tensor(np.where(np.isfinite(f), f, 1e9), dtype=torch.float32, device=self.device)
            data.append((xt, yt, ft))
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = 0.0
            for xt, yt, ft in data:
                yh = self.net(xt)[0]
                ok = torch.isfinite(yt)
                loss = loss + pinball(yh[ok], yt[ok], self.tau)
                loss = loss + 5.0 * torch.relu(yh - (ft - 0.05)).mean()  # stay below failures
            loss.backward()
            opt.step()
            sched.step()
        return self

    def predict(self, X):
        torch, _ = _torch()
        with torch.no_grad():
            xt = torch.tensor(((X - self.mu) / self.sd).T[None], dtype=torch.float32, device=self.device)
            return self.net(xt)[0].cpu().numpy()


# --------------------------------------------------------------------- output
def write_dtseq(steps: list[ReportStep], log_dt: np.ndarray, path: Path, dt_min=1e-3) -> dict:
    """Split each report step into equal substeps no longer than exp(log_dt[k])."""
    n_sub, lines = 0, ["# predicted substeps: t_start_days dt_days (resopt.ml.dt_predictor)"]
    for s, ld in zip(steps, log_dt):
        L = s.t1 - s.t0
        dt = float(np.clip(math.exp(ld), dt_min, L))
        n = max(1, math.ceil(L / dt - 1e-9))
        for q in range(n):
            lines.append(f"{s.t0 + q * L / n:.10g} {L / n:.10g}")
        n_sub += n
    Path(path).write_text("\n".join(lines) + "\n")
    return {"substeps": n_sub, "report_steps": len(steps)}
