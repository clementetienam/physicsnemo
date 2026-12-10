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

"""Learned loss weights for train.py (uncertainty weighting, as resopt generic_ar).

Each term k enters the loss as trust_k * lambda_k * L_k with lambda_k = exp(-s_k), and s_k
minimises trust_k * (lambda_k L_k + s_k) (Kendall, Gal & Cipolla 2018).  Its gradient is
d/ds_k = trust_k * (1 - exp(-s_k) L_k), so s_k is stepped here by Adam on that exact
gradient after each term is evaluated; no optimiser wiring in train.py.  At balance
lambda_k = 1 / L_k: a term that stays hard to fit is weighted down, and the units of a
term (Norne's PINO residual is a pore-volume fraction per step) need no hand-set weight.

  data fields (pressure, water_sat, oil_sat, gas_sat): start at Norne's [2, 2, 1, 2];
      any listed in loss.fixed_weights keep that weight and are not learned
  physics residuals (pressured, saturationd, gasd): start at their balance 1 / L_R on the
      first batch, times loss.phys_trust (0.1: the NVRS data are trusted more than the
      residual, Stone II on one implicit step)

loss.learned_weights: false keeps Norne's fixed weights (cfg.loss.weights).
"""

from __future__ import annotations

import logging
import math
import os

import torch

logger = logging.getLogger("learned_weights")
logger.propagate = False
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)

# the data term each physics residual is capped against (loss.phys_max_frac)
PHYS_DATA = {"pressured": "pressure", "saturationd": "water_sat", "gasd": "gas_sat",
             "oild": "oil_sat", "waterd": "water_sat", "saturationdg": "gas_sat"}

PHYSICS = ("pressured", "saturationd", "gasd", "pressuredd", "saturationdd",
           "oild", "waterd", "saturationdg", "saturationdgd", "peacemanned")


class BlockLosses:
    """Epoch-mean unweighted loss of each well-model output block, per phase (train /
    validation), for the epoch table; train.py adds, training_function.py pops once per epoch."""

    def __init__(self):
        self.sum, self.n, self.order = {}, {}, []

    def add(self, phase, name, value):
        if name not in self.order:
            self.order.append(name)
        k = (phase, name)
        self.sum[k] = self.sum.get(k, 0.0) + float(value)
        self.n[k] = self.n.get(k, 0) + 1

    def pop(self, phase):
        out = {n: self.sum[(phase, n)] / self.n[(phase, n)] for n in self.order if self.n.get((phase, n))}
        for n in self.order:
            self.sum.pop((phase, n), None); self.n.pop((phase, n), None)
        return out


WELL_BLOCKS = BlockLosses()


class LearnedWeights:
    """Per-term learned weights with an Adam step on log-variance s_k."""

    def __init__(self):
        self.cfg = None
        self.on = True
        self.trust = 0.1
        self.lr = 1e-2
        self.lam_max = 2.0
        self.phys_frac = 0.0  # 0 = no cap on the physics terms
        self.last_data = {}   # weighted data loss of each field on the current batch
        self.s, self.m, self.v, self.t = {}, {}, {}, {}
        self.last_w = {}
        self.ep_sum, self.ep_n = {}, {}  # unweighted loss of each term summed over the epoch
        self.n_obs = 0
        self.path = None

    # ------------------------------------------------------------------ setup
    def configure(self, cfg, state_path=None):
        self.cfg = cfg
        lcfg = cfg.loss
        self.on = bool(lcfg.get("learned_weights", True))
        self.trust = float(lcfg.get("phys_trust", 0.1))
        self.lr = float(lcfg.get("lr_weights", 1e-2))
        self.lam_max = float(lcfg.get("lambda_max", 2.0))
        # per-term caps (loss.lambda_max_terms, e.g. {pressure: 4.0}); others use lambda_max
        self.lam_max_terms = {str(k): float(v) for k, v in (lcfg.get("lambda_max_terms", {}) or {}).items()}
        # data terms held at a set weight and never learned (loss.fixed_weights, e.g. {pressure: 10})
        self.fixed = {str(k): float(v) for k, v in (lcfg.get("fixed_weights", {}) or {}).items()}
        # each physics term is held at or below this fraction of its field's data term
        self.phys_frac = float(lcfg.get("phys_max_frac", 0.0) or 0.0)
        for k in self.fixed:
            self.s.pop(k, None)
        self.path = state_path
        if state_path and os.path.exists(state_path):
            st = torch.load(state_path, map_location="cpu")
            self.s = dict(st.get("s", {}))
            logger.info(f"learned loss weights resumed from {state_path}")
        logger.info(
            f"loss weights {'learned (uncertainty weighting, Adam lr %g)' % self.lr if self.on else 'fixed (Norne)'}: "
            f"fields from cfg.loss.weights, physics from 1 / L_R on the first batch x trust {self.trust:g}"
        )

    def _base(self, key):
        return float(self.cfg.loss.weights.get(key, 1.0)) if self.cfg is not None else 1.0

    def _step(self, key, L, trust):
        """One Adam step on s_k with the exact gradient trust (1 - exp(-s) L)."""
        s = self.s[key]
        g = trust * (1.0 - math.exp(-s) * L)
        b1, b2 = 0.9, 0.999
        self.t[key] = self.t.get(key, 0) + 1
        self.m[key] = b1 * self.m.get(key, 0.0) + (1 - b1) * g
        self.v[key] = b2 * self.v.get(key, 0.0) + (1 - b2) * g * g
        mh = self.m[key] / (1 - b1 ** self.t[key])
        vh = self.v[key] / (1 - b2 ** self.t[key])
        self.s[key] = s - self.lr * mh / (math.sqrt(vh) + 1e-8)
        # Cap the data weights: lambda = exp(-s) <= lambda_max.  At balance lambda = 1 / L, so as
        # a data loss shrinks its weight grows without bound; on 7 Dec water and oil reached 7.7 and
        # multiplied their gradients ~8x just before the epoch-110 blow-up.
        if key not in PHYSICS:
            self.s[key] = max(self.s[key], -math.log(self.cap(key)))

    # ------------------------------------------------------------ data terms
    def cap(self, key):
        """Largest weight a learned data term may reach."""
        return getattr(self, "lam_max_terms", {}).get(key, self.lam_max)

    def seed(self, key, w0):
        """Starting weight of a data term not in cfg.loss.weights (kept if already learned or
        resumed), capped at lambda_max like every learned data weight."""
        if key not in self.s and key not in getattr(self, "fixed", {}):
            self.s[key] = -math.log(min(max(float(w0), 1e-12), self.cap(key)))

    def w(self, key):
        """Current weight of data term `key` (pass as combined_loss(weight=...))."""
        if not self.on:
            w = self._base(key)
        elif key in getattr(self, "fixed", {}):
            w = self.fixed[key]
        else:
            if key not in self.s:
                self.s[key] = -math.log(max(self._base(key), 1e-12))
            w = math.exp(-self.s[key])
        self.last_w[key] = w
        return w

    def observe(self, key, weighted_value):
        """Update s_k from the weighted loss value combined_loss returned with weight w(key)."""
        # the weighted data term of this batch, for the physics cap (also with fixed weights)
        if math.isfinite(float(weighted_value)):
            self.last_data[key] = float(weighted_value)
        if not self.on or key not in self.last_w:
            return
        L = float(weighted_value) / max(self.last_w[key], 1e-30)
        if math.isfinite(L):
            self._seen(key, L)
            if key in getattr(self, "fixed", {}):
                return
            self._step(key, L, 1.0)
            self._tick()

    # --------------------------------------------------------- physics terms
    def phys(self, key, residual):
        """trust * lambda_R * sum |R| (lambda_R learned), or Norne's fixed weight x sum |R|."""
        L = torch.abs(torch.nan_to_num(residual, nan=0.0)).sum()
        if not self.on:
            return self._capped(key, self._base(key), L)
        Lv = float(L.detach())
        if not math.isfinite(Lv) or Lv <= 0.0:
            return L * 0.0
        if key not in self.s:
            self.s[key] = math.log(Lv)  # balance point lambda_R = 1 / L_R
        w = self.trust * math.exp(-self.s[key])
        self._seen(key, Lv)
        self._step(key, Lv, self.trust)
        self._tick()
        return self._capped(key, w, L)

    def _capped(self, key, w, L):
        """w * L, scaled down if needed so it never exceeds phys_frac x the SMALLEST data term
        (pressure, water, oil, gas) on this batch: every physics term, and their sum, stays below
        every data term at every step.  Physics stays on (its gradient keeps its direction); only
        its pull is limited, so a residual that a flat field also satisfies cannot outweigh the data."""
        frac = getattr(self, "phys_frac", 0.0)
        ld = getattr(self, "last_data", {})
        fields = [ld[k] for k in ("pressure", "water_sat", "oil_sat", "gas_sat") if k in ld and ld[k] > 0.0]
        d = min(fields) if fields else None
        if frac > 0.0 and d is not None and d > 0.0:
            v = float(w) * float(L.detach())
            if math.isfinite(v) and v > frac * d:
                w = w * (frac * d / v)
        return w * L

    # ---------------------------------------------------------------- report
    def summary(self):
        out = {}
        for k, s in self.s.items():
            out[k] = (self.trust if k in PHYSICS else 1.0) * math.exp(-s)
        for k, w in getattr(self, "fixed", {}).items():
            out[k] = w
        return out

    def _seen(self, key, L):
        self.ep_sum[key] = self.ep_sum.get(key, 0.0) + L
        self.ep_n[key] = self.ep_n.get(key, 0) + 1

    def epoch_losses(self):
        """Mean unweighted loss of each term since the last call (once per epoch), then reset."""
        out = {k: self.ep_sum[k] / self.ep_n[k] for k in self.ep_sum if self.ep_n.get(k)}
        self.ep_sum, self.ep_n = {}, {}
        return out

    def sync(self):
        """Average s_k (and the Adam moments) over the DDP ranks so every GPU uses one set of
        weights.  Each rank steps s_k on its own share of the batch, so without this the GPUs
        drift apart.  Collective: every rank must call it at the same point (once per epoch)."""
        if not self.on:
            return
        try:
            import torch.distributed as tdist
            if not (tdist.is_available() and tdist.is_initialized()) or tdist.get_world_size() < 2:
                return
            ws = tdist.get_world_size()
            gathered = [None] * ws
            tdist.all_gather_object(gathered, {"s": self.s, "m": self.m, "v": self.v})
            for name in ("s", "m", "v"):
                dst = getattr(self, name)
                keys = set().union(*(g[name].keys() for g in gathered))
                for k in keys:
                    vals = [g[name][k] for g in gathered if k in g[name]]
                    dst[k] = sum(vals) / len(vals)
        except Exception as exc:  # never stop training over the weights
            logger.warning(f"learned loss weights not synced across GPUs ({exc})")

    def _tick(self):
        self.n_obs += 1
        # No log line here: lambda and the epoch-mean loss of each term are printed once per epoch
        # in the epoch table (epoch_log_format.py, "lambda x loss" rows).
        if self.n_obs % 500 == 0:
            # Only rank 0 writes (DDP ranks share the file; two ranks renaming one .tmp on /mnt/g
            # made torch.save fail with "open file failed"), and a failed save never stops training.
            if self.path and int(os.environ.get("RANK", "0")) == 0:
                tmp = f"{self.path}.{os.getpid()}.tmp"
                try:
                    torch.save({"s": self.s}, tmp)
                    os.replace(tmp, self.path)
                except (OSError, RuntimeError) as exc:
                    logger.warning(f"learned loss weights not saved ({exc}); training continues")


LW = LearnedWeights()


# ------------------------------------------------------------- step profiling
# NORNE_PROFILE=1: train.py brackets the parts of one rollout step (model forward, data loss,
# physics, backward) with prof(name); each is synchronised and its wall time summed, and
# training_function logs the sums once per epoch.
import time as _time

PROFILE = os.environ.get("NORNE_PROFILE", "0") == "1"
_PROF: dict = {}
_LAST = [None, 0.0]


def prof(name=None):
    """End the running section and start `name` (None: just end)."""
    if not PROFILE:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    now = _time.perf_counter()
    if _LAST[0] is not None:
        _PROF[_LAST[0]] = _PROF.get(_LAST[0], 0.0) + now - _LAST[1]
    _LAST[0], _LAST[1] = name, now


def prof_report():
    if not PROFILE or not _PROF:
        return ""
    tot = sum(_PROF.values())
    out = "step time: " + ", ".join(f"{k} {v:.1f} s ({100 * v / tot:.0f}%)" for k, v in
                                     sorted(_PROF.items(), key=lambda kv: -kv[1]))
    _PROF.clear()
    return out
