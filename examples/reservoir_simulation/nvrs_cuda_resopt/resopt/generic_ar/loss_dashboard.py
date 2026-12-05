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

"""Loss curves of a surrogate training as one HTML page, from its log.

Reads the "Epoch N Metrics: key = value, ..." lines the training writes (Norne's LaunchLogger
format) and draws the training losses, the validation rollout errors, the learned loss weights
and the learning rate.  With --watch it rewrites the page every --every seconds until the log
stops growing for --idle seconds; the page reloads itself.

    python -m resopt.generic_ar.loss_dashboard --log runs/study/stage2.log \
        --out runs/study/loss_dashboard.html --watch
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

LINE = re.compile(r"Epoch (\d+) Metrics: (.*)$")
KV = re.compile(r"([A-Za-z_][A-Za-z0-9_ ]*?) = +([-+0-9.eEinfa]+)")

# each chart lists the per-component logger names (current) and the older single-logger names
GROUPS = [
    ("Training losses (fixed reference weights)", "log",
     ["training_loss",
      "pressure_training_loss", "water_training_loss", "oil_training_loss", "gas_training_loss",
      "peaceman_training_loss",
      "training_data_pressure_loss", "training_data_water_loss", "training_data_oil_loss",
      "training_data_gas_loss", "training_data_peacemann_loss"]),
    ("Rollout RMSE: training runs vs validation (test) runs", "linear",
     ["training_runs_rollout_rmse", "validation_rmse_in_horizon", "validation_rollout_rmse"]),
    ("Validation rollout RMSE per field", "log",
     ["pressure_validation_rmse", "water_validation_rmse", "oil_validation_rmse", "gas_validation_rmse"]),
    ("Physics, semigroup and initial-state losses", "log",
     ["physics_training_loss", "semigroup_training_loss", "initial_state_training_loss",
      "training_physics_loss", "training_semigroup_loss", "training_data_initial_state_loss",
      "validation_initial_state_rmse"]),
    ("Learned loss weights (uncertainty weighting)", "log",
     ["pressure_loss_weight", "water_loss_weight", "oil_loss_weight", "gas_loss_weight", "peaceman_loss_weight",
      "physics_loss_weight",
      "loss_weight_pressure", "loss_weight_water", "loss_weight_oil", "loss_weight_gas", "loss_weight_peaceman",
      "physics_weight_effective"]),
    ("Learning rate", "log", ["Learning Rate"]),
]


def parse(log: Path) -> dict:
    """{metric: [[epoch, value], ...]} from the log's metric lines (a later run in the same log
    restarts at epoch 1: only the last run is kept)."""
    series: dict = {}
    for ln in log.read_text(errors="replace").splitlines():
        m = LINE.search(ln)
        if not m:
            continue
        ep = int(m.group(1))
        if ep == 1 and "training_loss" in m.group(2):
            series = {}
        for k, v in KV.findall(m.group(2)):
            k = k.strip()
            try:
                x = float(v)
            except ValueError:
                continue
            series.setdefault(k, []).append([ep, x])
    return series


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="120">
<title>Surrogate Training Curves</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root{--bg:#ffffff;--fg:#1d1d1f;--muted:#6e6e73;--card:#f5f5f7;--grid:#d2d2d7}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#111214;--fg:#ececf1;--muted:#9a9aa3;--card:#1b1c1f;--grid:#2c2d31}}
:root[data-theme="dark"]{--bg:#111214;--fg:#ececf1;--muted:#9a9aa3;--card:#1b1c1f;--grid:#2c2d31}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1200px;margin:0 auto;padding:20px 16px}
h1{font-size:20px;margin:0 0 4px} p.sub{color:var(--muted);margin:0 0 16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:16px}
.card{background:var(--card);border-radius:10px;padding:12px 14px}
.card h2{font-size:14px;margin:0 0 8px} canvas{width:100%!important;height:300px!important}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:3px 8px;border-bottom:1px solid var(--grid);text-align:right} td:first-child,th:first-child{text-align:left}
</style></head><body><main>
<h1>Surrogate training curves</h1>
<p class="sub">__SUB__</p>
<div class="card" style="margin-bottom:16px"><h2>Latest values</h2><table id="latest"></table></div>
<div class="grid" id="charts"></div>
</main><script>
const S = __DATA__, G = __GROUPS__;
const pal = ["#2563eb","#dc2626","#16a34a","#d97706","#9333ea","#0891b2","#db2777"];
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const lat = document.getElementById("latest");
lat.innerHTML = "<tr><th>metric</th><th>epoch</th><th>value</th></tr>" + Object.keys(S).sort().map(k => {
  const v = S[k][S[k].length - 1]; return `<tr><td>${k}</td><td>${v[0]}</td><td>${v[1].toExponential(3)}</td></tr>`; }).join("");
for (const [title, scale, keys] of G) {
  const ks = keys.filter(k => S[k]); if (!ks.length) continue;
  const card = document.createElement("div"); card.className = "card";
  card.innerHTML = `<h2>${title}</h2><canvas></canvas>`; document.getElementById("charts").appendChild(card);
  new Chart(card.querySelector("canvas"), {type: "line",
    data: {datasets: ks.map((k, i) => ({label: k, data: S[k].map(([x, y]) => ({x, y: (scale === "log" && y <= 0) ? null : y})),
      borderColor: pal[i % pal.length], backgroundColor: pal[i % pal.length], pointRadius: 2, borderWidth: 1.6, tension: 0}))},
    options: {animation: false, responsive: true, maintainAspectRatio: false, parsing: false,
      scales: {x: {type: "linear", title: {display: true, text: "epoch", color: css("--muted")}, ticks: {color: css("--muted")}, grid: {color: css("--grid")}},
               y: {type: scale === "log" ? "logarithmic" : "linear", ticks: {color: css("--muted")}, grid: {color: css("--grid")}}},
      plugins: {legend: {labels: {color: css("--fg"), boxWidth: 12}}}}});
}
</script></body></html>
"""


def write(log: Path, out: Path) -> int:
    s = parse(log)
    last = max((v[-1][0] for v in s.values()), default=0)
    sub = (f"From {log.name}, logged every 10 epochs; last epoch {last}; written "
           f"{time.strftime('%Y-%m-%d %H:%M:%S')}. The page reloads every 2 minutes.")
    html = PAGE.replace("__DATA__", json.dumps(s)).replace("__GROUPS__", json.dumps(GROUPS)).replace("__SUB__", sub)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(html, encoding="utf-8")
    os.replace(tmp, out)   # atomic: a reader never sees a half-written page
    return last


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--every", type=float, default=120.0)
    ap.add_argument("--idle", type=float, default=3600.0, help="stop watching once the log is unchanged this long")
    a = ap.parse_args(argv)
    log, out = Path(a.log), Path(a.out)
    last = write(log, out)
    print(f"wrote {out} (last epoch {last})")
    if not a.watch:
        return
    seen = log.stat().st_mtime
    while time.time() - log.stat().st_mtime < a.idle or log.stat().st_mtime != seen:
        seen = log.stat().st_mtime
        time.sleep(a.every)
        write(log, out)


if __name__ == "__main__":
    main()
