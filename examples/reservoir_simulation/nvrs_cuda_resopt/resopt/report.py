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

"""Collect what the stages wrote into runs/report.html (tables as text, figures as images)."""

from __future__ import annotations

import html
import json
from pathlib import Path

from resopt import paths


def build_report() -> Path:
    R = paths.RUNS
    parts = ["<h1>NVRS_CUDA_RESOPT report</h1>"]

    def section(title, body):
        parts.append(f"<h2>{html.escape(title)}</h2>{body}")

    for f in sorted((R / "regression").glob("summary_*.txt")):
        section(f"Precision regression ({f.stem[8:]})", f"<pre>{html.escape(f.read_text())}</pre>")
    nvrs_reports = sorted((paths.NVRS_BENCH / "runs").glob("compare_*.html"))
    if nvrs_reports:
        section("Solver comparison reports", "".join(f'<p><a href="{p.as_uri()}">{p.name}</a></p>' for p in nvrs_reports))
    for name in ("dt_model.json", "prior_model.json"):
        f = R / "ml" / name
        if f.exists():
            section(f"ML: {name[:-5]}", f"<pre>{html.escape(json.dumps(json.loads(f.read_text()), indent=1)[:4000])}</pre>")
    f = R / "optimise" / "result.json"
    if f.exists():
        r = json.loads(f.read_text())
        rows = "".join(f"<tr><td>{w['name']}</td><td>{w['kind']}</td><td>{w['i']}</td><td>{w['j']}</td>"
                       f"<td>{w['k1']}-{w['k2']}</td><td>{w['rate']:.0f}</td></tr>" for w in r["wells"])
        section(f"Well optimisation ({r['optimiser']}): NPV {r['npv'] / 1e6:.1f} M$",
                f"<table><tr><th>well</th><th>type</th><th>i</th><th>j</th><th>k</th><th>rate</th></tr>{rows}</table>")
    for f in sorted((R / "hm").glob("posterior_*.npz")):
        section("History matching", f"<p>{f.name}</p>")
    css = ("body{background:#0b0b0b;color:#e6e6e6;font-family:system-ui,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px}"
           "h1,h2{color:#76b900}pre{background:#141414;padding:12px;overflow:auto}a{color:#9be22d}"
           "table{border-collapse:collapse}td,th{border:1px solid #333;padding:4px 8px}")
    out = R / "report.html"
    R.mkdir(parents=True, exist_ok=True)
    out.write_text(f"<!doctype html><meta charset=utf-8><title>RESOPT report</title><style>{css}</style>" + "".join(parts))
    return out
