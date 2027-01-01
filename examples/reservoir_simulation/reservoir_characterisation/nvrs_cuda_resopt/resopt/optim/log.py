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
"""Log layout of the placement stage: section headings, boxed tables, and tables that grow a row at a time."""
import time

WIDTH = 78


def say(text=""):
    print(text, flush=True)


def section(title):
    say(f"\n{'-' * WIDTH}\n  {title}\n{'-' * WIDTH}")


class Table:
    """A boxed table printed a row at a time: columns is a list of (heading, width); text goes left, numbers and a
    heading given as a (str,) tuple right."""

    def __init__(self, columns, title=""):
        self.w = [max(len(h if isinstance(h, str) else h[0]), w) for h, w in columns]
        self.rule = "  " + "-" * (sum(self.w) + 3 * len(self.w) + 1)
        if title:
            say(f"\n  {title}")
        say(self.rule)
        say(self._line([h for h, _ in columns]))
        say(self.rule)

    def _line(self, cells):
        return "  | " + " | ".join(f"{c:<{w}}" if isinstance(c, str) else f"{c[0]:>{w}}"
                                   for c, w in zip(cells, self.w)) + " |"

    def row(self, *cells):
        """a str is set left; a (str,) tuple is set right, for numbers"""
        say(self._line(cells))

    def end(self):
        say(self.rule)


def table(columns, rows, title=""):
    """A whole table; each column is as wide as its widest cell."""
    size = [max([len(h)] + [len(r[k] if isinstance(r[k], str) else r[k][0]) for r in rows]) for k, h in enumerate(columns)]
    heads = [h if not rows or isinstance(rows[0][k], str) or len(columns) == 2 else (h,) for k, h in enumerate(columns)]
    t = Table(list(zip(heads, size)), title)
    for r in rows:
        t.row(*r)
    t.end()


def musd(v):
    return (f"{v / 1e6:,.1f}",)


def short(path):
    """a path from nvrs_cuda_resopt down"""
    p = str(path).replace("\\", "/")
    return p.split("nvrs_cuda_resopt/")[-1]


def wells(plan_wells, title="Wells of the best plan"):
    table(["Well", "Type", "I", "J", "Layers", "Water rate, sm3/day"],
          [(w.name, "producer" if w.kind == "PROD" else "injector", (str(w.i),), (str(w.j),), (f"{w.k1} to {w.k2}",),
            (f"{w.rate:,.0f}" if w.kind == "INJ" else "-",)) for w in plan_wells], title)


def clock(seconds):
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class Progress:
    """One row per step of a search: the best NPV, its gain on the step before, a fourth column, the time of the step,
    the time so far and the time left if every remaining step runs."""

    def __init__(self, title, step, value, fourth, steps):
        self.times, self.steps, self.before = [time.time()], steps, None
        self.table = Table([((h,), w) for h, w in ((step, 10), (value, 12), ("Gain, M$", 9), (fourth, 12), ("Time, s", 7),
                                                      ("Total", 7), ("Time left", 9))], title)

    def add(self, step, value, fourth):
        self.times.append(time.time())
        t, n = self.times, len(self.times) - 1
        each = (t[-1] - t[1]) / (n - 1) if n > 1 else t[1] - t[0]      # the first step also holds the warm-up
        gain = "-" if self.before is None else f"{(value - self.before) / 1e6:+,.1f}".replace("+0.0", "0.0")
        self.before = value
        self.table.row((str(step),), musd(value), (gain,), (fourth,), (f"{t[-1] - t[-2]:.1f}",), (clock(t[-1] - t[0]),),
                       (clock(each * max(self.steps - n, 0)),))

    def end(self):
        self.table.end()
        n = len(self.times) - 1
        say(f"  {n} steps in {clock(self.times[-1] - self.times[0])}, {(self.times[-1] - self.times[0]) / max(n, 1):.1f} s a step")
