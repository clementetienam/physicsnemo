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
"""The training log, printed by the same code as the log of the data and data + physics training (setup_table.py and
epoch_log_format.py).  The full numbers of every epoch also go to history.csv beside the checkpoint."""
import csv
import logging
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1])
if SRC not in sys.path:
    sys.path.insert(0, SRC)
from forward import epoch_log_format as shared  # noqa: E402
from utils.setup_table import table as setup_table  # noqa: E402

logger = logging.getLogger("label-free training")
if not logger.handlers:
    logger.propagate = False
    logger.setLevel(logging.INFO)
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter(" %(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(h)

BAR = "|" + "-" * 65 + "|"


def banner(text):
    for line in (BAR, f"|{text:^65}|", BAR):
        logger.info(line)


def setup(title, rows):
    setup_table(logger, title, rows)


def info(text):
    logger.info(text)


def duration(s):
    m = int(round(s / 60))
    return f"{int(round(s))} s" if s < 90 else f"{m} min" if m < 90 else f"{m // 60} h {m % 60:02d} min"


def under(name, value):
    """a line under the table of an epoch, in its columns"""
    return f"{shared._IN}{name:<{shared._KL}s}{value:>{shared._CW}s}"


def epoch(file, number, of, m, steps, day, seconds, left, more, before=None):
    """one epoch; `before` is the loss of the previous one"""
    shared._TOTAL[0] = of
    shown = dict(m)
    if before is not None:
        d = m["training_loss"] - before
        shown["Loss increased by" if d > 0 else "Loss decreased by"] = abs(d)
    print("\n".join((shared.format_epoch("train", number, shown), under("report steps", f"1 to {steps}") + f"   (day {day:.0f})",
                     under("time (s)", f"{seconds:.1f}"), under("time left", duration(left)))), flush=True)
    new = not file.exists()
    row = {"epoch": number, "report_steps": steps, "day": day, **m, "seconds": seconds, **more}
    with open(file, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(row)
        w.writerow(v if isinstance(v, int) else f"{v:.6g}" for v in row.values())


def history(file):
    if not file.is_file():
        return []
    with open(file, newline="") as fh:
        return list(csv.DictReader(fh))
