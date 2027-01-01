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

"""Where everything lives.  Override any of these with environment variables.

resopt is self-contained: it needs nothing beside this folder.

    simulator/   NVRS-CUDA source (mixed-precision CPR, AmgX/HYPRE/Ginkgo, Tensor Core path)
    surrogate/   the Norne PINO/FNO surrogate: data, training, inference, history matching
    decks/       NVRS run decks (NORNE.DATA)

``./install.sh`` puts everything it builds or downloads under one directory, ``RESOPT_HOME``
(default ``nvrs_cuda_resopt/.resopt``):

    $RESOPT_HOME/nvrs/          ext4 build copy of simulator/ (scripts/install_nvrs.sh)
    $RESOPT_HOME/data/NORNE/    Equinor's open Norne dataset (scripts/get_norne.sh)
    $RESOPT_HOME/decks/         ready-to-run copies of decks/ with FIELDDECK made absolute

These are Linux paths.  On Windows they are inside the WSL distro, and Python reads them
through ``\\\\wsl.localhost\\<distro>`` (see ``local``).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # nvrs_cuda_resopt/
ON_WINDOWS = os.name == "nt"
WSL_DISTRO = os.environ.get("RESOPT_WSL_DISTRO", "Ubuntu-24.04")

RESOPT_CONFIG = ROOT / "config" / "resopt.yaml"
SIMULATOR = ROOT / "simulator"         # NVRS-CUDA source
NORNE = ROOT / "surrogate"             # Norne surrogate (src/, data/, simulator_data/)
NORNE_CONFIG = NORNE / "src" / "conf" / "DECK_CONFIG.yaml"
DECKS = ROOT / "decks"                 # decks shipped with resopt (NORNE.DATA, ...)
USER_DECKS = DECKS / "user"            # decks saved from the app


def case_deck(name: str) -> Path:
    """The deck of workflow.case: decks/<name>.DATA, else one saved from the app (decks/user)."""
    for d in (DECKS, USER_DECKS):
        if (d / f"{name}.DATA").exists():
            return d / f"{name}.DATA"
    return DECKS / f"{name}.DATA"
RUNS = Path(os.environ.get("RESOPT_RUNS", ROOT / "runs"))

# ---- install locations (Linux paths) --------------------------------------
# Inside this folder (gitignored), except for a checkout on a Windows drive, which is built in
# the WSL home for ext4 speed.  Must agree with the shell scripts' default.
if os.environ.get("RESOPT_HOME"):
    RESOPT_HOME = os.environ["RESOPT_HOME"]
elif ON_WINDOWS:
    RESOPT_HOME = "/root/.resopt"
elif str(ROOT).startswith("/mnt/"):
    RESOPT_HOME = str(Path.home() / ".resopt")
else:
    RESOPT_HOME = str(ROOT / ".resopt")
# NVRS_HOME: the reservoir_simulator tree that holds the build.  RESOPT_NVRS_BUILD is the
# older name for the same thing and is still honoured.
# Without either: the installed tree, or this repository's simulator/ when only that one is built (as scripts/nvrs_env.sh)
NVRS_HOME = os.environ.get("RESOPT_NVRS_HOME") or os.environ.get("RESOPT_NVRS_BUILD") or f"{RESOPT_HOME}/nvrs"
if not ON_WINDOWS and NVRS_HOME == f"{RESOPT_HOME}/nvrs":
    _exe = "full_reservoir_simulator/GPU_reservoir_simulator/cuda/nvrs_cuda"
    if not Path(NVRS_HOME, _exe).exists() and (SIMULATOR / _exe).exists():
        NVRS_HOME = str(SIMULATOR)
NVRS_BUILD = NVRS_HOME
NVRS_BUILD_CUDA = f"{NVRS_HOME}/full_reservoir_simulator/GPU_reservoir_simulator/cuda"
NVRS_BUILD_BENCH = f"{NVRS_BUILD_CUDA}/benchmark"
DATA_HOME = f"{RESOPT_HOME}/data"
NORNE_DATA = f"{DATA_HOME}/NORNE"
RUN_DECKS = f"{RESOPT_HOME}/decks"

REPOS = {"resopt": ROOT, "simulator": SIMULATOR, "surrogate": NORNE, "nvrs_build": NVRS_HOME, "data": DATA_HOME}


def local(p: str | Path) -> Path:
    """A Linux path from the install locations, as a path this Python process can open."""
    p = str(p)
    if ON_WINDOWS and p.startswith("/"):
        if p.startswith("/mnt/") and len(p) > 6:
            return Path(f"{p[5].upper()}:/{p[7:]}")
        return Path(rf"\\wsl.localhost\{WSL_DISTRO}" + p.replace("/", "\\"))
    return Path(p)


NVRS_BENCH = local(NVRS_BUILD_BENCH)


def RESULT_DIRS():
    return [RUNS, NVRS_BENCH / "runs", NORNE / "RESULTS", ROOT / "docs"]


def to_wsl(p: Path | str) -> str:
    p = Path(p).resolve()
    if not ON_WINDOWS:
        return str(p)
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


_FIELDDECK = re.compile(r"^(FIELDDECK\s+)(\S+)", re.M)


def deck_text(deck: Path | str) -> str:
    """Text of a resopt deck, ready to run from any directory.

    Decks under ``decks/`` name their corner-point data relative to ``RESOPT_HOME/data``
    (``FIELDDECK NORNE/NORNE_ATW2013.DATA``); this makes that path absolute.  A deck whose
    FIELDDECK is already absolute, or resolves next to the deck, is returned unchanged.
    """
    deck = Path(deck)
    txt = deck.read_text(errors="replace")

    def fix(m):
        v = m.group(2).strip("'\"")
        if v.startswith("/") or (deck.parent / v).exists():
            return m.group(0)
        return m.group(1) + f"{DATA_HOME}/{v}"

    return _FIELDDECK.sub(fix, txt)


def field_deck(deck: Path | str) -> Path | None:
    """The corner-point deck a resopt deck names, as a path this process can read."""
    m = _FIELDDECK.search(deck_text(deck))
    if not m:
        return None
    v = m.group(2).strip("'\"")
    return local(v) if v.startswith("/") else Path(deck).parent / v


def shell(cmd: str) -> list[str]:
    """A bash command, through WSL on Windows."""
    if ON_WINDOWS:
        # Drop the Windows PATH WSL appends (spaces, parentheses, a Windows nvcc.exe).
        clean = "PATH=$(printf '%s' \"$PATH\" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd: -); export PATH; "
        return ["wsl", "-d", WSL_DISTRO, "--", "bash", "-lc", clean + cmd]
    return ["bash", "-lc", cmd]


@lru_cache(maxsize=1)
def wsl_status() -> dict:
    if not ON_WINDOWS:
        return {"needed": False}
    try:
        out = subprocess.run(["wsl", "-l", "-q"], capture_output=True, timeout=15).stdout
        names = out.decode("utf-16-le", errors="ignore").replace("\x00", "").split()
        ok = WSL_DISTRO in names
        gpu = False
        if ok:
            r = subprocess.run(shell("nvidia-smi -L"), capture_output=True, text=True, timeout=30)
            gpu = r.returncode == 0 and "GPU" in r.stdout
        return {"needed": True, "distro": WSL_DISTRO, "installed": ok, "gpu": gpu}
    except Exception as e:  # WSL absent or not started
        return {"needed": True, "distro": WSL_DISTRO, "installed": False, "error": str(e)}


def build_exists(rel: str) -> bool:
    """Does an executable exist in the NVRS build?"""
    try:
        return subprocess.run(shell(f"test -x {NVRS_BUILD_CUDA}/{rel}"), timeout=20).returncode == 0
    except Exception:
        return False


@lru_cache(maxsize=1)
def nvrs_binary() -> str | None:
    return f"{NVRS_BUILD_CUDA}/nvrs_cuda" if build_exists("nvrs_cuda") else None


@lru_cache(maxsize=1)
def opm_binary() -> str | None:
    for rel in ("benchmark/opm-install/bin/flow", "../opm-install/bin/flow"):
        if build_exists(rel):
            return f"{NVRS_BUILD_CUDA}/{rel}"
    return shutil.which("flow")
