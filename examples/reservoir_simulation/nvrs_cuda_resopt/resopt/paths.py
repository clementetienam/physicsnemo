"""Where everything lives.  Override any of these with environment variables."""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # NVRS_CUDA_RESOPT/
SIBLINGS = ROOT.parent  # examples/reservoir_simulation/

NVRS = Path(os.environ.get("RESOPT_NVRS", SIBLINGS / "reservoir_simulator"))
NORNE = Path(os.environ.get("RESOPT_NORNE", SIBLINGS / "norne"))
NVRS_CUDA = NVRS / "full_reservoir_simulator" / "GPU_reservoir_simulator" / "cuda"
NVRS_DECKS = NVRS_CUDA / "decks"
NVRS_BENCH = NVRS_CUDA / "benchmark"
NORNE_CONFIG = NORNE / "src" / "conf" / "DECK_CONFIG.yaml"
RESOPT_CONFIG = ROOT / "config" / "resopt.yaml"
USER_DECKS = ROOT / "decks"
RUNS = Path(os.environ.get("RESOPT_RUNS", ROOT / "runs"))
REPOS = {"nvrs": NVRS, "norne": NORNE, "resopt": ROOT}
WSL_DISTRO = os.environ.get("RESOPT_WSL_DISTRO", "Ubuntu-24.04")
# The simulator is BUILT and RUN from a patched Linux-side copy (startup.sh step 3), so the
# repository on G: stays exactly as cloned.  These are Linux paths inside WSL.
NVRS_BUILD = os.environ.get("RESOPT_NVRS_BUILD", "/root/nvrs_build")
NVRS_BUILD_CUDA = f"{NVRS_BUILD}/full_reservoir_simulator/GPU_reservoir_simulator/cuda"
NVRS_BUILD_BENCH = f"{NVRS_BUILD_CUDA}/benchmark"
ON_WINDOWS = os.name == "nt"


def RESULT_DIRS():
    return [RUNS, NVRS_BENCH / "runs", NVRS / "results", NORNE / "RESULTS", ROOT / "docs"]


def to_wsl(p: Path | str) -> str:
    p = Path(p).resolve()
    if not ON_WINDOWS:
        return str(p)
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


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


def _first_existing(cands):
    for c in cands:
        if Path(c).exists():
            return str(c)
    return None


def build_exists(rel: str) -> bool:
    """Does a file exist in the Linux build copy?"""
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
