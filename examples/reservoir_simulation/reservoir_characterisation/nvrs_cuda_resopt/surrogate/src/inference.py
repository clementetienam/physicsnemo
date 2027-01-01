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

"""
=====================================================================
                    FVM SURROGATE COMPARISON - SEQUENTIAL PROCESSING
=====================================================================

This module provides sequential processing capabilities for comparing FVM (Finite Volume Method)
surrogate models with actual simulation results. It includes functions for ensemble
processing, result comparison, and performance analysis.

Key Features:
- Sequential processing of ensemble simulations
- FVM surrogate model comparison
- Performance metrics calculation
- Result visualization and analysis
- Memory optimization for large datasets

Usage:
    from Compare_fvm_surrogate_seq import (
        run_sequential_comparison,
        process_ensemble_results,
        analyze_performance_metrics
    )

Inputs:
    - Configuration parameters
    - Ensemble data arrays
    - Surrogate model specifications
    - Comparison settings

Outputs:
    - Comparison results
    - Performance metrics
    - Visualization outputs
    - Logged analysis results

@Author : Clement Etienam
"""

# Standard Library
from compare.sequential import report as _rep
_rep.quiet()
import json
import os
import sys
import time
import gzip
import random
import shutil
import logging
import pickle
import warnings
import multiprocessing
import subprocess
from datetime import timedelta

# Third-party Libraries
import numpy as np
import scipy.io as sio
import torch
import hydra
from omegaconf import DictConfig

# Local Modules
from hydra.utils import to_absolute_path
from physics_only.client import enabled as label_free
from physics_only.run import run_physics_only, training_mode
from physicsnemo.distributed import DistributedManager

from utils.opm_utils import simulation_data_types
from compare.sequential.misc_plotting_utils import read_compdats2
from utils.model_utils import load_modell, create_fno_model, create_pressure_model, create_state_model, create_transolver_model
from compare.sequential.misc_gather import read_compdats, extract_qs, get_dyna2
from compare.sequential.misc_forward_utils import Get_data_FFNN1
from compare.sequential.misc_gather_utils import (
    get_all_properties,
    ensemble_pytorch,
    copy_files,
    save_files,
    Run_simulator,
)
from compare.sequential.utils.misc_utils import compare_and_analyze_results
from compare.sequential.utils.compare_config import (
    CompareFields,
    CompareFlow,
    CompareGrid,
    CompareNorms,
    CompareRuntime,
    CompareSurrogate,
    CompareTiming,
    CompareWellResults,
    CompareWells,
)
from utils.ccr_utils import Forward_model_ensemble

warnings.filterwarnings("ignore")


def setup_logging() -> logging.Logger:
    """Configure and return the main logger with green INFO console output."""
    logger = logging.getLogger("inference")
    logger.propagate = False  # own handlers: no second copy via hydra's root logger
    logger.setLevel(logging.INFO)
    logger.handlers.clear()  # avoid duplicate handlers on re-entry

    formatter = logging.Formatter(" %(asctime)s - %(levelname)s - %(message)s")

    # File handler — plain, no colors (keeps log file clean)
    f_handler = logging.FileHandler(filename="read_vectors.log", mode="w")
    f_handler.setFormatter(formatter)
    logger.addHandler(f_handler)

    # Console handler — colored
    class _ColorFormatter(logging.Formatter):
        COLORS = {
            logging.DEBUG:    "\033[0;36m",  # cyan
            logging.INFO:     "\033[0;32m",  # green
            logging.WARNING:  "\033[1;33m",  # yellow
            logging.ERROR:    "\033[0;31m",  # red
            logging.CRITICAL: "\033[1;31m",  # bold red
        }
        RESET = "\033[0m"
        def format(self, record):
            msg = super().format(record)
            if sys.stdout.isatty():
                color = self.COLORS.get(record.levelno, "")
                return f"{color}{msg}{self.RESET}"
            return msg

    c_handler = logging.StreamHandler(sys.stdout)
    c_handler.setFormatter(_ColorFormatter(" %(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(c_handler)

    return logger

def is_gpu_available() -> bool:
    """Check if NVIDIA GPU is available using `nvidia-smi`."""
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=10
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False



def _deck_report_steps(cfg, logger=None):
    """Number of report steps in the deck's SCHEDULE (TSTEP/DATES), read from the deck itself.
    NORNE_ALL_STEPS_N, when set, overrides it."""
    _env = os.environ.get("NORNE_ALL_STEPS_N", "").strip()
    if _env:
        return int(_env)
    try:
        import sys as _sys
        from pathlib import Path as _P
        _root = _P(to_absolute_path("../..")).resolve()
        if str(_root.parent) not in _sys.path:
            _sys.path.insert(0, str(_root.parent))
        if str(_root) not in _sys.path:
            _sys.path.insert(0, str(_root))
        from resopt.ml.dt_predictor import schedule_steps
        _deck = _P(to_absolute_path(os.path.join(cfg.custom.file_location, os.path.basename(cfg.custom.DECK))))
        n = len(schedule_steps(_deck))
        if n > 0:
            return n
    except Exception as _ex:
        if logger is not None:
            logger.info(f"report steps not read from the deck ({_ex}); using 247")
    return 247  # Norne, if the deck cannot be read


def _deck_report_days(cfg):
    """The deck's report days (end of each report step), or None if the deck cannot be read."""
    try:
        import sys as _sys
        from pathlib import Path as _P
        _root = _P(to_absolute_path("../..")).resolve()
        for _p in (str(_root.parent), str(_root)):
            if _p not in _sys.path:
                _sys.path.insert(0, _p)
        from resopt.ml.dt_predictor import schedule_steps
        _deck = _P(to_absolute_path(os.path.join(cfg.custom.file_location, os.path.basename(cfg.custom.DECK))))
        return [float(s.t1) for s in schedule_steps(_deck)] or None
    except Exception:
        return None


# ── All-steps stress test (NORNE_ALL_STEPS=1) ────────────────────────────────
# The surrogate is trained on 10 report steps.  With NORNE_ALL_STEPS=1 this script runs the
# same comparison over every report step of the deck (NORNE_ALL_STEPS_N, 247 for Norne):
# NVRS-CUDA on one training member, the surrogate rolled out autoregressively over all
# steps, the well models on its states.  237 of the 247 steps were never seen in training.
# The normal 10-step results in RESULTS/FORWARD_RESULTS are kept: they are moved aside for
# the run and put back afterwards, with this run filed under
# COMPARE_RESULTS/<model>/ALL_STEPS_<n> and summarised in index.html there.
def _rename_dir(src, dst, tries=30, wait=2.0):
    """Rename a results folder, never copy it.  shutil.move copies file by file when the rename fails
    (a Windows lock on the G: drive under WSL): 23 GB of old all-steps runs took hours that way.
    Retry the rename for a minute, then stop with a clear error; the data stays where it was."""
    for _ in range(tries):
        try:
            os.rename(src, dst)
            return
        except OSError as e:
            err = e
            time.sleep(wait)
    raise RuntimeError(f"could not rename {src} -> {dst} ({err}); close whatever holds a file in it "
                       "(Explorer, an open image) and rerun.  Nothing was copied or lost.")


def _all_steps_file_away(fr, hold, sub, n, logger):
    """Put the all-steps results under hold/RESULTS/COMPARE_RESULTS/<sub>/ALL_STEPS_<n>
    and move the held 10-step results back to fr.  Runs at exit, also after a failure."""
    if not os.path.isdir(hold):
        return
    parent = os.path.join(hold, "RESULTS", "COMPARE_RESULTS", sub)
    os.makedirs(parent, exist_ok=True)
    dest = os.path.join(parent, f"ALL_STEPS_{n}")
    if os.path.exists(dest):
        dest = dest + "_" + time.strftime("%Y%m%d_%H%M%S")
    if os.path.isdir(fr):
        # shutil.move(fr, dest)
        _rename_dir(fr, dest)
    # shutil.move(hold, fr)
    _rename_dir(hold, fr)
    logger.info(f"All-steps results filed under {os.path.join(fr, 'RESULTS', 'COMPARE_RESULTS', sub, os.path.basename(dest))}")


def _all_steps_html(root, perm, poro, nx, ny, nz, N_injw, N_pr, N_injg,
                    injectors, producers, gas_injectors, steppi, train_indices, days, logger, actnum=None):
    """index.html in root: the member's permeability and porosity (3-D, jet), the field
    GIFs over all steps, accuracy per step and the well-model plots."""
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from compare.sequential.misc_model import Plot_PhysicsNeMo

    os.makedirs(root, exist_ok=True)
    from compare.sequential.misc_model import _norne3d
    n3 = _norne3d(nx, ny, nz)
    if n3 is not None:
        # the norne_compare.html view (3-D corner point, jet); inactive cells blank
        act = (np.asarray(actnum).reshape(nx, ny, nz) > 0 if actnum is not None
               else np.reshape(np.asarray(poro, float), (nx, ny, nz), "F") > 0)
        for arr, lab, fname in ((perm, "permeability", "permeability.png"), (poro, "porosity (-)", "porosity.png")):
            f = np.where(act, np.reshape(np.asarray(arr, float), (nx, ny, nz), "F"), np.nan)
            n3.rock_panel(os.path.join(root, fname), lab, [(lab, "jet", f)])
    for arr, varii, fname in (() if n3 is not None else
                              ((perm, "perm", "permeability.png"), (poro, "porosity", "porosity.png"))):
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        Plot_PhysicsNeMo(ax, nx, ny, nz, np.asarray(arr).ravel(), N_injw, N_pr, N_injg,
                         varii, injectors, producers, gas_injectors)
        fig.savefig(os.path.join(root, fname), dpi=110, bbox_inches="tight")
        plt.close(fig)

    def rel(f):
        return os.path.relpath(f, root).replace(os.sep, "/")

    def imgs(pattern, skip=("Dynamic",)):
        out = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
        return [f for f in out if not any(k in os.path.basename(f) for k in skip)]

    gifs = imgs("*.gif")
    acc = imgs("R2L2.png")
    wells = [f for f in imgs("*.png") if os.path.basename(f) not in ("R2L2.png", "permeability.png", "porosity.png")]
    seen = ", ".join(str(int(i)) for i in train_indices)
    last_train_day = float(days[int(max(train_indices)) - 1]) if len(days) >= int(max(train_indices)) else float("nan")
    fig_html = lambda f, w=900: f'<figure><img src="{rel(f)}" style="max-width:{w}px;width:100%"><figcaption>{rel(f)}</figcaption></figure>'
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Norne surrogate over all {steppi} report steps</title>
<style>body{{font-family:Arial,Helvetica,sans-serif;margin:24px;max-width:1300px}}
h1{{font-size:22px}} h2{{font-size:18px;margin-top:32px;border-bottom:1px solid #ccc}}
figure{{margin:12px 0}} figcaption{{font-size:12px;color:#555}} .grid{{display:flex;flex-wrap:wrap;gap:16px}}
.note{{background:#f4f6f8;padding:10px 14px;border-radius:6px}}</style></head><body>
<h1>Norne surrogate rolled out over all {steppi} report steps</h1>
<p class="note">One training member, NVRS-CUDA against the surrogate rolled out autoregressively from the
initial state over every report step (days {float(days[0]):.0f} to {float(days[-1]):.0f}). Training used only
steps {seen}, so {steppi - len(train_indices)} of the {steppi} steps were never seen, and every step after
day {last_train_day:.0f} is past the end of the training period. The well models are run on the surrogate's states.</p>
<h2>Rock: permeability and porosity</h2>
<div class="grid">{fig_html(os.path.join(root, "permeability.png"), 600)}{fig_html(os.path.join(root, "porosity.png"), 600)}</div>
<h2>Pressure and saturations over all steps (NVRS, surrogate, difference)</h2>
{"".join(fig_html(f, 1200) for f in gifs) or "<p>No GIF was written.</p>"}
<h2>Accuracy at each step (R2 and L2)</h2>
{"".join(fig_html(f, 1200) for f in acc) or "<p>No accuracy plot was written.</p>"}
<h2>Well models against NVRS</h2>
<div class="grid">{"".join(fig_html(f, 620) for f in wells) or "<p>No well plot was written.</p>"}</div>
</body></html>
"""
    with open(os.path.join(root, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(html)
    logger.info(f"All-steps report: {os.path.join(root, 'index.html')}")


@hydra.main(version_base="1.2", config_path="conf", config_name="DECK_CONFIG")
def main(cfg: DictConfig) -> None:
    """Main function for FVM surrogate comparison sequential processing."""
    # training_mode "physics": the forecast of the test rocks and its page, or with NORNE_COMPARE_PAGE=1
    # (nvrs_wf.sh compare, allsteps) the comparison below, with the forecast from the equations
    if training_mode(cfg) == "physics" and os.environ.get("NORNE_COMPARE_PAGE", "0") != "1":
        run_physics_only(cfg, "forecast")
        return
    # Initialize logging
    logger = setup_logging()

    if label_free(cfg):
        from physics_only.client import prepare_data
        prepare_data(cfg, logger)
    # Initialize simulation data types
    (
        _type_dict,
        _ecl_extensions,
        _dynamic_props,
        _ecl_vectors,
        _static_props,
        _SUPPORTED_DATA_TYPES,
    ) = simulation_data_types()
    DistributedManager.initialize()
    dist = DistributedManager()
    if "RANK" not in os.environ:
        os.environ["RANK"] = str(dist.rank)
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(dist.rank % torch.cuda.device_count())
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        device_id = dist.rank % gpu_count  # Map rank to available GPUs
        torch.cuda.set_device(device_id)
        logger.info(
            f"Process {dist.rank} is using GPU {device_id}: {torch.cuda.get_device_name(device_id)}"
        )
    else:
        logger.info(f"Process {dist.rank} is using CPU")
    device = dist.device
    all_steps = os.environ.get("NORNE_ALL_STEPS", "0") == "1"
    if all_steps:
        # keep the normal 10-step results: move them aside, run in a fresh FORWARD_RESULTS,
        # then file this run under COMPARE_RESULTS/<model>/ALL_STEPS_<n> and move them back
        import atexit
        _fr = to_absolute_path("../RESULTS/FORWARD_RESULTS")
        _fr_hold = _fr + "_held_during_all_steps"
        if os.path.exists(_fr_hold):
            raise RuntimeError(f"{_fr_hold} exists from an earlier all-steps run: put it back as {_fr} first")
        if os.path.exists(_fr):
            # shutil.move(_fr, _fr_hold)
            _rename_dir(_fr, _fr_hold)
        _sub = ("PINO" if cfg.custom.fno_type == "PINO" else "FNO") if cfg.custom.model_type == "FNO" else (
            "PI-TRANSOLVER" if cfg.custom.fno_type == "PINO" else "TRANSOLVER")
        atexit.register(_all_steps_file_away, _fr, _fr_hold, _sub,
                        # int(os.environ.get("NORNE_ALL_STEPS_N", "247")), logger)
                        _deck_report_steps(cfg, logger), logger)
    if not os.path.exists(to_absolute_path("../RESULTS/FORWARD_RESULTS")):
        os.makedirs(
            to_absolute_path("../RESULTS/FORWARD_RESULTS"), exist_ok=True
        )
    else:
        # keep the all-steps results (COMPARE_RESULTS/<model>/ALL_STEPS_*) across a 10-step rerun
        import glob as _glob
        _keep = {}
        _cr = to_absolute_path("../RESULTS/FORWARD_RESULTS/RESULTS/COMPARE_RESULTS")
        _kdir = to_absolute_path("../RESULTS/_all_steps_kept")
        for _d in _glob.glob(os.path.join(_cr, "*", "ALL_STEPS_*")):
            _dst = os.path.join(_kdir, os.path.basename(os.path.dirname(_d)), os.path.basename(_d))
            os.makedirs(os.path.dirname(_dst), exist_ok=True)
            shutil.move(_d, _dst)
            _keep[_dst] = _d
        shutil.rmtree(to_absolute_path("../RESULTS/FORWARD_RESULTS"))
        os.makedirs(
            to_absolute_path("../RESULTS/FORWARD_RESULTS"), exist_ok=True
        )
        for _src, _back in _keep.items():
            os.makedirs(os.path.dirname(_back), exist_ok=True)
            shutil.move(_src, _back)
        if os.path.isdir(_kdir):
            shutil.rmtree(_kdir, ignore_errors=True)
    oldfolder = os.getcwd()
    os.chdir(oldfolder)

    Trainmoe = "MoE"
    # the comparison runs the HYBRID well model alone: the per-rate choice of the 12-way selection
    # on the Well models step (well_model_choice.json), the model carried to HM and placement.
    # NORNE_COMPARE_HYBRID_ONLY=0 runs the four heads (CCR, FNO-1D, FNO+CCR, HYBRID) as before.
    _HYB_ONLY = os.environ.get("NORNE_COMPARE_HYBRID_ONLY", "1") == "1"
    if _HYB_ONLY:
        Trainmoe = "HYBRID"
    _log_ccr = (lambda *a, **k: None) if _HYB_ONLY else logger.info
    # _log_ccr("-----------------------------------------------------------------")
    _log_ccr(
        "Using Cluster Classify Regress (CCR) for peacemann model -Hard Prediction          "
    )

    _log_ccr("References for CCR include: ")
    _log_ccr(
        " (1): David E. Bernholdt, Mark R. Cianciosa, David L. Green, Jin M. Park,\n\
Kody J. H. Law, and Clement Etienam. Cluster, classify, regress:A general\n\
method for learning discontinuous functions.Foundations of Data Science,\n\
1(2639-8001-2019-4-491):491, 2019.\n"
    )

    _log_ccr(
        "(2): Clement Etienam, Kody Law, Sara Wade. Ultra-fast Deep Mixtures of\n\
Gaussian Process Experts. arXiv preprint arXiv:2006.13309, 2020.\n"
    )
    _log_ccr(
        "-----------------------------------------------------------------------"
    )
    pred_type = 1
    if cfg.custom.model_type == "FNO":
        if cfg.custom.fno_type == "PINO":
            folderr = os.path.join(
                oldfolder,
                "..",
                "RESULTS",
                "FORWARD_RESULTS",
                "RESULTS",
                "COMPARE_RESULTS",
                "PINO",
                "PEACEMANN_CCR",
            )
        else:
            folderr = os.path.join(
                oldfolder,
                "..",
                "RESULTS",
                "FORWARD_RESULTS",
                "RESULTS",
                "COMPARE_RESULTS",
                "FNO",
                "PEACEMANN_CCR",
            )
    else:
        if cfg.custom.fno_type == "PINO":
            folderr = os.path.join(
                oldfolder,
                "..",
                "RESULTS",
                "FORWARD_RESULTS",
                "RESULTS",
                "COMPARE_RESULTS",
                "PI-TRANSOLVER",
                "PEACEMANN_CCR",
            )
        else:
            folderr = os.path.join(
                oldfolder,
                "..",
                "RESULTS",
                "FORWARD_RESULTS",
                "RESULTS",
                "COMPARE_RESULTS",
                "TRANSOLVER",
                "PEACEMANN_CCR",
            )
    if _HYB_ONLY:
        folderr = folderr.replace("PEACEMANN_CCR", "PEACEMANN_HYBRID")
    os.makedirs(to_absolute_path(folderr), exist_ok=True)
    absolute_path = os.path.abspath(folderr)
    logger.info(f"Resolved path: {absolute_path}")
    logger.info(f"Directory created: {folderr}")
    degg = 3
    num_cores = multiprocessing.cpu_count()
    from utils.cores import cores_to_use
    njobs = cores_to_use()                       # 80 percent of the cores; NORNE_CPU_JOBS sets another number
    num_cores = njobs

    exper = sio.loadmat(to_absolute_path("../data/exper.mat"))
    experts = exper["expert"]
    mat = sio.loadmat(to_absolute_path("../data/conversions.mat"))
    from utils.array_utils import log_conversions; log_conversions(mat, logger)
    for key in mat:
        logger.debug(f"For key '{key}':")
    minK = mat["minK"]
    maxK = mat["maxK"]
    minT = mat["minT"]
    maxT = mat["maxT"]
    minP = mat["minP"]
    maxP = mat["maxP"]
    minQw = mat["minQW"]
    maxQw = mat["maxQW"]
    minQg = mat["minQg"]
    maxQg = mat["maxQg"]
    minQ = mat["minQ"]
    maxQ = mat["maxQ"]
    min_inn_fcn = mat["min_inn_fcn"]
    max_inn_fcn = mat["max_inn_fcn"]
    min_out_fcn = mat["min_out_fcn"]
    max_out_fcn = mat["max_out_fcn"]
    min_inn_fcn2 = mat["min_inn_fcn2"]
    max_inn_fcn2 = mat["max_inn_fcn2"]
    min_out_fcn2 = mat["min_out_fcn2"]
    max_out_fcn2 = mat["max_out_fcn2"]
    steppi = int(np.asarray(mat["steppi"]).item())
    N_ens = int(np.asarray(mat["N_ens"]).item())
    steppi_indices = mat["steppi_indices"].flatten()
    train_steppi_indices = steppi_indices.copy()
    if all_steps:
        # steppi = int(os.environ.get("NORNE_ALL_STEPS_N", "247"))
        steppi = _deck_report_steps(cfg, logger)  # from the deck's SCHEDULE; NORNE_ALL_STEPS_N overrides
        steppi_indices = np.arange(1, steppi + 1)
        logger.info(f"All-steps stress test: {steppi} report steps (training used steps {list(map(int, train_steppi_indices))})")
        # pressure and saturation maps only at the 10 trained steps, always (memory; user rule 2026-12-14);
        # R2/L2 and the well rates still cover every report step
        os.environ.setdefault("NORNE_COMPARE_PLOT_STEPS", ",".join(str(int(i)) for i in train_steppi_indices))
        logger.info(f"  field maps at the trained steps only: {os.environ['NORNE_COMPARE_PLOT_STEPS']}")
        # the state networks jump between the trained report steps (the dT they were trained on) and
        # the steps in between are interpolated in time; NORNE_AR_JUMP=0 steps through every report step
        if os.environ.get("NORNE_AR_JUMP", "1") != "0":
            _pos = [int(i) - 1 for i in train_steppi_indices if 1 <= int(i) <= steppi]
            os.environ["NORNE_WELL_ANCHORS"] = ",".join(map(str, _pos))   # the well head's trained sequence
            # out-of-time restart (NORNE_OOT_RESTART_DAY, 2026-12-13): past the last trained step the states
            # were held at its state. Now the last trained step is a restart: anchors are added past it, at
            # least NORNE_OOT_DT_MIN days apart (inside the trained dT range) and at the last step, and the
            # state networks step to each from the previous state (ccr_utils: restart clock t - day)
            # default since 2026-12-13: forecasting past the last trained step always restarts there (restart_hold,
            # NORNE_OOT_CLOCK=hold); NORNE_OOT_RESTART=0 keeps the old held-state forecast
            if (not os.environ.get("NORNE_OOT_RESTART_DAY", "").strip() and os.environ.get("NORNE_OOT_RESTART", "1") != "0"
                    and steppi > int(train_steppi_indices[-1])):
                _dd0 = _deck_report_days(cfg)
                if _dd0 is not None and len(_dd0) > _pos[-1]:
                    os.environ["NORNE_OOT_RESTART_DAY"] = str(int(round(_dd0[_pos[-1]])))
                    os.environ.setdefault("NORNE_OOT_DT_MIN", "60")
                    os.environ.setdefault("NORNE_OOT_CLOCK", "hold")
                    logger.info(f"Out-of-time restart on by default: restart day {os.environ['NORNE_OOT_RESTART_DAY']}, "
                                f"clock hold (NORNE_OOT_RESTART=0 turns it off)")
            # if os.environ.get("NORNE_OOT_RESTART_DAY", "").strip() and steppi > int(train_steppi_indices[-1]):
            if os.environ.get("NORNE_OOT_RESTART_DAY", "").strip() and steppi > int(train_steppi_indices[-1]):
                _dd = _deck_report_days(cfg) if "_deck_report_days" in globals() else None
                if _dd is not None and len(_dd) >= steppi:
                    _gap = float(os.environ.get("NORNE_OOT_DT_MIN", "60"))
                    _last = _dd[_pos[-1]]
                    for _k in range(_pos[-1] + 1, steppi):
                        if _dd[_k] - _last >= _gap or _k == steppi - 1:
                            _pos.append(_k)
                            _last = _dd[_k]
                    logger.info(f"Out-of-time restart: anchors past the last trained step at report steps "
                                f"{[p + 1 for p in _pos if p >= int(train_steppi_indices[-1])]}")
            os.environ["NORNE_AR_ANCHORS"] = ",".join(map(str, _pos))
        else:
            os.environ.pop("NORNE_AR_ANCHORS", None)
            os.environ.pop("NORNE_WELL_ANCHORS", None)
    effective = mat["effective"]
    target_min = 0.01
    target_max = 1
    input_variables = cfg.custom.input_properties
    output_variables = cfg.custom.output_properties
    nx = cfg.custom.PROPS.nx
    ny = cfg.custom.PROPS.ny
    nz = cfg.custom.PROPS.nz
    sourc_dir = cfg.custom.file_location
    source_dir = to_absolute_path(sourc_dir)
    active_cells_ensemble = np.reshape(effective, (nx * ny * nz, N_ens), "F")
    effective = active_cells_ensemble[:, 0].reshape(-1, 1)
    active_mask_3d = np.genfromtxt(os.path.join(source_dir, "actnum.out"), dtype="float")
    active_mask_3d = np.reshape(active_mask_3d, (nx, ny, nz), "F")
    Ne = 1
    with gzip.open(to_absolute_path("../data/static.pkl.gz"), "rb") as f2:
        X_data1 = pickle.load(f2)
    from utils.array_utils import log_data_check; log_data_check(X_data1, logger, "static.pkl.gz")
    perm_ensemble = X_data1["ensemble"]
    logger.info("Permeability ensemble shape: %s", perm_ensemble.shape)
    poro_ensemble = X_data1["ensemblep"]
    fault_ensemble = X_data1["ensemblefault"]
    #index = 20
    # a training member (0-based; randint is inclusive at both ends); its stored initial
    # state feeds pini / sini (utils/initial_state.py), as in training
    # a random member of the TRAINING part: the last NORNE_VAL_FRAC of the members are held out
    _n_val = int(round(float(os.environ.get("NORNE_VAL_FRAC", "0.1")) * cfg.custom.ntrain))
    index = int(os.environ.get("NORNE_INFER_MEMBER", random.randint(0, cfg.custom.ntrain - _n_val - 1)))
    if index >= perm_ensemble.shape[1]:  # fewer rocks supplied than ntrain
        logger.info(f"rock {index} asked for, {perm_ensemble.shape[1]} supplied: rock {index % perm_ensemble.shape[1]} is used")
        index %= perm_ensemble.shape[1]
    os.environ["NORNE_INIT_MEMBER"] = str(index)
    # logger.info(f"Inference on training member {index}")
    _set = "held-out" if index >= cfg.custom.ntrain - _n_val else "training"
    logger.info(f"Inference on {_set} member {index}")
    try:  # the member, for the section report (runs/norne_wf/section_reports.py draws its rock)
        _mdir = to_absolute_path("../RESULTS/FORWARD_RESULTS/RESULTS/COMPARE_RESULTS")
        os.makedirs(_mdir, exist_ok=True)
        with open(os.path.join(_mdir, "member.json"), "w") as _fh:
            # json.dump({"member": index, "set": _set, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, _fh)
            json.dump({"member": index, "set": _set, "steps": int(steppi),
                       "trained_steps": int(len(train_steppi_indices)),
                       "deck_steps": int(_deck_report_steps(cfg)),
                       "time": time.strftime("%Y-%m-%d %H:%M:%S")}, _fh)
    except OSError as _ex:
        logger.info(f"member.json not written: {_ex}")
    perm_use = perm_ensemble[:, index].reshape(-1, 1)
    poro_use = poro_ensemble[:, index].reshape(-1, 1)
    fault_use = fault_ensemble[:, index].reshape(-1, 1)
    active_cells_ensemble = np.reshape(effective, (nx, ny, nz), "F")
    filename = cfg.custom.COMPLETIONS_DATA
    filename_fault = to_absolute_path(cfg.custom.FAULT_DATA)
    FAULT_INCLUDE = cfg.custom.FAULT_INCLUDE
    logger.info("Fault include: %s", FAULT_INCLUDE)
    PERMX_INCLUDE = cfg.custom.PERMX_INCLUDE
    PORO_INCLUDE = cfg.custom.PORO_INCLUDE
    gas_injectors, producers, injectors = read_compdats2(
        cfg.custom.COMPLETIONS_DATA, cfg.custom.SUMMARY_DATA
    )  # filename
    from utils.array_utils import log_wells; log_wells(producers, injectors, gas_injectors, logger)
    N_injw = len(injectors)
    N_pr = len(producers)  # Number of producers
    logger.info("Number of producers: %s", N_pr)
    N_injg = len(gas_injectors)
    well_names = [entry[-1] for entry in producers]
    well_namesg = [entry[-1] for entry in gas_injectors]  # Adjust index as needed
    well_namesw = [entry[-1] for entry in injectors]  # Adjust index as needed
    columns = well_names
    compdat_data = read_compdats(filename, well_names)
    compdat_datag = read_compdats(filename, well_namesg)
    compdat_dataw = read_compdats(filename, well_namesw)
    filenamea = os.path.basename(cfg.custom.DECK)
    filenameui = os.path.splitext(filenamea)[0]
    if cfg.custom["numerical_solver"] == "nvrs":
        string_simulation_command = (
            f"bash {to_absolute_path('../scripts/run_nvrs.sh')} {filenamea}"
        )
    elif cfg.custom["numerical_solver"] == "flow":
        string_simulation_command = (
            f"mpirun --oversubscribe --allow-run-as-root -np 32 "
            f"flow "
            f"{filenamea} "
            f"--parsing-strictness=low "
            f"--enable-ecl-output=true "
        )
    else:
        string_simulation_command = f"ecl100 {filenamea} "
    oldfolder2 = os.getcwd()
    path_out = "../RESULTS/FORWARD_RESULTS/RESULTS/True_Flow"
    os.makedirs(to_absolute_path(path_out), exist_ok=True)
    copy_files(cfg.custom.file_location, path_out)
    save_files(
        perm_use,
        poro_use,
        fault_use,
        path_out,
        oldfolder2,
        FAULT_INCLUDE,
        PERMX_INCLUDE,
        PORO_INCLUDE,
    )
    excel = 1
    # logger.info("---------------------------------------------------------------------")
    logger.info("")
    # logger.info("|-----------------------------------------------------------------|")
    # logger.info("|                 RUN NVRS-CUDA                                   |")
    # logger.info("|-----------------------------------------------------------------|")
    _rep.section("Run NVRS-CUDA (the reference)")
    start_time_plots1 = time.time()
    # Run_simulator(path_out, oldfolder2, string_simulation_command)
    # NORNE_REUSE_REF_DIR (2026-12-13): the same reference run for every mode of a stress test; its output
    # files are copied in (written there by the first mode, NORNE_SAVE_REF_DIR) instead of running again
    _reuse = os.environ.get("NORNE_REUSE_REF_DIR", "").strip()
    if _reuse and os.path.isfile(os.path.join(_reuse, "FULLNORNE.UNSMRY")):
        for _f in os.listdir(_reuse):
            shutil.copy2(os.path.join(_reuse, _f), os.path.join(path_out, _f))
        logger.info(f"  NVRS-CUDA reference reused from {_reuse}")
    else:
        Run_simulator(path_out, oldfolder2, string_simulation_command)
        _save = os.environ.get("NORNE_SAVE_REF_DIR", "").strip()
        if _save:
            os.makedirs(_save, exist_ok=True)
            for _f in os.listdir(path_out):
                if _f.startswith("FULLNORNE") and os.path.isfile(os.path.join(path_out, _f)):
                    shutil.copy2(os.path.join(path_out, _f), os.path.join(_save, _f))
    # elapsed_time_secs = (time.time() - start_time_plots1) / 2
    # 2026-12-15 (user): the /2 was a rough guess; the speed-up uses the simulator's own run time, the
    # "simulation finished in X s" line of nvrs.log (no launch, deck reading or output writing); wall clock if absent
    elapsed_time_secs = time.time() - start_time_plots1
    try:
        import re as _re
        with open(os.path.join(path_out, "nvrs.log"), errors="ignore") as _fh:
            _m = _re.findall(r"simulation finished in\s+([0-9.]+)\s*s", _fh.read())
        if _m:
            logger.info(f"  NVRS-CUDA wall clock {elapsed_time_secs:.2f} s, of which the simulation {float(_m[-1]):.2f} s (used for the speed-up)")
            elapsed_time_secs = float(_m[-1])
    except OSError:
        pass
    msg = "Reservoir simulation with NVRS-CUDA took: {} secs (Wall clock time)".format(timedelta(
        seconds=round(elapsed_time_secs)
    ))
    logger.info(msg)

    logger.info("Finished NVRS-CUDA simulations")
    input_variables = cfg.custom.input_properties
    output_variables = cfg.custom.output_properties
    input_variables2 = cfg.custom.input_properties2
    # output_variables2 = cfg.custom.output_properties2
    # logger.info("|-----------------------------------------------------------------|")
    # logger.info("|                 DATA CURATION IN PROCESS                        |")
    # logger.info("|-----------------------------------------------------------------|")
    _rep.section("Data curation")
    N = Ne
    pressure = []
    Sgas = []
    Swater = []
    Soil = []
    Time = []
    permeability = np.zeros((N, 1, nx, ny, nz))
    porosity = np.zeros((N, 1, nx, ny, nz))
    actnumm = np.zeros((N, 1, nx, ny, nz))
    folder = path_out
    return_values = get_all_properties(
        folder,
        nx,
        ny,
        nz,
        oldfolder,
        steppi,
        steppi_indices,
        filenameui,
        injectors,
        gas_injectors,
        filename,
        compdat_datag,
        compdat_dataw,
        compdat_data,
        input_variables,
        output_variables,
        filename_fault,
        FAULT_INCLUDE,
    )
    pressure_true = (
        return_values.get("PRESSURE", None) if "PRESSURE" in output_variables else None
    )
    Swater_true = (
        return_values.get("SWAT", None) if "SWAT" in output_variables else None
    )
    Sgas_true = return_values.get("SGAS", None) if "SGAS" in output_variables else None
    Soil_true = return_values.get("SOIL", None) if "SOIL" in output_variables else None
    if pressure_true is not None:
        pressure_true = pressure_true[None, :, :, :, :]
    if Swater_true is not None:
        Swater_true = Swater_true[None, :, :, :, :]
    if Sgas_true is not None:
        Sgas_true = Sgas_true[None, :, :, :, :]
    if Soil_true is not None:
        Soil_true = Soil_true[None, :, :, :, :]
    Time = return_values.get("Time")  # Mandatory value
    # Extract rates for potential future use
    return_values.get("QG")  # Extract gas rates
    return_values.get("QW")  # Extract water rates
    return_values.get("QO")  # Extract oil rates
    return_values.get("FAULT", None) if "FAULT" in input_variables else None
    Time = np.stack(Time, axis=0)
    Time = Time[None, :, :, :, :]
    if dist.rank == 0 and not all_steps:  # the all-steps axis must not replace the training one
        with gzip.open(to_absolute_path("../data/time_train.pkl.gz"), "wb") as f1:
            pickle.dump(Time, f1)

    active_mask_5d = np.zeros((1, 1, nx, ny, nz), dtype=np.float32)
    active_mask_5d[0, 0, :, :, :] = active_mask_3d[:, :, ::-1]   # actnum lists the layers from the top, the fields from the bottom
    Soil_true = (np.ones_like(pressure_true) * active_mask_5d) - (
        (Sgas_true * active_mask_5d) + (Swater_true * active_mask_5d)
    )
    Soil_true = np.clip(Soil_true, 0, 1)
    permeability[0, 0, :, :, :] = np.reshape(perm_ensemble[:, index], (nx, ny, nz), "F")
    porosity[0, 0, :, :, :] = np.reshape(poro_ensemble[:, index], (nx, ny, nz), "F")
    actnumm[0, 0, :, :, :] = np.reshape(effective, (nx, ny, nz), "F")
    well_measurements = cfg.custom.well_measurements
    lenwels = len(well_measurements)
    _, out_fcn_true = Get_data_FFNN1(
        folder,
        oldfolder2,
        N,
        pressure_true,
        Sgas_true,
        Swater_true,
        Soil_true,
        permeability,
        Time,
        steppi,
        steppi_indices,
        N_pr,
        producers,
        compdat_data,
        filenameui,
        well_measurements,
        lenwels,
    )

    # logger.info("|-----------------------------------------------------------------|")
    # logger.info("|                 DATA CURATION FINISHED                          |")
    # logger.info("|-----------------------------------------------------------------|")
    # _rep.section("Data curation finished")
    # logger.info("---------------------------------------------------------------------")
    logger.info("")
    # logger.info("|-----------------------------------------------------------------|")
    # logger.info(
    # "|          RUN  NVIDIA PHYSICSNEMO RESERVOIR SIMULATION SURROGATE     |"
    # )
    _rep.section("Run the PhysicsNeMo surrogate")
    # logger.info("|-----------------------------------------------------------------|")
    os.chdir(folder)
    Qg = np.zeros((steppi, nx, ny, nz))
    Qw = np.zeros((steppi, nx, ny, nz))
    Qo = np.zeros((steppi, nx, ny, nz))
    seeg, seew = extract_qs(
        steppi, steppi_indices, filenameui, injectors, gas_injectors, filename
    )
    os.chdir(oldfolder2)
    awater, agas, aoil = get_dyna2(
        steppi, compdat_dataw, compdat_datag, compdat_data, Qw, Qg, Qo, seew, seeg,
        names_w=[e[-1] for e in injectors], names_g=[e[-1] for e in gas_injectors],
    )
    aqq = awater + agas + aoil
    param_temp = {}
    if "FAULT" in input_variables:
        param_temp["FAULT"] = fault_use
    if "PERM" in input_variables:
        param_temp["PERM"] = perm_use
    if "PORO" in input_variables:
        param_temp["PORO"] = poro_use
    inn = ensemble_pytorch(
        param_temp,
        nx,
        ny,
        nz,
        Ne,
        active_cells_ensemble,
        oldfolder,
        target_min,
        target_max,
        minK,
        maxK,
        minT,
        maxT,
        minP,
        maxP,
        minQ,
        maxQ,
        minQw,
        maxQw,
        minQg,
        maxQg,
        steppi,
        device,
        steppi_indices,
        input_variables,
        cfg,
    )
    from utils.array_utils import log_data_check; log_data_check(inn, logger, "Inference inputs")


    logger.info("Finished constructing Pytorch inputs")
    # logger.info("*******************Load the trained Forward models*******************")
    input_variables2 = cfg.custom.input_properties2
    # output_variables2 = cfg.custom.output_properties2
    input_keys = []
    if "PERM" in input_variables:
        input_keys.append("perm")
    if "PORO" in input_variables:
        input_keys.append("poro")
    if "PINI" in input_variables:
        input_keys.append("pini")
    if "SINI" in input_variables:
        input_keys.append("sini")
    if "SGINI" in input_variables:
        input_keys.append("sgini")
    if "SOINI" in input_variables:
        input_keys.append("soini")
    if "FAULT" in input_variables:
        input_keys.append("fault")
    if "WTIR" in input_variables2:
        input_keys.append("Q")
    if "WGIR" in input_variables2:
        input_keys.append("Qg")
    if "WWIR" in input_variables2:
        input_keys.append("Qw")
    if "DELTA_TIME" in input_variables2:
        input_keys.append("dt")
        input_keys.append("t")
    # input_keys_peacemann = ["X"]
    output_keys_peacemann = ["Y"]
    output_keys_pressure = []
    if "PRESSURE" in output_variables:
        output_keys_pressure.append("pressure")
    output_keys_gas = []
    if "SGAS" in output_variables:
        output_keys_gas.append("gas_sat")
    output_keys_saturation = []
    if "SWAT" in output_variables:
        output_keys_saturation.append("water_sat")
    output_keys_oil = []
    if "SOIL" in output_variables:
        output_keys_oil.append("oil_sat")

    if cfg.custom.model_type == "FNO":
        if "PRESSURE" in output_variables:
            fno_supervised_pressure = create_pressure_model(len(input_keys), len(output_keys_pressure), device)
        if "SGAS" in output_variables:
            fno_supervised_gas = create_state_model("gas", len(input_keys), len(output_keys_gas), device)
        fno_supervised_peacemann = create_fno_model(
            2 + (4 * N_pr),
            lenwels * N_pr,
            len(output_keys_peacemann),
            dist.device,
            num_fno_modes=13,            
            decoder_layers=1,        
            padding=20,              
            num_fno_layers=5,        
            dimension=1,
        )
        if "SWAT" in output_variables:
            fno_supervised_saturation = create_state_model("saturation", len(input_keys), len(output_keys_saturation), device)
        if "SOIL" in output_variables:
            fno_supervised_oil = create_state_model("oil", len(input_keys), len(output_keys_oil), device)
    else:
        if "PRESSURE" in output_variables:
            fno_supervised_pressure = create_transolver_model(
                functional_dim=len(input_keys),
                out_dim=len(output_keys_pressure),
                device=device,
                n_layers=4,
                n_hidden=24,
                n_head=12,
                structured_shape=(nx, ny),
                use_te=True,
            )
        if "SGAS" in output_variables:
            fno_supervised_gas = create_transolver_model(
                functional_dim=len(input_keys),
                out_dim=len(output_keys_gas),
                device=device,
                n_layers=4,
                n_hidden=24,
                n_head=12,
                structured_shape=(nx, ny),
                use_te=True,
            )
        fno_supervised_peacemann = create_fno_model(
            2 + (4 * N_pr),
            lenwels * N_pr,
            len(output_keys_peacemann),
            dist.device,
            num_fno_modes=13,            
            decoder_layers=1,        
            padding=20,              
            num_fno_layers=5,        
            dimension=1,
        )
        if "SWAT" in output_variables:
            fno_supervised_saturation = create_transolver_model(
                functional_dim=len(input_keys),
                out_dim=len(output_keys_saturation),
                device=device,
                n_layers=4,
                n_hidden=24,
                n_head=12,
                structured_shape=(nx, ny),
                use_te=True,
            )
        if "SOIL" in output_variables:
            fno_supervised_oil = create_transolver_model(
                functional_dim=len(input_keys),
                out_dim=len(output_keys_oil),
                device=device,
                n_layers=4,
                n_hidden=24,
                n_head=12,
                structured_shape=(nx, ny),
                use_te=True,

        )

    # training_mode "physics": the forecast comes from the equations (physics_only/client.py), no networks trained on data
    if label_free(cfg):
        models = {}
    elif cfg.custom.model_type == "FNO":
        if cfg.custom.fno_type == "FNO":
            os.chdir("../MODELS/FNO")
            # logger.info(
            # "|-----------------------------------------------------------------|"
            # )
            # logger.info(
            # "|                     FNO MODEL LEARNING    :                     |"
            # )
            _rep.section("Load the trained surrogate (FNO)")
            # logger.info(
            # "|-----------------------------------------------------------------|"
            # )

            # logger.info(
            # "|-------------------------------------------------------------------------|"
            # )
            # logger.info(
            # "|   PRESSURE MODEL = FNO;   SATUARATION MODEL = FNO; PEACEMAN MODEL = FNO |"
            # )
            print("  Pressure, saturation and well models: FNO", flush=True)
            # logger.info(
            # "|-------------------------------------------------------------------------|"
            # )
            models = {}
            base_paths = {
                "pressure": "./checkpoints_pressure",
                "gas": "./checkpoints_gas",
                "peacemann": "./checkpoints_peacemann",
                "saturation": "./checkpoints_saturation",
                "oil": "./checkpoints_oil",
            }
            if "PRESSURE" in output_variables:
                logger.debug("Loading Surrogate Model for Pressure")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["pressure"], "fno_pressure_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["pressure"], "checkpoint.pth")
                fno_supervised_pressure = load_modell(
                    fno_supervised_pressure,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "PRESSURE",
                )
                models["pressure"] = fno_supervised_pressure
            if "SGAS" in output_variables:
                logger.debug("Loading Surrogate Model for Gas")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["gas"], "fno_gas_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["gas"], "checkpoint.pth")

                fno_supervised_gas = load_modell(
                    fno_supervised_gas,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SGAS",
                )
                models["gas"] = fno_supervised_gas
            logger.debug("Loading Surrogate Model for Peacemann")
            if excel == 1:
                model_path = os.path.join(
                    base_paths["peacemann"], "fno_peacemann_forward_model.pth"
                )
            else:
                model_path = os.path.join(base_paths["peacemann"], "checkpoint.pth")
            fno_supervised_peacemann = load_modell(
                fno_supervised_peacemann,
                model_path,
                cfg.custom.model_Distributed,
                device,
                excel,
                "PEACEMANN",
            )
            models["peacemann"] = fno_supervised_peacemann
            if "SWAT" in output_variables:
                logger.debug("Loading Surrogate Model for Saturation")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["saturation"], "fno_saturation_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(
                        base_paths["saturation"], "checkpoint.pth"
                    )
                fno_supervised_saturation = load_modell(
                    fno_supervised_saturation,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SWAT",
                )
                models["saturation"] = fno_supervised_saturation
            if "SOIL" in output_variables:
                logger.debug("Loading Surrogate Model for oil")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["oil"], "fno_oil_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["oil"], "checkpoint.pth")
                fno_supervised_oil = load_modell(
                    fno_supervised_oil,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SOIL",
                )
                models["oil"] = fno_supervised_oil
        else:
            os.chdir("../MODELS/PINO")
            # logger.info(
            # "|-----------------------------------------------------------------|"
            # )
            # logger.info(
            # "|                     PINO MODEL LEARNING    :                     |"
            # )
            _rep.section("Load the trained surrogate (PINO)")
            # logger.info(
            # "|-----------------------------------------------------------------|"
            # )

            # logger.info(
            # "|-------------------------------------------------------------------------|"
            # )
            # logger.info(
            # "|   PRESSURE MODEL = FNO;   SATUARATION MODEL = FNO; PEACEMAN MODEL = FNO |"
            # )
            print("  Pressure, saturation and well models: FNO", flush=True)
            # logger.info(
            # "|-------------------------------------------------------------------------|"
            # )

            models = {}
            base_paths = {
                "pressure": "./checkpoints_pressure",
                "gas": "./checkpoints_gas",
                "peacemann": "./checkpoints_peacemann",
                "saturation": "./checkpoints_saturation",
                "oil": "./checkpoints_oil",
            }
            if "PRESSURE" in output_variables:
                logger.debug("Loading Surrogate Model for Pressure")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["pressure"], "pino_pressure_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["pressure"], "checkpoint.pth")

                fno_supervised_pressure = load_modell(
                    fno_supervised_pressure,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "PRESSURE",
                )
                models["pressure"] = fno_supervised_pressure
            if "SGAS" in output_variables:
                logger.debug("Loading Surrogate Model for Gas")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["gas"], "pino_gas_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["gas"], "checkpoint.pth")
                fno_supervised_gas = load_modell(
                    fno_supervised_gas,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SGAS",
                )
                models["gas"] = fno_supervised_gas
            logger.debug("Loading Surrogate Model for Peacemann")
            if excel == 1:
                model_path = os.path.join(
                    base_paths["peacemann"], "pino_peacemann_forward_model.pth"
                )
            else:
                model_path = os.path.join(base_paths["peacemann"], "checkpoint.pth")
            fno_supervised_peacemann = load_modell(
                fno_supervised_peacemann,
                model_path,
                cfg.custom.model_Distributed,
                device,
                excel,
                "PEACEMANN",
            )
            models["peacemann"] = fno_supervised_peacemann
            if "SWAT" in output_variables:
                logger.debug("Loading Surrogate Model for Saturation")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["saturation"], "pino_saturation_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["saturation"], "checkpoint.pth")
                fno_supervised_saturation = load_modell(
                    fno_supervised_saturation,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SWAT",
                )
                models["saturation"] = fno_supervised_saturation
            if "SOIL" in output_variables:
                logger.debug("Loading Surrogate Model for oil")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["oil"], "pino_oil_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["oil"], "checkpoint.pth")
                fno_supervised_oil = load_modell(
                    fno_supervised_oil,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SOIL",
                )
                models["oil"] = fno_supervised_oil

    else:
        if cfg.custom.fno_type == "FNO":
            os.chdir("../MODELS/TRANSOLVER")
            # logger.info(
            # "|-----------------------------------------------------------------|"
            # )
            # logger.info(
            # "|                     TRANSOLVER MODEL LEARNING    :              |"
            # )
            _rep.section("Load the trained surrogate (Transolver)")
            # logger.info(
            # "|-----------------------------------------------------------------|"
            # )

            # logger.info(
            # "|-------------------------------------------------------------------------|"
            # )
            # logger.info(
            # "| PRESSURE MODEL = TRANSOLVER;  SATUARATION MODEL = TRANSOLVER; PEACEMAN MODEL = FNO |"
            # )
            print("  Pressure and saturation: Transolver, well model: FNO", flush=True)
            # logger.info(
            # "|-------------------------------------------------------------------------|"
            # )
            models = {}
            base_paths = {
                "pressure": "./checkpoints_pressure",
                "gas": "./checkpoints_gas",
                "peacemann": "./checkpoints_peacemann",
                "saturation": "./checkpoints_saturation",
                "oil": "./checkpoints_oil",
            }
            if "PRESSURE" in output_variables:
                logger.debug("Loading Surrogate Model for Pressure")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["pressure"], "transolver_pressure_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["pressure"], "checkpoint.pth")
                fno_supervised_pressure = load_modell(
                    fno_supervised_pressure,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "PRESSURE",
                )
                models["pressure"] = fno_supervised_pressure
            if "SGAS" in output_variables:
                logger.debug("Loading Surrogate Model for Gas")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["gas"], "transolver_gas_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["gas"], "checkpoint.pth")

                fno_supervised_gas = load_modell(
                    fno_supervised_gas,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SGAS",
                )
                models["gas"] = fno_supervised_gas
            logger.debug("Loading Surrogate Model for Peacemann")
            if excel == 1:
                model_path = os.path.join(
                    base_paths["peacemann"], "fno_peacemann_forward_model.pth"
                )
            else:
                model_path = os.path.join(base_paths["peacemann"], "checkpoint.pth")
            fno_supervised_peacemann = load_modell(
                fno_supervised_peacemann,
                model_path,
                cfg.custom.model_Distributed,
                device,
                excel,
                "PEACEMANN",
            )
            models["peacemann"] = fno_supervised_peacemann
            if "SWAT" in output_variables:
                logger.debug("Loading Surrogate Model for Saturation")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["saturation"], "transolver_saturation_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(
                        base_paths["saturation"], "checkpoint.pth"
                    )

                fno_supervised_saturation = load_modell(
                    fno_supervised_saturation,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SWAT",
                )
                models["saturation"] = fno_supervised_saturation
            if "SOIL" in output_variables:
                logger.debug("Loading Surrogate Model for oil")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["oil"], "transolver_oil_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["oil"], "checkpoint.pth")
                fno_supervised_oil = load_modell(
                    fno_supervised_oil,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SOIL",
                )
                models["oil"] = fno_supervised_oil
        else:
            os.chdir("../MODELS/PI-TRANSOLVER")
            # logger.info(
            # "|-----------------------------------------------------------------|"
            # )
            # logger.info(
            # "|                     PI-TRANSOLVER MODEL LEARNING    :           |"
            # )
            _rep.section("Load the trained surrogate (PI-Transolver)")
            # logger.info(
            # "|-----------------------------------------------------------------|"
            # )

            # logger.info(
            # "|-------------------------------------------------------------------------|"
            # )
            # logger.info(
            # "|   PRESSURE MODEL = PI-TRANSOLVER;   SATUARATION MODEL = PI-TRANSOLVER; PEACEMAN MODEL = FNO |"
            # )
            print("  Pressure and saturation: PI-Transolver, well model: FNO", flush=True)
            # logger.info(
            # "|-------------------------------------------------------------------------|"
            # )

            models = {}
            base_paths = {
                "pressure": "./checkpoints_pressure",
                "gas": "./checkpoints_gas",
                "peacemann": "./checkpoints_peacemann",
                "saturation": "./checkpoints_saturation",
                "oil": "./checkpoints_oil",
            }
            if "PRESSURE" in output_variables:
                logger.debug("Loading Surrogate Model for Pressure")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["pressure"], "pi-transolver_pressure_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["pressure"], "checkpoint.pth")

                fno_supervised_pressure = load_modell(
                    fno_supervised_pressure,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "PRESSURE",
                )
                models["pressure"] = fno_supervised_pressure
            if "SGAS" in output_variables:
                logger.debug("Loading Surrogate Model for Gas")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["gas"], "pi-transolver_gas_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["gas"], "checkpoint.pth")
                fno_supervised_gas = load_modell(
                    fno_supervised_gas,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SGAS",
                )
                models["gas"] = fno_supervised_gas
            logger.debug("Loading Surrogate Model for Peacemann")
            if excel == 1:
                model_path = os.path.join(
                    base_paths["peacemann"], "pino_peacemann_forward_model.pth"
                )
            else:
                model_path = os.path.join(base_paths["peacemann"], "checkpoint.pth")
            fno_supervised_peacemann = load_modell(
                fno_supervised_peacemann,
                model_path,
                cfg.custom.model_Distributed,
                device,
                excel,
                "PEACEMANN",
            )
            models["peacemann"] = fno_supervised_peacemann
            if "SWAT" in output_variables:
                logger.debug("Loading Surrogate Model for Saturation")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["saturation"], "pi-transolver_saturation_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["saturation"], "checkpoint.pth")
                fno_supervised_saturation = load_modell(
                    fno_supervised_saturation,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SWAT",
                )
                models["saturation"] = fno_supervised_saturation
            if "SOIL" in output_variables:
                logger.debug("Loading Surrogate Model for oil")
                if excel == 1:
                    model_path = os.path.join(
                        base_paths["oil"], "pi-transolver_oil_forward_model.pth"
                    )
                else:
                    model_path = os.path.join(base_paths["oil"], "checkpoint.pth")
                fno_supervised_oil = load_modell(
                    fno_supervised_oil,
                    model_path,
                    cfg.custom.model_Distributed,
                    device,
                    excel,
                    "SOIL",
                )
                models["oil"] = fno_supervised_oil

    os.chdir(oldfolder)
    active_mask_3d_new = active_mask_3d
    # logger.info("********************Model Loaded*************************************")
    if label_free(cfg):
        os.environ["TRAIN_MODE"] = "physics"  # the plot labels read it
        _rep.section("Forecast without labels (the rates come from the equations)", head="HYBRID")
    elif _HYB_ONLY:
        _rep.section("Surrogate with the HYBRID well model (per-rate choice of the 12-way well-model selection)",
                     head="HYBRID")
    else:
        _rep.section("Well model 1 of 4: CCR", head="CCR")  # runs for the state plots; not reported
    # one-off setup before the timer (HM pays it once, not per forward): the deck's schedule and
    # the well models' libraries
    try:
        import xgboost  # noqa: F401
        from utils.well_open_mask import deck_days, schedule_open
        _dk = to_absolute_path(os.path.join(cfg.custom.file_location, os.path.basename(cfg.custom.DECK)))
        deck_days(_dk)
        schedule_open(_dk, [w[-1] for w in producers])
    except Exception:
        pass
    # load the HYBRID well models before the clock starts: the first load reads them over the G: drive
    # (13.2 s on a cold cache, 3.2 s warm, 12-12); the timer is the forward alone
    if str(Trainmoe) == "HYBRID" and not label_free(cfg):
        from utils.well_hybrid import get_hybrid as _gh0
        _gh0(device)
    _fwd = lambda: Forward_model_ensemble(  # noqa: E731
        Ne,
        inn,
        steppi,
        min_inn_fcn,
        max_inn_fcn,
        target_min,
        target_max,
        minK,
        maxK,
        minT,
        maxT,
        minP,
        maxP,
        models,
        device,
        min_out_fcn,
        max_out_fcn,
        Time,
        active_mask_3d,
        Trainmoe,
        num_cores,
        pred_type,
        oldfolder,
        degg,
        experts,
        min_out_fcn2,
        max_out_fcn2,
        min_inn_fcn2,
        max_inn_fcn2,
        producers,
        compdat_data,
        output_variables,
        well_measurements,
        cfg,
        N_pr,
        lenwels,
        active_mask_3d_new,
        awater,
        agas,
        aoil,
        aqq,
        nx,
        ny,
        nz,
        minQ,
        maxQ,
        minQw,
        maxQw,
        minQg,
        maxQg,
    )
    if label_free(cfg):  # the first forecast also loads the networks and compiles, once per start: not part of the time of a forecast
        start_time_plots2 = time.time()
        _fwd()
        print(f"  Start-up, once: {time.time() - start_time_plots2:.1f} s (loading, compiling and a first forecast)", flush=True)
    start_time_plots2 = time.time()
    simout = _fwd()
    elapsed_time_secs2 = time.time() - start_time_plots2
    msg = (
        f"Reservoir simulation with Nvidia PhysicsNeMo (CCR - Hard prediction)  took: {timedelta(seconds=round(elapsed_time_secs2))} secs (Wall clock time)"
    )
    # logger.info(msg)

    if "PRESSURE" in output_variables:
        pressure = simout["PRESSURE"]
    if "SWAT" in output_variables:
        Swater = simout["SWAT"]
    if "SOIL" in output_variables:
        Soil = simout["SOIL"]
    if "SGAS" in output_variables:
        Sgas = simout["SGAS"]
    ouut_peacemann = simout["ouut_p"]
    physicsnemo_time = elapsed_time_secs2
    flow_time = elapsed_time_secs

    # NORNE_DUMP_STATES=<file.npz> (2026-12-15, the out-of-time test, runs/norne_wf/oot_extrapolate.py): the
    # NVRS-CUDA and surrogate states at every report step, the member's rock and the report days, so every
    # well model can be scored on them afterwards.  Off unless set; nothing else changes.
    _dump = os.environ.get("NORNE_DUMP_STATES", "").strip()
    if _dump and dist.rank == 0:
        try:
            _f16 = lambda a: None if a is None else np.asarray(  # noqa: E731
                a.detach().cpu().numpy() if torch.is_tensor(a) else a, np.float32)[0]
            _tt = np.asarray(Time, np.float64)
            _days = _tt.reshape(_tt.shape[0], _tt.shape[1], -1)[0, :, 0]
            np.savez_compressed(
                _dump, perm=np.asarray(perm_ensemble[:, index], np.float32), maxK=np.float64(np.ravel(maxK)[0]),
                days=_days, nx=nx, ny=ny, nz=nz,
                **{f"{k}_{w}": _f16(a) for k, (pr, tr) in (("pressure", (pressure, pressure_true)),
                                                         ("water", (Swater, Swater_true)),
                                                         ("oil", (Soil, Soil_true)), ("gas", (Sgas, Sgas_true)))
                   for w, a in (("pred", pr), ("true", tr))},
                # the unmasked surrogate fields the well models read in the forward (utils/ccr_utils.py)
                **{f"{k}_pred_raw": _f16(simout[r]) for k, r in (("pressure", "RAW_PRESSURE"), ("water", "RAW_SWAT"),
                                                                  ("oil", "RAW_SOIL"), ("gas", "RAW_SGAS"))
                   if r in simout})
            logger.info(f"states at every report step written to {_dump} (NORNE_DUMP_STATES)")
        except Exception as _e:  # the dump is an extra; the comparison still runs
            logger.info(f"NORNE_DUMP_STATES: not written ({_e})")

    compare_and_analyze_results(
        timing=CompareTiming(
            physicsnemo_time=physicsnemo_time,
            flow_time=flow_time,
        ),
        grid=CompareGrid(
            nx=nx, ny=ny, nz=nz,
            steppi=steppi, steppi_indices=steppi_indices,
            Ne=Ne,
        ),
        fields=CompareFields(
            pressure_pred=pressure, pressure_true=pressure_true,
            water_pred=Swater, water_true=Swater_true,
            oil_pred=Soil, oil_true=Soil_true,
            gas_pred=Sgas, gas_true=Sgas_true,
        ),
        wells=CompareWells(
            N_pr=N_pr, N_injw=N_injw, N_injg=N_injg,
            lenwels=lenwels,
            injectors=injectors, producers=producers,
            gas_injectors=gas_injectors,
            well_names=well_names,
            columns=columns,
            compdat_data=compdat_data,
        ),
        well_results=CompareWellResults(
            ouut_peacemann=ouut_peacemann,
            out_fcn_true=out_fcn_true,
        ),
        runtime=CompareRuntime(
            cfg=cfg, device=device, num_cores=num_cores,
            oldfolder=oldfolder, folderr=folderr,
            output_variables=output_variables,
            well_measurements=well_measurements,
        ),
        norms=CompareNorms(
            min_inn_fcn=min_inn_fcn, max_inn_fcn=max_inn_fcn,
            min_out_fcn=min_out_fcn, max_out_fcn=max_out_fcn,
            min_inn_fcn2=min_inn_fcn2, max_inn_fcn2=max_inn_fcn2,
            min_out_fcn2=min_out_fcn2, max_out_fcn2=max_out_fcn2,
            target_min=target_min, target_max=target_max,
            minK=minK, maxK=maxK,
            minT=minT, maxT=maxT,
            minP=minP, maxP=maxP,
            minQ=minQ, maxQ=maxQ,
            minQw=minQw, maxQw=maxQw,
            minQg=minQg, maxQg=maxQg,
        ),
        surrogate=CompareSurrogate(
            models=models, degg=degg, experts=experts, inn=inn,
        ),
        flow=CompareFlow(
            active_cells_ensemble=active_cells_ensemble,
            active_mask_3d=active_mask_3d,
            awater=awater, agas=agas, aoil=aoil, aqq=aqq,
            Time=Time,
        ),
    )
    os.chdir(oldfolder)
    if all_steps:
        _all_steps_html(
            to_absolute_path("../RESULTS/FORWARD_RESULTS/RESULTS/COMPARE_RESULTS"),
            perm_use, poro_use, nx, ny, nz, N_injw, N_pr, N_injg,
            injectors, producers, gas_injectors, steppi, train_steppi_indices,
            np.asarray(Time)[0, :, 0, 0, 0], logger, actnum=active_mask_3d,
        )
    os.chdir(oldfolder)
    logger.info(
        "-------------------PROGRAM EXECUTED-----------------------------------"
    )


if __name__ == "__main__":
    main()
