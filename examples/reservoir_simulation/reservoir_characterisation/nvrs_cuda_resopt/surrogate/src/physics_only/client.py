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
"""The label-free forecast inside the rest of the workflow.

With `custom.training_mode: physics`, utils/ccr_utils.py::Forward_model_ensemble hands its members to `forward` below,
so compare and history matching use the forecast from the equations in place of the networks trained on data and
their well models; well placement starts it through placement_service.py.  `custom.physics_only.forward` chooses the
trained networks with the correction ("networks") or the fast solver by itself ("solver", no training needed)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

from .run import HERE, LOSS, compile_kernels, exporter, training_mode, write_rock

_SERVICE = {}
_WANT = {"fields": True, "last": None}


@contextmanager
def rates_only(last=None):
    """forecasts inside this block return the well rates alone, up to report step `last` (None: all): what a history
    match compares with the data.  The fields are then neither kept, written nor shared between the GPUs."""
    before = dict(_WANT)
    _WANT.update(fields=False, last=last)
    try:
        yield
    finally:
        _WANT.update(before)


def enabled(cfg):
    return training_mode(cfg) == "physics"


def settings(custom):
    """the physics_only section with the paths made absolute (`custom` as a plain dictionary)"""
    g, root = dict(custom["physics_only"]), lambda p: (HERE.parent / p).resolve()  # noqa: E731
    g.update(deck_dir=str(root(custom["DECK"]).parent), deck=Path(custom["DECK"]).name, fault_file=custom["FAULT_INCLUDE"],
             work=root(g["folder"]), run_deck=root(g["run_deck"]), truth=root(g["nvrs_runs"]))
    g["forward"] = os.environ.get("NORNE_LABEL_FREE_FORWARD") or g.get("forward", "networks")
    if g["forward"] not in ("solver", "networks"):
        sys.exit(f"physics_only.forward is '{g['forward']}': choose solver or networks")
    g["network_steps"] = g.get("network_steps") or "shown"
    if g["network_steps"] not in ("shown", "all"):
        sys.exit(f"physics_only.network_steps is '{g['network_steps']}': choose shown or all")
    g["checkpoint"] = Path(g["weights"]) if g.get("weights") else g["work"] / "checkpoints" / list(g["stages"])[-1] / "last.pth"
    return g


def prepare_data(cfg, logger):
    """The files in surrogate/data that compare and history matching read and a run without labels has not made: the
    rocks, the report steps shown and the scales.  Nothing is simulated; files made for this schedule are left as they are."""
    import gzip
    import pickle

    from compare.sequential.misc_plotting_utils import read_compdats2
    from scipy.io import loadmat, savemat
    from utils.array_utils import norne_report_steps

    if str(HERE.parents[2]) not in sys.path:
        sys.path.insert(0, str(HERE.parents[2]))
    from resopt.ml.dt_predictor import schedule_steps

    from .run import ensemble
    data = HERE.parents[1] / "data"
    data.mkdir(parents=True, exist_ok=True)
    custom, deck = cfg.custom, (HERE.parent / cfg.custom.file_location).resolve()
    shape = (custom.PROPS.nx, custom.PROPS.ny, custom.PROPS.nz)
    days = np.array([s.t1 for s in schedule_steps(deck / Path(custom.DECK).name)])
    steps = norne_report_steps(int(custom.steppi), n_report=len(days), given=custom.get("report_steps"))
    if (data / "conversions.mat").is_file():
        m = loadmat(data / "conversions.mat", variable_names=["steppi_indices", "label_free"])
        there = np.ravel(m["steppi_indices"]).astype(int)
        if "label_free" in m or there[-1] == len(days):      # made here, or by a labelling of this schedule
            return
        # the tensors that come with the code stop before the last report step: not for this schedule
        aside = data / f"other_steps_{time.strftime('%Y%m%d_%H%M%S')}"
        aside.mkdir()
        for p in [*data.glob("*.mat"), *data.glob("*.pkl.gz")]:
            p.rename(aside / p.name)
        logger.info(f"the files in {data} are for report steps {there.tolist()}: moved to {aside.name}, made again")
    (perm, poro, fault), origin = ensemble({"deck_dir": deck})
    n = perm.shape[1]
    act = np.genfromtxt(deck / "actnum.out").reshape(shape, order="F").astype(np.float32)
    days10 = days[steps - 1].astype(np.float32)

    def pack(name, v):
        if not (data / name).is_file():
            with gzip.open(data / name, "wb") as fh:
                pickle.dump(v, fh)

    pack("static.pkl.gz", {"ensemble": perm.astype(np.float32), "ensemblep": poro.astype(np.float32),
                           "ensemblefault": fault.astype(np.float32)})
    pack("data_train.pkl.gz", {"Time": days10.reshape(1, -1, 1, 1, 1)})
    # inputs of the networks trained on data; the equations start from the deck's own equilibrium
    zero = np.zeros((n, 1, shape[2], *shape[:2]), np.float32)
    pack("initial_state_ref.pkl.gz", {"pini": zero, "sini": zero})
    if not (data / "exper.mat").is_file():
        savemat(data / "exper.mat", {"expert": 3})
    n_in = 4
    n_pr = len(read_compdats2(*(str((HERE.parent / custom[k]).resolve()) for k in ("COMPLETIONS_DATA", "SUMMARY_DATA")))[1])
    one = {k: (0.0, 1.0) for k in ("QW", "Qg", "Q")}          # scales of the well networks, which a label-free run has not
    mat = {"minK": 0.0, "maxK": perm.max(), "minT": days10[0], "maxT": days10[-1], "minP": 0.0,
           "maxP": float(os.environ.get("NORNE_MAXP_BAR", "600")), "steppi": len(steps), "steppi_indices": steps, "N_ens": n,
           "N_pr": n_pr, "lenwels": 3, "effective": np.broadcast_to(act, (n, 1, *shape)), "train_interest": custom.train_interest,
           **{f"min{k}": v[0] for k, v in one.items()}, **{f"max{k}": v[1] for k, v in one.items()},
           "min_inn_fcn": np.zeros(n_in * n_pr + 2), "max_inn_fcn": np.ones(n_in * n_pr + 2),
           "min_out_fcn": np.zeros(3 * n_pr), "max_out_fcn": np.ones(3 * n_pr),
           "min_inn_fcn2": np.zeros(n_in + 2), "max_inn_fcn2": np.ones(n_in + 2), "min_out_fcn2": np.zeros(3), "max_out_fcn2": np.ones(3),
           "label_free": 1, **{f"{a}{b}": c for a, c in (("mean", 0.0), ("std", 1.0)) for b in ("Pp", "Sgp", "Sop", "Swp", "X", "Y")}}
    savemat(data / "conversions.mat", mat, do_compression=True)
    logger.info(f"label-free run: {n} rocks from {origin}, fields shown at report steps {steps.tolist()} -> {data}")


def scratch():
    """memory disk where there is one: a pass of the ensemble writes and reads a few GB"""
    return tempfile.mkdtemp(prefix="label_free_", dir="/dev/shm" if os.access("/dev/shm", os.W_OK) else None)


class Service:
    """one forecast process on this GPU; its own process because it compiles kernels and keeps large buffers"""

    def __init__(self, g):
        self.g, self.tmp, self.n = g, scratch(), 0
        solver = g["forward"] == "solver"
        if not solver and not g["checkpoint"].is_file():
            sys.exit(f"no trained label-free networks in {g['checkpoint']}: run the training first, or set physics_only.forward: solver")
        g["work"].mkdir(parents=True, exist_ok=True)
        self.exe = exporter(g["work"])
        compile_kernels()
        # the modules read the wells and report days of one rock when they start
        first = next(iter(sorted((g["work"] / "rocks").glob("*/r_sched.f64"))), None)
        if first is None:
            from .run import make_rocks
            make_rocks(g, g["work"], [0])
        env = {**LOSS, "VS": 1000000, "FIX": 5, "FIT": 2, "INNER": 1, "NONET": int(solver), "NET_STEPS": g["network_steps"], "CK": g["checkpoint"],
               "EQ_WORK": g["work"], "EQ_DECK_DIR": g["deck_dir"], "EQ_TRUTH": g["truth"], "EQ_FIELD": json.dumps(g.get("field") or {}), "EQ_STEP": json.dumps(g.get("step") or {}), "NORNE_GRAD_CKPT": 1}
        e = {**os.environ, **{k: str(v) for k, v in env.items()}}
        for k in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
            e.pop(k, None)
        import torch
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:  # the card of this rank
            seen = [v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
            e["CUDA_VISIBLE_DEVICES"] = (seen or [str(i) for i in range(torch.cuda.device_count())])[torch.cuda.current_device()]
        e["PYTHONPATH"] = os.pathsep.join(q for q in (str(HERE.parents[2]), e.get("PYTHONPATH")) if q)
        self.log = open(g["work"] / "forecast_service.log", "a")
        self.p = subprocess.Popen([sys.executable, "-u", str(HERE / "forecast_service.py"), self.tmp], cwd=HERE, env=e, text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self._read()

    def _read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"the label-free forecast stopped, see {self.log.name}")
        r = json.loads(line)
        if "error" in r:
            raise RuntimeError(f"label-free forecast: {r['error']} (see {self.log.name})")
        return r

    def folders(self, perm, poro, fault, slot=0):
        """decks and connections of these rocks (columns: rocks), numbered inside the scratch folder"""
        out = [Path(self.tmp) / "rocks" / f"s{slot}" / f"r{i:04d}" for i in range(perm.shape[1])]
        lines = (Path(self.g["deck_dir"]) / self.g["fault_file"]).read_text().split("\n")
        with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as ex:
            list(ex.map(lambda i: write_rock(self.g, self.exe, out[i], perm[:, i], poro[:, i], fault[:, i], lines), range(len(out))))
        return [str(f) for f in out]

    def forecast_rocks(self, rock, keep=(), last=None):
        """`forecast` of any number of rocks (perm, poro, fault; columns: rocks) in even batches; the decks of the next
        batch are written while the GPU works on this one"""
        n = rock[0].shape[1]
        groups = np.array_split(np.arange(n), -(-n // max(1, int(self.g["forecast_batch"]))))
        parts = []
        with ThreadPoolExecutor(1) as ex:
            def write(k):
                return ex.submit(self.folders, *(r[:, groups[k]] for r in rock), slot=k % 2)
            ahead = write(0)
            for k in range(len(groups)):
                here = ahead.result()
                if k + 1 < len(groups):
                    ahead = write(k + 1)
                parts.append(self.forecast(here, keep, last))
        if len(parts) == 1:
            return parts[0]
        return {k: v if k in ("wells", "days") else np.concatenate([p[k] for p in parts]) for k, v in parts[0].items()}

    def forecast(self, folders, keep=(), last=None):
        out = f"{self.tmp}/answer.npz"
        self.p.stdin.write(json.dumps({"folders": folders, "batch": int(self.g["forecast_batch"]), "keep": [int(v) for v in keep], "last": last, "out": out}) + "\n")
        self.p.stdin.flush()
        self.seconds = self._read()["seconds"]
        with np.load(out) as z:
            r = {k: z[k] for k in z.files}
        os.remove(out)
        return r

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()
        if Path(self.tmp).name.startswith("label_free_"):  # the folder made above, nothing else
            shutil.rmtree(self.tmp, ignore_errors=True)


def service(cfg):
    if "s" not in _SERVICE:
        import atexit
        from omegaconf import OmegaConf
        custom = OmegaConf.to_container(cfg.custom, resolve=False) if not isinstance(cfg, dict) else cfg["custom"]
        _SERVICE["s"] = Service(settings(custom))
        atexit.register(_SERVICE["s"].close)
    return _SERVICE["s"]


def slow_warning(cfg, members, passes, logger):
    """before a history match: what one pass of the ensemble costs with this forecast"""
    g = service(cfg).g
    solver = g["forward"] == "solver"
    every = not solver and g["network_steps"] == "all"
    each = 0.4 if solver else 7.3 if every else 0.8     # s per rock in a full batch, RTX 6000 Ada
    logger.warning("-" * 78)
    logger.warning("  History matching with the label-free forecast" + (" MAY BE SLOW." if every else "."))
    logger.warning(f"  One pass of {members} rocks takes about {members * each / 60:.0f} min on an RTX 6000 Ada, up to "
                   f"{passes} passes: {members * each * passes / 3600:.1f} h or more.")
    logger.warning("  The networks trained on data need about 1.3 min per pass, after labelling and training.")
    if every:
        logger.warning('  physics_only.network_steps: "shown" is about ten times faster at the same accuracy.')
    logger.warning("  To shorten it, lower INVERSE_PROBLEM.Ensemble_size or iteration_count.")
    logger.warning("-" * 78)


def forward(N, x_true, steppi, producer_wells, N_pr, active_mask_3d, cfg, output_variables):
    """what Forward_model_ensemble returns, from the equations: fields (member, step, nx, ny, nz) and rates of the producers"""
    import torch.distributed as td
    ranks = td.get_world_size() if td.is_available() and td.is_initialized() else 1
    rank = td.get_rank() if ranks > 1 else 0
    s, mine = service(cfg), list(range(rank, N, ranks))
    rock = [np.asarray(x_true[k])[mine].T.astype(float) for k in ("_rock_k", "_rock_p", "_rock_f")]
    from scipy.io import loadmat
    trained = np.ravel(loadmat(HERE.parents[1] / "data/conversions.mat")["steppi_indices"]).astype(int).tolist()
    # the fields at every step for a few members, at the ten steps for an ensemble, as the other forecasts
    everything = steppi > len(trained) and N * steppi * int(np.prod(np.shape(active_mask_3d))) * 16 < 6e9
    keep = [] if not _WANT["fields"] else list(range(1, steppi + 1)) if everything else trained
    part = s.forecast_rocks(rock, keep, _WANT["last"]) if mine else None
    if ranks > 1:
        box = [None] * ranks
        td.all_gather_object(box, part)
        part = {k: v for k, v in next(b for b in box if b).items()}
        for k in [k for k in ("rates", "p", "sw", "sg") if k in part]:
            full = np.zeros((N, *part[k].shape[1:]), np.float32)
            for r, b in enumerate(box):
                if b:
                    full[r::ranks] = b[k]
            part[k] = full
    fields = {}
    if "p" in part:
        fields = {"PRESSURE": part["p"], "SWAT": part["sw"], "SGAS": part["sg"]}
        fields["SOIL"] = np.clip(1 - part["sw"] - part["sg"], 0, 1) * (part["p"] > 0)
    mask = np.asarray(active_mask_3d)[None, None, :, :, ::-1]      # actnum lists the layers from the bottom
    out = {k: v * mask for k, v in fields.items() if k in output_variables}
    if os.environ.get("NORNE_DUMP_STATES", "").strip():
        out.update({"RAW_" + k: v for k, v in fields.items()})
    wells = [str(w) for w in part["wells"]]
    at = [wells.index(w[-1]) for w in producer_wells]
    steps = np.arange(steppi) if steppi > len(trained) else np.asarray(trained) - 1
    q = part["rates"][:, :, steps][:, :, :, at]                    # member, phase, step, producer
    out["ouut_p"] = q.transpose(0, 2, 1, 3).reshape(N, len(steps), 3 * N_pr).astype(np.float64)
    out["sim"] = np.hstack([np.reshape(m, (-1, 1), "F") for m in out["ouut_p"]])
    out["well_open"] = None
    return out
