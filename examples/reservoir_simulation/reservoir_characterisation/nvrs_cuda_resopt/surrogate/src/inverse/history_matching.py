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

# ruff: noqa: RUF001, RUF002, RUF003
# Greek letters (alpha, etc.) appear in this module's docstrings and log
# messages because they refer to the alpha-REKI algorithm by its conventional
# notation; ruff's confusable-character rule is suppressed for the file.
"""

=====================================================================
                  HISTORY MATCHING (α-REKI) UTILITIES
=====================================================================

This module implements an iterative history-matching workflow based on
Adaptive Regularised Ensemble Kalman Inversion (α-REKI) for reservoir
simulation using NVIDIA PhysicsNeMo surrogates. It supports optional
parametrisation (DCT/VCAE) and spatial localisation, and logs per-iteration
cost statistics for both ensemble mean and best member.

This version is rank-aware for multi-GPU execution under torchrun:
- Forward model is sharded across ranks via Forward_model_ensemble.
- All file/IO and plotting operations are guarded with `if dist.rank == 0`.
- VCAE training (if used) runs on rank 0 only; all ranks then load weights.
- Kalman updates run on every rank deterministically (gathered inputs).

Typical Usage:
    from inverse.history_matching import run_history_matching_loop
    results = run_history_matching_loop(dist, logger, cfg, ...)

@Author : Clement Etienam
"""

# Standard Library
import gc
import os
import time


# Third-party Libraries
import numpy as np
import numpy.matlib


# PhysicsNeMo & ML Libraries
import torch
import torch.optim as optim
import torch.distributed as torchdist
from hydra.utils import to_absolute_path
import matplotlib.pyplot as plt


# Local Modules
from utils.ccr_utils import (
    Forward_model_ensemble,
)

from inverse.inversion_operation_ensemble import (
    compute_data_mismatch,
    clip_ensemble_params,
    ensemble_pytorch,
)
from inverse.inversion_operation_gather import (
    plot_rsm,
    plot_rsm_singleT,
    Add_marker2,
)

from inverse.utils.ensemble_generation import (
    NorneInitialEnsemble,
    historydata,
)

from inverse.inversion_operation_uq import (
    dct22,
    idct22,
)


from inverse.inversion_operation_misc import (
    VCAE3D,
    Train_VCAE,
    encode_values,
    decode_values,
    Localisation,
    Get_Kalman_Gain_EKI,
    Get_Kalman_Gain_ESMDA,
)


from inverse.utils.inverse_config import (
    GridConfig,
    NormBounds,
    PermBounds,
    EnsembleSetup,
    WellConfig,
    SurrogateConfig,
    InversionParams,
    TimeArrays,
    FlowArrays,
)


def _is_dist_active():
    """Return True if torch.distributed has been initialised."""
    return torchdist.is_available() and torchdist.is_initialized()


def _barrier():
    """Distributed barrier that no-ops in single-GPU mode."""
    if _is_dist_active():
        torchdist.barrier()


def compute_rowwise_scaling(True_data: np.ndarray) -> np.ndarray:
    from inverse.utils import ensemble_generation as _eg
    if _eg.noise_model() is not None:
        return _eg.noise_scaling(True_data)
    """
    Build a (Nop, 1) scaling vector that brings each value into roughly 1-digit range
    (i.e. magnitude in [1, 10)). Works in both directions:

    Examples:
        60000  → scale = 0.0001   → scaled = 6.0    [OK]
        500    → scale = 0.01     → scaled = 5.0    [OK]
        50     → scale = 0.1      → scaled = 5.0    [OK]
        5      → scale = 1.0      → scaled = 5.0    [OK]  (already 1-digit)
        0.5    → scale = 10.0     → scaled = 5.0    [OK]
        0.001  → scale = 1000.0   → scaled = 1.0    [OK]
        0.0    → scale = 1.0      → scaled = 0.0    [OK]  (guard, untouched)
    """
    Nop       = True_data.shape[0]
    scale_vec = np.ones((Nop, 1), dtype=np.float64)

    for i in range(Nop):
        val = abs(float(True_data[i, 0]))
        if val == 0.0:
            continue
        # Bring val into [1, 10): find the exponent needed
        exp             = np.floor(np.log10(val))
        scale_vec[i, 0] = 10.0 ** (-exp)

    return scale_vec  # (Nop, 1)

def get_keep_mask(data, threshold=1e-4, reshape_fortran=True):
    """Return boolean mask: True = keep (value > threshold)."""
    # floor on the true rate (user 2026-12-12): start-up / shut-in trickles below 1 sm3/day (0.0075 at
    # E-3AH step 97) are blown up x1000 by the row scaling and swamped the misfit; dropped from D for the
    # assimilation and the NVRS-CUDA checks alike. NORNE_HM_MIN_RATE=1e-4 restores the old cut-off
    import os as _os
    threshold = max(float(threshold), float(_os.environ.get("NORNE_HM_MIN_RATE", "1.0")))
    is_torch = isinstance(data, torch.Tensor)

    if is_torch:
        if reshape_fortran:
            flat = data.permute(*reversed(range(data.ndim))).contiguous().reshape(-1)
        else:
            flat = data.reshape(-1)
        return flat > threshold
    else:
        order = "F" if reshape_fortran else "C"
        return np.reshape(data, -1, order) > threshold

def run_history_matching_loop(
    dist,
    logger,
    cfg,
    device,
    oldfolder: str,
    gpu_available: bool,
    iteration_converged: float,
    iteration_count: int,
    input_variables: list,
    output_variables: list,
    ensemble,
    ensemblep,
    ensemblef,
    CDd,
    True_mat,
    perturbations,
    grid: "GridConfig",
    norm: "NormBounds",
    perm: "PermBounds",
    ens: "EnsembleSetup",
    well: "WellConfig",
    surrogate: "SurrogateConfig",
    inversion: "InversionParams",
    time_arr: "TimeArrays",
    flow: "FlowArrays",
) -> tuple:
    """Run the history-matching loop (aREKI or ES-MDA), rank-aware.

    Performs iterative history matching using either:
    - **aREKI** — Adaptive Regularised Ensemble Kalman Inversion, which
      adaptively selects an inflation scalar α at each iteration and
      terminates when Σ(1/α) ≥ 1.
    - **ES-MDA** — Ensemble Smoother with Multiple Data Assimilation, which
      runs a fixed number of iterations with constant α = Termm.

    Method is selected via ``cfg.custom.INVERSE_PROBLEM.assimilation``
    (``"aREKI"`` or ``"ESMDA"``).

    Distributed behaviour
    ---------------------
    - The forward surrogate (`Forward_model_ensemble`) shards ensemble members
      across ranks and gathers results — every rank ends up with the same data.
    - Plotting, I/O, and disk writes are guarded with ``if dist.rank == 0``.
    - VCAE model training (if `Do_param_method == 'VCAE'`) runs on rank 0 only;
      other ranks wait at a barrier and then load the trained weights.
    - The Kalman update runs on every rank because inputs are identical.

    Returns
    -------
    tuple
        ``(use_k, use_p, use_f, mean_cost, best_cost,
        ensemble_bestK, ensemble_meanK, ensemble_bestP, ensemble_meanP,
        ensemble_bestf, ensemble_meanf, iteration_count, iteration_converged,
        alpha_big, ensemble, ensemblep, ensemblef, chm, cc_ini,
        ensemble_dict, base_k, base_p, base_f)``
    """
    # --- unpack dataclasses to local names expected by the function body ---
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    steppi = grid.steppi
    steppi_indices = grid.steppi_indices
    effective = ens.effective
    Ne = ens.Ne
    N_ens = ens.N_ens
    effec = ens.effec
    active_cells_ensemble = ens.active_cells_ensemble
    active_mask_3d = ens.active_mask_3d
    target_min = norm.target_min
    target_max = norm.target_max
    minK, maxK = norm.minK, norm.maxK
    minT, maxT = norm.minT, norm.maxT
    minP, maxP = norm.minP, norm.maxP
    minQ, maxQ = norm.minQ, norm.maxQ
    minQw, maxQw = norm.minQw, norm.maxQw
    minQg, maxQg = norm.minQg, norm.maxQg
    min_inn_fcn, max_inn_fcn = norm.min_inn_fcn, norm.max_inn_fcn
    min_out_fcn, max_out_fcn = norm.min_out_fcn, norm.max_out_fcn
    min_inn_fcn2, max_inn_fcn2 = norm.min_inn_fcn2, norm.max_inn_fcn2
    min_out_fcn2, max_out_fcn2 = norm.min_out_fcn2, norm.max_out_fcn2
    High_K1, Low_K1 = perm.High_K1, perm.Low_K1
    High_P, Low_P = perm.High_P, perm.Low_P
    models = surrogate.models
    Trainmoe = surrogate.Trainmoe
    pred_type = surrogate.pred_type
    degg = surrogate.degg
    experts = surrogate.experts
    num_cores = surrogate.num_cores
    producers = well.producers
    injectors = well.injectors
    gas_injectors = well.gas_injectors
    well_names = well.well_names
    N_pr = well.N_pr
    lenwels = well.lenwels
    compdat_data = well.compdat_data
    Time = time_arr.Time
    Time_unie1 = time_arr.Time_unie1
    timestep = time_arr.timestep
    awater = flow.awater
    agas = flow.agas
    aoil = flow.aoil
    aqq = flow.aqq
    Termm = inversion.Termm
    Do_parametrisation = inversion.Do_parametrisation
    Do_param_method = inversion.Do_param_method
    do_localisation = inversion.do_localisation
    size1 = inversion.size1
    size2 = inversion.size2
    # -----------------------------------------------------------------------

# ── Ensure RESULTS/HM_RESULTS exists (rank 0 only, then barrier) ─────────
    if dist.rank == 0:
        os.makedirs(to_absolute_path("../RESULTS/HM_RESULTS"), exist_ok=True)
    #_barrier()

    # ── Helper: coerce tensor/array to numpy ─────────────────────────────────
    def _to_np(x):
        """Coerce a numpy array or torch tensor to a numpy array."""
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    # ── bookkeeping ───────────────────────────────────────────────────────────
    alpha_big, mean_cost, best_cost = [], [], []
    ensemble_bestK, ensemble_meanK = [], []
    ensemble_bestP, ensemble_meanP = [], []
    ensemble_bestf, ensemble_meanf = [], []
    ensemble_dict = {}

    # initialise base / use_* defaults so all return values are defined
    base_k = base_p = base_f = None
    use_k  = use_p  = use_f  = None

    if "PERM" in input_variables:
        ens_np  = _to_np(ensemble)
        base_k  = np.mean(ens_np, axis=1).reshape(-1, 1)
        use_k   = ens_np.copy()
    if "PORO" in input_variables:
        ensp_np = _to_np(ensemblep)
        base_p  = np.mean(ensp_np, axis=1).reshape(-1, 1)
        use_p   = ensp_np.copy()
    if "FAULT" in input_variables:
        ensf_np = _to_np(ensemblef)
        base_f  = np.mean(ensf_np, axis=1).reshape(-1, 1)
        use_f   = ensf_np.copy()

    assimilation = str(cfg.custom.INVERSE_PROBLEM.assimilation)
    # every method the HM knows: the Norne loop (aREKI, ESMDA) and the competition entrants; an unknown
    # name is an error (it used to run ES-MDA without saying so)
# _METHODS = ("aREKI", "ESMDA", "EnRML", "IES2")  # EKI, RML, EnKF removed; IES, DGN deleted 2026-12-12
    _METHODS = ("aREKI", "ESMDA", "EnRML", "IES2", "SMC", "pCN", "MCMC")  # 2026-12-17: SMC, pCN, MCMC from the prior
    if assimilation not in _METHODS:
        raise ValueError(f"INVERSE_PROBLEM.assimilation = '{assimilation}' is not known; use one of "
                         + ", ".join(_METHODS))
    # solo: one of the competition entrants alone (competition "No"): the Norne loop is skipped and
    # inverse/competition.py runs that method only; its posterior and best member move on
    solo = (assimilation not in ("aREKI", "ESMDA")
            and str(cfg.custom.INVERSE_PROBLEM.get("competition", "Yes")) != "Yes")
    if assimilation not in ("aREKI", "ESMDA") and not solo:
        assimilation = "aREKI"  # with the competition on, that method runs as an entrant anyway
    use_areki    = (assimilation == "aREKI")

    if dist.rank == 0:
        # logger.info("=" * 64)
        # logger.info("-" * 78)
        method_label = ("Adaptive Regularised Ensemble Kalman Inversion (α-REKI)"
                        if use_areki else
                        "Ensemble Smoother Multiple Data Assimilation (ES-MDA)")
        if solo:
            method_label = f"{assimilation} alone (no competition)"
        if os.environ.get("NORNE_ME_ONLY") == "1":  # model_error.sh: this pass only measures the forecast's error
            method_label = "error of the forecast against NVRS-CUDA (no matching in this pass)"
        # logger.info(f"  {method_label}")
        # logger.info("=" * 64)
        # logger.info("-" * 78)
        # the main run's method, headed like every competition entrant (double lines, uppercase)
        logger.info("")
        logger.info("\u2550" * 78)
        logger.info(f"  MAIN RUN: {method_label.upper()} NOW RUNNING")
        logger.info("\u2550" * 78)

    # ── fixed α for ES-MDA ────────────────────────────────────────────────────
    n_iterations = Termm

    # ── shared forward-model call ─────────────────────────────────────────────
    _LAST_STEP = [None]   # the last report step a label-free forecast is needed for (None: all of them)

    def _forward(ensemblepy):
        """Run the forward surrogate model on the current ensemble.

        `Forward_model_ensemble` is rank-aware: it shards work across ranks
        and gathers identical full results to every rank.

        Members are run in chunks of NORNE_HM_CHUNK (default 24): the forward builds the full
        pressure and saturation fields of every member it is given in float64, which for 110
        Norne members peaks above 50 GB of host memory. Every member is computed on its own,
        so chunking gives the same numbers. Only the well output (sim, ouut_p) is kept here.
        """
        N_all = int(next(v.shape[0] for v in ensemblepy.values() if hasattr(v, "shape")))
        from physics_only import client as label_free
        if label_free.enabled(cfg):  # batches the rocks itself, full on every GPU; only the rates are needed here
            _t0 = time.time()
            with label_free.rates_only(last=_LAST_STEP[0]):
                out = _forward_chunk(ensemblepy, N_all, Time)
            if int(os.environ.get("RANK", "0")) == 0 and os.environ.get("NORNE_HM_QUIET_FWD") != "1":
                logger.info(f"  label-free forecast: {N_all} rocks, {time.time() - _t0:.1f} s (no NVRS-CUDA)")
            return _same_on_all_ranks({"sim": out["sim"], "ouut_p": out["ouut_p"]})
        chunk = max(1, int(os.environ.get("NORNE_HM_CHUNK", "24")))
        if N_all <= chunk:
            out = _forward_chunk(ensemblepy, N_all, Time)
            # return {"sim": out["sim"], "ouut_p": out["ouut_p"]}
            return _same_on_all_ranks({"sim": out["sim"], "ouut_p": out["ouut_p"]})
        sims, outs = [], []
        _t0 = time.time()
        for lo in range(0, N_all, chunk):
            hi = min(lo + chunk, N_all)
            part = {k: (v[lo:hi] if hasattr(v, "shape") and v.shape[0] == N_all else v)
                    for k, v in ensemblepy.items()}
            T = Time[lo:hi] if getattr(Time, "shape", (0,))[0] == N_all else Time
            out = _forward_chunk(part, hi - lo, T)
            sims.append(np.asarray(_to_np(out["sim"])))
            outs.append(np.asarray(_to_np(out["ouut_p"])))
            del out, part
            gc.collect()
        if int(os.environ.get("RANK", "0")) == 0 and os.environ.get("NORNE_HM_QUIET_FWD") != "1":  # once, not per torchrun rank
            logger.info(f"  surrogate forward: {N_all} members in {N_all // chunk + (N_all % chunk > 0)} chunks, "
                        f"{time.time() - _t0:.1f} s (no NVRS-CUDA)")
        # return {"sim": np.hstack(sims), "ouut_p": np.concatenate(outs, axis=0)}
        return _same_on_all_ranks({"sim": np.hstack(sims), "ouut_p": np.concatenate(outs, axis=0)})

    def _same_on_all_ranks(res):
        """Rank 0's forward result on every rank (2026-12-15).  The states are gathered, but each rank
        computes the well rates on its own GPU; the Ada and the A6000 round differently, so the misfits
        differed in the last digits, L-BFGS's line search took a different number of steps per rank and
        the next all_gather paired a 1-member forward with a 61-member one (NCCL "message truncated").
        With rank 0's numbers everywhere every rank makes the same decisions and calls."""
        import torch.distributed as _td
        if not (_td.is_available() and _td.is_initialized()) or _td.get_world_size() == 1:
            return res
        box = [{k: np.asarray(_to_np(v)) for k, v in res.items()} if _td.get_rank() == 0 else None]
        _td.broadcast_object_list(box, src=0)
        return box[0]

    def _forward_chunk(ensemblepy, N_chunk, Time):
        return Forward_model_ensemble(
            N_chunk,
            ensemblepy,
            steppi,
            min_inn_fcn, max_inn_fcn, target_min, target_max,
            minK, maxK, minT, maxT, minP, maxP,
            models, device,
            min_out_fcn, max_out_fcn,
            Time, active_cells_ensemble,
            Trainmoe, num_cores, pred_type, oldfolder,
            degg, experts,
            min_out_fcn2, max_out_fcn2, min_inn_fcn2, max_inn_fcn2,
            producers, compdat_data, output_variables, well_names, cfg,
            N_pr, lenwels, active_mask_3d,
            awater, agas, aoil, aqq,
            nx, ny, nz,
            minQ, maxQ, minQw, maxQw, minQg, maxQg,
        )

    # ── shared parametrisation helpers (PERM/PORO only) ──────────────────────
    def _encode(ens_dict):
        """Encode ensemble to parametrised space (DCT or VCAE)."""
        out = {}
        if Do_param_method == "DCT":
            if "PERM" in input_variables:
                out["PERM"] = dct22(ens_dict["PERM"], Ne, nx, ny, nz, size1, size2)
            if "PORO" in input_variables:
                out["PORO"] = dct22(ens_dict["PORO"], Ne, nx, ny, nz, size1, size2)
        else:  # VCAE
            if "PERM" in input_variables:
                out["PERM"] = encode_values(
                    ens_dict["PERM"] / maxK, nz, nx, ny, device, model_perm)
            if "PORO" in input_variables:
                out["PORO"] = encode_values(
                    ens_dict["PORO"], nz, nx, ny, device, model_poro)
        return out

    def _decode(upd_dict):
        """Decode updated ensemble back to physical space."""
        out = {}
        if Do_param_method == "DCT":
            if "PERM" in input_variables:
                out["PERM"] = idct22(upd_dict["PERM"], Ne, nx, ny, nz, size1, size2)
            if "PORO" in input_variables:
                out["PORO"] = idct22(upd_dict["PORO"], Ne, nx, ny, nz, size1, size2)
        else:  # VCAE
            if "PERM" in input_variables:
                out["PERM"] = decode_values(
                    upd_dict["PERM"], device, nx, ny, nz, model_perm)
            if "PORO" in input_variables:
                out["PORO"] = decode_values(
                    upd_dict["PORO"], device, nx, ny, nz, model_poro)
        return out

    # ── VCAE model initialisation (once, before the loop, rank-aware) ────────
    model_perm = model_poro = None
    if Do_parametrisation != "No" and Do_param_method == "VCAE":
        latent_dim = 600
        model_perm, model_poro = _init_vcae_models(
            latent_dim, nz, nx, ny, maxK, device, cfg, logger, dist
        )

    # ── localisation matrix (built once, rank-aware) ─────────────────────────
    locmat = None

    # ─────────────────────────────────────────────────────────────────────────
    # shared single-iteration body
    # ─────────────────────────────────────────────────────────────────────────
    _PRIOR_PLOTTED = []  # the prior plots are drawn by the first loop only

    # (user 2026-12-17) aREKI with model error, the approximation-error approach as the samplers use it:
    # d - b in the update and the misfit, C = C_d + C_m in place of C_d, the data perturbations drawn
    # from C.  b and C_m from the residuals saved in RESULTS/MODEL_ERROR/model_error.npz (NVRS-CUDA minus
    # surrogate on the held-out members); competition_settings.model_error "Yes".  Tables, the competition
    # and the NVRS-CUDA checks keep the plain data.
    _ME = {}

    _BIAS = {}

    def _bias_on():
        _cs = dict(cfg.custom.INVERSE_PROBLEM.get("competition_settings", {}) or {})
        return (str(_cs.get("model_error", "Yes")).lower() in ("yes", "true", "1")
                and str(_cs.get("model_error_bias", "No")).lower() in ("yes", "true", "1")
                and os.environ.get("NORNE_ME_ONLY") != "1")   # the residuals themselves need the plain surrogate

    def _bias(True_data):
        """Mean residual (n_d,) in the units of the scaled data, zeros when the setting is off."""
        n_d = int(np.asarray(True_data).size)
        if not _bias_on():
            return np.zeros(n_d)
        if "b" not in _BIAS:
            from inverse.utils import ensemble_generation as _eg
            f_ = to_absolute_path("../RESULTS/MODEL_ERROR/model_error.npz")
            if not os.path.exists(f_):
                raise RuntimeError(f"model_error_bias is on but {f_} does not exist")
            z_ = np.load(f_)
            R = np.asarray(z_["R"], np.float64)
            if R.shape[1] != n_d:
                raise RuntimeError(f"model error: residuals have {R.shape[1]} data, this run {n_d}")
            if _eg.noise_model() is None:
                raise RuntimeError("model_error_bias needs the measurement-error weights (NORNE_HM_NOISE_REL, NORNE_HM_NOISE_FLOOR)")
            _sc = _eg._NOISE_SCALE["scale"]
            _raw = np.asarray(True_data, np.float64).ravel() / _sc
            _dec = np.asarray(_eg.decade_scaling(_raw.reshape(-1, 1)), np.float64).ravel()
            _ks = float(z_["key"][4])
            if np.isclose(_ks, (_raw * _dec).sum(), rtol=1e-5):
                R = R * (_sc / _dec)[None, :]
            elif not np.isclose(_ks, (_raw * _sc).sum(), rtol=1e-5):
                raise RuntimeError("model error: the residual file belongs to another data vector")
            _BIAS["b"], _BIAS["R"] = R.mean(0), R
            _eg._NOISE_SCALE["bias"] = _BIAS["b"]   # the final scores (ensemble_results.py) use the same correction
            if dist.rank == 0:
                logger.info(f"  surrogate correction: mean of {R.shape[0]} residuals added to the surrogate's rates, "
                            f"rms {np.sqrt(np.mean(_BIAS['b'] ** 2)):.3f} noise units; residual rms "
                            f"{np.sqrt(np.mean(R ** 2)):.3f} before, {np.sqrt(np.mean((R - R.mean(0)) ** 2)):.3f} after")
        return _BIAS["b"]

    # NORNE_HM_LOCAL=1: surrogate error that persists in time and a taper per well (inverse/local_update.py)
    _LOCAL = {}

    def _local_setup(True_data, mask):
        if os.environ.get("NORNE_HM_LOCAL", "0") != "1":
            return None
        if "u" not in _LOCAL:
            from inverse.local_update import LocalUpdate
            if not _bias_on():
                raise RuntimeError("NORNE_HM_LOCAL needs model_error and model_error_bias")
            _bias(True_data)
            idx = np.where(np.asarray(mask).ravel())[0]
            n_t = np.asarray(mask).size // (3 * N_pr)
            _cs = dict(cfg.custom.INVERSE_PROBLEM.get("competition_settings", {}) or {})
            _s = float(_cs.get("areki_model_error_scale", 1.0))
            half = float(os.environ.get("NORNE_HM_LOCAL_HALF", "10"))
            u = LocalUpdate(well=(idx // n_t) % N_pr, phase=idx // (n_t * N_pr), day=np.asarray(Time_unie1, float).ravel()[idx % n_t],
                            wells_ij=[(int(w[0]), int(w[1])) for w in producers], nx=nx, ny=ny, nz=nz, R=_BIAS["R"], half=half,
                            scale=_s, device=device, seed=int(getattr(cfg.custom, "seed", 12345)) + 17)
            _LOCAL["u"] = u
            if dist.rank == 0:
                logger.info(f"  model error: {_BIAS['R'].shape[0]} residuals, scale {_s:g}, correlated in time within a well and "
                            f"phase (e-folding {u.tau:.0f} days, last data day {float(np.max(np.asarray(Time_unie1, float).ravel()[idx % n_t])):.0f}), "
                            f"mean C_m diagonal {u.cm_mean:.3g} x the mean C_d; taper per well, half-width {half:g} cells")
        return _LOCAL["u"]

    def _me_setup(True_data):
        if "done" in _ME:
            return _ME.get("v")
        _ME["done"] = True
        _cs = dict(cfg.custom.INVERSE_PROBLEM.get("competition_settings", {}) or {})
        if str(_cs.get("model_error", "Yes")).lower() not in ("yes", "true", "1"):  # (user 2026-12-17: always C_m) was "No"
            return None
        f_ = to_absolute_path("../RESULTS/MODEL_ERROR/model_error.npz")
        n_d = int(np.asarray(True_data).size)
        if not os.path.exists(f_):
            if dist.rank == 0:
                logger.info(f"  model error: {f_} not found; aREKI runs with C_d alone")
            return None
        z_ = np.load(f_)
        R = np.asarray(z_["R"], np.float64)
        if R.shape[1] != n_d:
            if dist.rank == 0:
                logger.info(f"  model error: residuals have {R.shape[1]} data, this run {n_d}; aREKI runs with C_d alone")
            return None
        from inverse.utils import ensemble_generation as _eg
        if _eg.noise_model() is not None:
            # residuals are stored in the scaling they were made with; its data sum (key[4]) says which
            _sc = _eg._NOISE_SCALE["scale"]
            _raw = np.asarray(True_data, np.float64).ravel() / _sc
            _dec = np.asarray(_eg.decade_scaling(_raw.reshape(-1, 1)), np.float64).ravel()
            _ks = float(z_["key"][4])
            if np.isclose(_ks, (_raw * _dec).sum(), rtol=1e-5):
                R = R * (_sc / _dec)[None, :]
            elif not np.isclose(_ks, (_raw * _sc).sum(), rtol=1e-5):
                raise RuntimeError("model error: the residual file belongs to another data vector")
        lam = float(z_["lam"]) if "lam" in z_.files else 0.5
        b = R.mean(0)
        Rc = R - b
        # (user 2026-12-17) model_error_bias "No": C_m only, d not shifted by the mean residual
        _use_b = str(_cs.get("model_error_bias", "No")).lower() in ("yes", "true", "1")  # (user 2026-12-17: always C_m) was "Yes"
        if _use_b:
            b = np.zeros_like(b)   # already in the surrogate's rates (_bias): not taken off the data again
        else:
            b = np.zeros_like(b)
            if dist.rank == 0:
                logger.info("  model error in aREKI: bias not used (model_error_bias No), C = C_d + C_m only")
        var = np.var(R, axis=0, ddof=1)
        # (user 2026-12-17) model_error_scale s: C_m -> s C_m (s < 1 lets aREKI fit tighter; default 1)
        # _s = float(_cs.get("model_error_scale", 1.0))
        # (user 2026-12-17) aREKI default 0.05 C_m: it scored best of all runs (twin score 0.94 vs 0.88 for full C_m);
        # areki_model_error_scale is aREKI's own setting, model_error_scale (SMC) stays at 1
        _s = float(_cs.get("areki_model_error_scale", 0.05))
        if _s != 1.0:
            var = _s * var
            Rc = np.sqrt(_s) * Rc
            if dist.rank == 0:
                logger.info(f"  model error in aREKI: C_m scaled by {_s:g} (areki_model_error_scale)")
        cd = np.asarray(_to_np(CDd), np.float64)
        cd = np.diag(cd) if cd.ndim == 2 else cd.ravel()
        C = np.diag(cd + lam * var) + (1.0 - lam) * (Rc.T @ Rc) / max(R.shape[0] - 1, 1)
        Ct = torch.as_tensor(C, dtype=torch.float64, device=device)
        w, V = torch.linalg.eigh(Ct)
        w = torch.clamp(w, min=float(w.max()) * 1e-12)
        isq = (V * w.rsqrt()) @ V.T
        g_ = np.random.default_rng(int(getattr(cfg.custom, "seed", 12345)) + 17)
        pert = (np.asarray(perturbations, np.float64)
                + np.sqrt(1.0 - lam) * (Rc.T / np.sqrt(max(R.shape[0] - 1, 1))) @ g_.standard_normal((R.shape[0], Ne))
                + np.sqrt(lam * var)[:, None] * g_.standard_normal((n_d, Ne)))
        _ME["v"] = dict(b=torch.as_tensor(b, dtype=torch.float32, device=device),
                        C=Ct.to(torch.float32), isq=isq.to(torch.float32),
                        d=(np.asarray(True_data, np.float64).reshape(-1, 1) - b[:, None]),
                        pert=pert.astype(np.float32))
        if dist.rank == 0:
            logger.info(f"  model error in aREKI: {R.shape[0]} residuals, bias |b| / n_d {np.linalg.norm(b) / n_d:.4f}, "
                        f"mean C_m diagonal {np.mean(lam * var + (1 - lam) * np.sum(Rc ** 2, 0) / max(R.shape[0] - 1, 1)) / np.mean(cd):.3g} "
                        f"x the mean C_d; C = C_d + C_m, C^-1/2 by eigendecomposition; d - b in the update")
        return _ME["v"]

    def _run_one_iteration(iteration_count, iteration_converged,
                           ensemble, ensemblep, ensemblef,
                           tinumeanprior, tinubestprior,
                           best_cost_mean, best_cost_best,
                           cc_ini, alpha_fixed=None):
        """Execute one assimilation iteration.

        Parameters
        ----------
        alpha_fixed : float or None
            If not None, use this fixed α (ES-MDA). If None, compute
            adaptively (aREKI).
        """
        if torch.cuda.is_available():
            torch.cuda.synchronize()  
        _t_it = time.time()  # this iteration's time (forward + update), logged at its end

        nonlocal use_k, use_p, use_f, locmat

        if dist.rank == 0 and os.environ.get("NORNE_MEMTRACE") == "1":  # memory per iteration (diagnostic)
            import tracemalloc, resource
            if not tracemalloc.is_tracing():
                tracemalloc.start(8)
            _snap = tracemalloc.take_snapshot()
            logger.info(f"  [mem] RSS peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB, "
                        f"now {int(open('/proc/self/statm').read().split()[1]) * 4096 / 1e9:.1f} GB")
            if getattr(_run_one_iteration, "_snap", None) is not None:
                for st in _snap.compare_to(_run_one_iteration._snap, "traceback")[:6]:
                    logger.info(f"  [mem] +{st.size_diff / 1e6:.0f} MB  " + " <- ".join(
                        f"{fr.filename.split('/')[-1]}:{fr.lineno}" for fr in st.traceback[:6]))
            _run_one_iteration._snap = _snap
        if dist.rank == 0:
            # logger.info("*" * 64)
            logger.info("-" * 78)
            logger.info(f"  Iteration {iteration_count + 1} of {Termm}")
            # logger.info("*" * 64)
            logger.info("-" * 78)

        # ── build ensemble dict ───────────────────────────────────────────────
        ens_dict = {}
        ini_K = ini_p = ini_f = None
        if "PERM" in input_variables:
            ens_dict["PERM"] = ensemble
            ini_K = ensemble
        if "PORO" in input_variables:
            ens_dict["PORO"] = ensemblep
            ini_p = ensemblep
        if "FAULT" in input_variables:
            ens_dict["FAULT"] = ensemblef
            ini_f = ensemblef

        # ── forward model (rank-aware: shards & gathers internally) ──────────
        ensemblepy = ensemble_pytorch(
            ens_dict,
            nx, ny, nz, Ne,
            effective, oldfolder,
            target_min, target_max,
            minK, maxK, minT, maxT, minP, maxP,
            minQ, maxQ, minQw, maxQw, minQg, maxQg,
            steppi, device, steppi_indices,
            input_variables, cfg,
        )
        simout       = _forward(ensemblepy)
        predMatrix   = simout["ouut_p"]

        # ── prior plots (iteration 0, rank 0 only) ───────────────────────────
        # once per run: a competition entrant restarting from the same prior does not redraw it
        if iteration_count == 0 and dist.rank == 0 and not _PRIOR_PLOTTED:
            _PRIOR_PLOTTED.append(1)
            os.chdir(to_absolute_path("../RESULTS/HM_RESULTS"))
            plot_rsm(predMatrix[:, :, :N_pr],
                     True_mat[:, :N_pr],
                     "PRIOR_ENSEMBLE_WOPR",
                     Ne, Time_unie1, N_pr, well_names, "WOPR")
            plot_rsm(predMatrix[:, :, N_pr:2 * N_pr],
                     True_mat[:, N_pr:2 * N_pr],
                     "PRIOR_ENSEMBLE_WWPR",
                     Ne, Time_unie1, N_pr, well_names, "WWPR")
            plot_rsm(predMatrix[:, :, 2 * N_pr:3 * N_pr],
                     True_mat[:, 2 * N_pr:3 * N_pr],
                     "PRIOR_ENSEMBLE_WGPR",
                     Ne, Time_unie1, N_pr, well_names, "WGPR")
            os.chdir(oldfolder)

        _, _True_data1, True_mat_local = historydata(timestep, steppi, steppi_indices, N_pr)
        True_mat_local[True_mat_local <= 0] = 0
        if dist.rank == 0:
            os.chdir(to_absolute_path("../RESULTS/HM_RESULTS"))
            #plot_rsm_singleT(True_mat_local[:, :N_pr], Time_unie1, N_pr, well_names, "WOPR")
            #plot_rsm_singleT(True_mat_local[:, N_pr:2 * N_pr], Time_unie1, N_pr, well_names, "WWPR")
            plot_rsm_singleT(True_mat_local[:, 2 * N_pr:3 * N_pr], Time_unie1, N_pr, well_names, "WGPR")
            os.chdir(oldfolder)

        # ── assemble scaled True_data vector ──────────────────────────────────
        flat_true   = np.reshape(_True_data1, (-1, 1), "F")     # (N, 1)
        mask        = get_keep_mask(flat_true, threshold=1e-4)  # (N,) bool

        True_data   = flat_true[mask]                           # (n_kept, 1)
        scale_mat   = compute_rowwise_scaling(True_data)        # (n_kept, 1)
        True_data   = True_data * scale_mat

        assert simout["sim"].shape[0] == flat_true.shape[0], "row mismatch"
        simDatafinal = simout["sim"][mask] * scale_mat
        if _bias_on():
            simDatafinal = np.maximum(np.asarray(_to_np(simDatafinal), np.float64) + _bias(True_data).reshape(-1, 1), 0.0)
        if iteration_count == 0 and not _PRIOR_SIM:  # the prior's forward, reused by the competition
            _PRIOR_SIM.append((np.asarray(_to_np(simDatafinal), np.float64).T.copy(),
                               np.asarray(True_data, np.float64).ravel().copy()))
        # the best ensemble this loop has forwarded (lowest best-member data RMSE): the competition
        # scores a method on its best ensemble, not its last (an update can make it worse)
        try:
            _G_it = np.asarray(_to_np(simDatafinal), np.float64).T
            _d_it = np.asarray(True_data, np.float64).ravel()
            _r_it = float(np.min(np.linalg.norm(_G_it - _d_it[None, :], axis=1) / _d_it.size))
            _b_it = _BEST_IT.get(_CUR_LOOP[0])
            _h_it = (_b_it or {}).get("hist", []) + [(int(iteration_count), float(np.mean(
                np.linalg.norm(_G_it - _d_it[None, :], axis=1) / _d_it.size)), _r_it)]
            if _b_it is None or _r_it < _b_it["rmse"]:
                _BEST_IT[_CUR_LOOP[0]] = dict(
                    rmse=_r_it, it=int(iteration_count), G=_G_it.copy(), d=_d_it.copy(),
                    Z=np.hstack([_to_np(v_).T for k_, v_ in (("PERM", ensemble), ("PORO", ensemblep),
                                                             ("FAULT", ensemblef)) if k_ in input_variables]
                                ).astype(np.float64))
            _BEST_IT[_CUR_LOOP[0]]["hist"] = _h_it
        except Exception:
            pass

        # ── tensor conversions ───────────────────────────────────────────────
        Nop          = True_data.shape[0]
        True_dataa   = torch.as_tensor(True_data,    dtype=torch.float32, device=device)
        CDd_t        = torch.as_tensor(CDd,          dtype=torch.float32, device=device)
        Dd           = True_dataa.repeat(1, Ne)
        simDatafinal = torch.as_tensor(simDatafinal, dtype=torch.float32, device=device)
        _lu = _local_setup(True_data, mask)   # aREKI and ES-MDA: the same C = C_d + C_m, taper and bias
        if _lu is not None:
            CDd_t = _lu.C.to(torch.float32)
        _me = _me_setup(True_data) if _lu is None else None
        if _me is not None:
            CDd_t = _me["C"]
            Dd = Dd - _me["b"].reshape(-1, 1)

        # ── data mismatch and α ───────────────────────────────────────────────
        # the misfit of each member, 1/2 (d - g_j)^T C^-1 (d - g_j): its mean and variance over the ensemble set the step
        _e = (Dd - simDatafinal).double()
        _Ci = torch.linalg.cholesky(CDd_t.double()) if CDd_t.ndim == 2 else torch.diag(CDd_t.double().reshape(-1).sqrt())
        yyy = 0.5 * (torch.linalg.solve_triangular(_Ci, _e, upper=False) ** 2).sum(0)
        yyy = torch.nan_to_num(yyy, nan=0.0).reshape(-1, 1).float()
        alpha_star  = torch.mean(yyy)
        alpha_star2 = torch.var(yyy)
        leftt       = Nop / (2 * alpha_star)
        rightt      = torch.sqrt(torch.tensor(Nop, dtype=torch.float32, device=device)
                                 / (2 * alpha_star2))

        if alpha_fixed is None:
            # aREKI — compute adaptive α on rank 0, broadcast to all
            if dist.rank == 0:
                chok = torch.clamp(torch.max(leftt, rightt),
                                   max=1.0 - iteration_converged)
                alpha = 1.0 / chok
            else:
                chok  = torch.zeros(1, device=device)
                alpha = torch.zeros(1, device=device)
            if _is_dist_active() and torchdist.get_world_size() > 1:
                # ensure scalars are 1-element tensors and contiguous
                chok_t  = chok.reshape(1).contiguous()
                alpha_t = alpha.reshape(1).contiguous()
                torchdist.broadcast(chok_t,  src=0)
                torchdist.broadcast(alpha_t, src=0)
                chok  = chok_t.reshape(())
                alpha = alpha_t.reshape(())
            alpha_big.append(alpha.item())
        elif os.environ.get("NORNE_ESMDA_ALPHA", "geometric") == "fixed":
            # ES-MDA — fixed α, identical on every rank by construction
            alpha = torch.tensor(float(alpha_fixed), device=device)
            chok  = torch.tensor(1.0 / alpha_fixed,  device=device)
            alpha_big.append(alpha_fixed)            
        else:
            # ES-MDA, geometric α (default, 12-12): α = n at every step took near-full steps on Norne,
            # whose prior misfit is ~1e9 times the data noise, and the nonlinear surrogate overshot
            # (best member 16.6 -> 60.7).  The first α is aREKI's, from the misfit (max of the two
            # bounds, every rank computes the same from the same data); then α_k = α_1 r^k with r < 1
            # so that the sum of 1/α_k over the n steps is 1, as ES-MDA requires.  When the misfit
            # already allows α_1 <= n, α = n at every step as before.  NORNE_ESMDA_ALPHA=fixed: old rule.
            n_ = int(alpha_fixed)
            key_ = _CUR_LOOP[0]
            if iteration_count == 0 or key_ not in _ESMDA_SCHED:
                a1 = float(1.0 / torch.clamp(torch.max(leftt, rightt), min=1e-30).item())
                if not np.isfinite(a1) or a1 <= n_:
                    sched = [float(n_)] * n_
                else:
                    f_ = lambda r: sum(1.0 / (a1 * r ** i) for i in range(n_)) - 1.0  # noqa: E731
                    lo_, hi_ = 1e-12, 1.0
                    for _ in range(200):
                        mid = 0.5 * (lo_ + hi_)
                        lo_, hi_ = (mid, hi_) if f_(mid) > 0 else (lo_, mid)
                    sched = [a1 * hi_ ** i for i in range(n_)]
                _ESMDA_SCHED[key_] = sched
                if dist.rank == 0:
                    logger.info("  ES-MDA α schedule (geometric, Σ 1/α = 1): "
                                + ", ".join(f"{a_:.4g}" for a_ in sched))
            sched = _ESMDA_SCHED[key_]
            a_k = sched[min(int(iteration_count), len(sched) - 1)]
            alpha = torch.tensor(float(a_k), device=device)
            chok  = torch.tensor(1.0 / a_k, device=device)
            alpha_big.append(a_k)
                                   

        if dist.rank == 0:
            logger.info(f"  α = {float(alpha):.4f}   iteration_converged = {float(iteration_converged):.4f}   "
                        f"misfit per datum {2.0 * float(alpha_star) / Nop:.2f} (1 = within the allowed error)")

        overall = {}
        if Do_parametrisation == "No":
            if "PERM" in input_variables:
                overall["PERM"] = torch.as_tensor(_to_np(ens_dict["PERM"]),
                                                  dtype=torch.float32, device=device)
            if "PORO" in input_variables:
                overall["PORO"] = torch.as_tensor(_to_np(ens_dict["PORO"]),
                                                  dtype=torch.float32, device=device)
            if "FAULT" in input_variables:
                overall["FAULT"] = torch.as_tensor(_to_np(ens_dict["FAULT"]),
                                                   dtype=torch.float32, device=device)
        else:
            encoded = _encode(ens_dict)
            for k, v in encoded.items():
                overall[k] = torch.as_tensor(_to_np(v), dtype=torch.float32, device=device)

            if "FAULT" in input_variables:
                overall["FAULT"] = torch.as_tensor(_to_np(ens_dict["FAULT"]),
                                                   dtype=torch.float32, device=device)

        # ── localisation (built once on rank 0, broadcast to all) ────────────
        if Do_parametrisation == "No" and do_localisation == "Yes" and locmat is None:
            locmat_np = _build_localisation_rank_aware(
                nx, ny, nz, Ne,
                gas_injectors, producers, injectors,
                effec, dist, oldfolder, device,
            )
            locmat = torch.as_tensor(locmat_np, dtype=torch.float32, device=device)

        if os.environ.get("NORNE_DUMP_PRIOR") and iteration_count == 0:   # the prior, its plain surrogate rates and the taper
            if dist.rank == 0:
                np.savez(os.environ["NORNE_DUMP_PRIOR"], sim=np.asarray(_to_np(simout["sim"]), np.float32), Z=_comp_prior.astype(np.float32),
                         layout=np.array([n_ for _, n_ in _comp_layout]), loc=np.asarray(_to_np(locmat), np.float32)[:, 0],
                         flat_true=np.asarray(flat_true, np.float64).ravel(), mask=np.asarray(mask).ravel())
                logger.info("  prior dumped, stopping here (NORNE_DUMP_PRIOR)")
            _barrier()
            raise SystemExit(0)
        # ── Kalman update (runs on every rank deterministically) ─────────────
        kalman_fn = (Get_Kalman_Gain_EKI if alpha_fixed is None
                     else Get_Kalman_Gain_ESMDA)
        Youtt = {}
        if _lu is not None:
            Youtt = _lu.update(overall, simDatafinal, True_dataa, float(alpha), [k for k in overall if k in ("PERM", "PORO")])
        for key, Y in ({} if _lu is not None else overall).items():
            if dist.rank == 0:
                logger.debug(f"  Processing key: {key}")
            # upd = kalman_fn(Y, simDatafinal, CDd_t, alpha,
            #                 device, perturbations, True_data, Ne, dist)
            upd = (kalman_fn(Y, simDatafinal, CDd_t, alpha, device, perturbations, True_data, Ne, dist)
                   if _me is None else
                   kalman_fn(Y, simDatafinal, CDd_t, alpha, device, _me["pert"], _me["d"], Ne, dist,
                             **({"inv_sqrt": _me["isq"]} if alpha_fixed is None else {})))
            if (
                Do_parametrisation == "No"
                and do_localisation == "Yes"
                and key in ("PERM", "PORO")
            ):
                upd = upd * locmat
            Youtt[key] = Y + upd

        updated = {k: _to_np(v) for k, v in Youtt.items()}

        # ── RMSE tracking ─────────────────────────────────────────────────────
        simmean    = torch.mean(simDatafinal, dim=1, keepdim=True)
        tinuke     = (torch.sqrt(torch.sum((simmean - True_dataa) ** 2))
                      / Nop).detach().cpu().numpy()
                      
        _aa, _bb, cc = compute_data_mismatch(simDatafinal, True_dataa)
        muv = torch.argmin(cc)
        muv_idx = int(muv.item())
        
        tinukebest = (torch.sqrt(torch.sum((simDatafinal[:, muv_idx:muv_idx+1] - True_dataa) ** 2))
                      / Nop).detach().cpu().numpy()

        if iteration_count == 0:
            cc_ini         = cc
            tinumeanprior  = tinuke
            tinubestprior  = tinukebest
            best_cost_mean = tinuke
            best_cost_best = tinukebest
            _prev_mean, _prev_best = None, None
            # if dist.rank == 0:
            #     logger.info(f"  Initial RMSE mean = {tinuke}   best = {tinukebest}")
        else:
            # _log_rmse_change(tinuke, tinukebest, tinumeanprior, tinubestprior, dist, logger)
            _prev_mean, _prev_best = tinumeanprior, tinubestprior
            tinumeanprior = tinuke
            tinubestprior = tinukebest

        # ── save best ─────────────────────────────────────────────────────────
        # use_k/use_p/use_f are kept as numpy for downstream consumers
        if best_cost_mean > tinuke:
            if dist.rank == 0:
                # logger.info("  [OK] Ensemble saved (improved)")
                # logger.info(f"  Current best mean cost = {best_cost_mean}")
                # logger.info(f"  Current iteration mean cost = {tinuke}")
                # logger.info(f"  Current best MAP cost = {best_cost_best}")
                # logger.info(f"  Current iteration MAP cost = {tinukebest}")
                _rmse_table(logger, _prev_mean, _prev_best, tinuke, tinukebest,
                            min(float(best_cost_mean), float(tinuke)), min(float(best_cost_best), float(tinukebest)),
                            saved=True)
            best_cost_mean = tinuke
            # best_cost_best = tinukebest
            best_cost_best = min(float(best_cost_best), float(tinukebest))  # running best member, carried forward
            if "PERM" in input_variables:
                use_k = _to_np(ensemble)
            if "PORO" in input_variables:
                use_p = _to_np(ensemblep)
            if "FAULT" in input_variables:
                use_f = _to_np(ensemblef)
        else:
            if dist.rank == 0:
                # logger.info("  [FAIL] Ensemble NOT saved (no improvement)")
                # logger.info(f"  Current best mean cost = {best_cost_mean}")
                # logger.info(f"  Current iteration mean cost = {tinuke}")
                # logger.info(f"  Current best MAP cost = {best_cost_best}")
                # logger.info(f"  Current iteration MAP cost = {tinukebest}")
                _rmse_table(logger, _prev_mean, _prev_best, tinuke, tinukebest,
                            float(best_cost_mean), min(float(best_cost_best), float(tinukebest)), saved=False)
            best_cost_best = min(float(best_cost_best), float(tinukebest))  # running best member, carried forward
            # the mean did not improve: keep the saved (best-mean) ensemble; only the prior seeds it
            # (before 2026-12-12 it was overwritten with this iteration's ensemble every time)
            if iteration_count == 0:
                if "PERM" in input_variables:
                    use_k = _to_np(ini_K)
                if "PORO" in input_variables:
                    use_p = _to_np(ini_p)
                if "FAULT" in input_variables:
                    use_f = _to_np(ini_f)

        mean_cost.append(tinuke)
        best_cost.append(tinukebest)

        # Coerce ini_* to numpy once for the bookkeeping; used multiple times below.
        if "PERM" in input_variables:
            ini_K_np = _to_np(ini_K)
            ensemble_bestK.append(ini_K_np[:, muv_idx].reshape(-1, 1))
            ensemble_meanK.append(np.reshape(np.mean(ini_K_np, axis=1), (-1, 1), "F"))
        if "PORO" in input_variables:
            ini_p_np = _to_np(ini_p)
            ensemble_bestP.append(ini_p_np[:, muv_idx].reshape(-1, 1))
            ensemble_meanP.append(np.reshape(np.mean(ini_p_np, axis=1), (-1, 1), "F"))
        if "FAULT" in input_variables:
            ini_f_np = _to_np(ini_f)
            ensemble_bestf.append(ini_f_np[:, muv_idx].reshape(-1, 1))
            ensemble_meanf.append(np.reshape(np.mean(ini_f_np, axis=1), (-1, 1), "F"))

        # ── decode & honour bounds ────────────────────────────────────────────
        if Do_parametrisation == "No":
            if "PERM" in input_variables:
                ensemble = updated["PERM"]
            if "PORO" in input_variables:
                ensemblep = updated["PORO"]
        else:
            decoded = _decode(updated)
            if "PERM" in input_variables:
                ensemble = decoded["PERM"]
            if "PORO" in input_variables:
                ensemblep = decoded["PORO"]
        if "FAULT" in input_variables:
            ensemblef = updated["FAULT"]

        outt = clip_ensemble_params(
            {"PERM": ensemble, "PORO": ensemblep},
            nx, ny, nz, N_ens, High_K1, Low_K1, High_P, Low_P, effec,
        )
        ensemble  = outt["PERM"]
        ensemblep = outt["PORO"]
        from inverse.utils.ensemble_generation import FAULT_RANGE as _FR   # the prior's own range
        if "FAULT" in input_variables:
            if isinstance(ensemblef, torch.Tensor):
                ensemblef = torch.clamp(ensemblef, min=_FR[0], max=_FR[1])
            else:
                ensemblef = np.clip(ensemblef, *_FR)

        if dist.rank == 0:
            logger.info(f"  iteration time: {time.time() - _t_it:.0f} s (surrogate forward + update)")
        return dict(
            ensemble=ensemble, ensemblep=ensemblep, ensemblef=ensemblef,
            tinumeanprior=tinumeanprior, tinubestprior=tinubestprior,
            best_cost_mean=best_cost_mean, best_cost_best=best_cost_best,
            cc_ini=cc_ini, chok=chok, muv=muv,
        )

    # ── the prior, kept for the history-matching competition (inverse/competition.py) ──
    _comp_layout = [(k_, int(_to_np(v_).shape[0])) for k_, v_ in
                    (("PERM", ensemble), ("PORO", ensemblep), ("FAULT", ensemblef)) if k_ in input_variables]
    _comp_prior = np.hstack([_to_np(v_).T for k_, v_ in
                             (("PERM", ensemble), ("PORO", ensemblep), ("FAULT", ensemblef))
                             if k_ in input_variables]).astype(np.float64)
    _comp_prior_parts = {k_: _to_np(v_).copy() for k_, v_ in
                         (("PERM", ensemble), ("PORO", ensemblep), ("FAULT", ensemblef)) if k_ in input_variables}

    # ── run the loop (unchanged) ──────────────────────────────────────────────
    tinumeanprior = tinubestprior = best_cost_mean = best_cost_best = None
    cc_ini = None
    _PRIOR_SIM = []    # (prior forward (N, n_d), its data) from the main loop's first iteration
    _PRIOR_RMSE = []   # (2026-12-17) per-member prior RMSE from the competition, when the main loop did not run
    _BEST_IT = {}      # per Norne loop ("main", "aREKI", "ESMDA"): its best forwarded ensemble so far
    _CUR_LOOP = ["main"]
    _ESMDA_SCHED = {}  # per loop: ES-MDA's geometric α schedule, set at its first iteration
    _comp_out = None   # the competition's (champion, champion method's posterior, summary)
    _champ_idx = None  # index of the champion's entry in the best / mean lists (chm)

    _t_main = time.time()  # the main loop's total time, logged at its end as the competition logs its entrants
    if solo:
        pass  # the method runs in inverse/competition.py below, alone
    elif use_areki:
        # ─── aREKI: adaptive α, terminates when Σ(1/α) ≥ 1 ───────────────────
        while iteration_converged < 1.0:
            state = _run_one_iteration(
                iteration_count, iteration_converged,
                ensemble, ensemblep, ensemblef,
                tinumeanprior, tinubestprior,
                best_cost_mean, best_cost_best,
                cc_ini, alpha_fixed=None,
            )
            ensemble       = state["ensemble"]
            ensemblep      = state["ensemblep"]
            ensemblef      = state["ensemblef"]
            tinumeanprior  = state["tinumeanprior"]
            tinubestprior  = state["tinubestprior"]
            best_cost_mean = state["best_cost_mean"]
            best_cost_best = state["best_cost_best"]
            cc_ini         = state["cc_ini"]
            chok           = state["chok"]

            iteration_converged += chok.item() if torch.is_tensor(chok) else float(chok)
            iteration_count     += 1

            if iteration_converged >= 1.0:
                if dist.rank == 0:
                    logger.info("  [OK] Converged (Σ1/α ≥ 1)")
                break
            if iteration_count >= Termm:
                if dist.rank == 0:
                    logger.info("  WARNING: Max iterations reached without convergence")
                break
    else:
        # ─── ES-MDA: fixed α = n_iterations, runs all iterations ─────────────
        for iteration_count in range(n_iterations):
            state = _run_one_iteration(
                iteration_count, iteration_converged,
                ensemble, ensemblep, ensemblef,
                tinumeanprior, tinubestprior,
                best_cost_mean, best_cost_best,
                cc_ini, alpha_fixed=n_iterations,
            )
            ensemble       = state["ensemble"]
            ensemblep      = state["ensemblep"]
            ensemblef      = state["ensemblef"]
            tinumeanprior  = state["tinumeanprior"]
            tinubestprior  = state["tinubestprior"]
            best_cost_mean = state["best_cost_mean"]
            best_cost_best = state["best_cost_best"]
            cc_ini         = state["cc_ini"]

            iteration_converged += 1.0 / n_iterations

        iteration_count = n_iterations

        if dist.rank == 0:
            logger.info("  [OK] ES-MDA: all iterations complete")
    _main_s = time.time() - _t_main
    if not solo and dist.rank == 0:
        logger.info(f"  {'aREKI' if use_areki else 'ES-MDA'} total: {iteration_count} iterations, "
                    f"{_main_s:.0f} s (surrogate forwards + updates)")

    # ── history-matching competition: aREKI against EKI, EnRML, IES2 from the
    # same prior; the best of the best refined by pCN-MCMC, SMC and L-BFGS; the champion goes to
    # well placement (custom.INVERSE_PROBLEM.competition: Yes by default)
    if str(cfg.custom.INVERSE_PROBLEM.get("competition", "Yes")) == "Yes" or solo:
        from inverse.competition import run_competition
        _, _td, _ = historydata(timestep, steppi, steppi_indices, N_pr)
        _td = np.asarray(_td)
        _flat = np.reshape(_td, (-1, 1), "F")
        _mask = get_keep_mask(_flat, threshold=1e-4)
        _d = _flat[_mask]
        _scale = compute_rowwise_scaling(_d)
        _d = (_d * _scale).ravel()
        _t_idx = (np.arange(_flat.shape[0]) % steppi)[_mask]  # (steppi, 3 N_pr) in F order: step = index % steppi

        def _comp_forward(Z):
            """(P, n_m) rock vectors -> (P, n_d) scaled predictions, in batches of Ne as aREKI runs."""
            Z = np.atleast_2d(Z)
            outs = []
            for s0 in range(0, len(Z), Ne):
                Zc = Z[s0:s0 + Ne]
                P = len(Zc)
                # if P < Ne:  # pad to the ensemble size the forward is used with
                #     Zc = np.vstack([Zc, np.repeat(Zc[-1:], Ne - P, 0)])
                # no padding (2026-12-12): the forward runs any number of members in chunks of
                # NORNE_HM_CHUNK, so an L-BFGS batch of 2k+1 = 61 costs ~61/200 of an ensemble forward;
                # NORNE_HM_PAD=1 pads to Ne as before
                _pad = os.environ.get("NORNE_HM_PAD", "0") == "1"
                if _pad and P < Ne:
                    Zc = np.vstack([Zc, np.repeat(Zc[-1:], Ne - P, 0)])
                _Nr = len(Zc)
                dct, o = {}, 0
                for k_, n_ in _comp_layout:
                    dct[k_] = Zc[:, o:o + n_].T.astype(np.float32)
                    o += n_
                epy = ensemble_pytorch(
                    dct, nx, ny, nz, _Nr, effective, oldfolder,
                    target_min, target_max, minK, maxK, minT, maxT, minP, maxP,
                    minQ, maxQ, minQw, maxQw, minQg, maxQg,
                    steppi, device, steppi_indices, input_variables, cfg,
                )
                _LAST_STEP[0] = int(_t_idx.max()) + 1   # the steps after the last datum are masked out below
                try:
                    so = _forward(epy)
                finally:
                    _LAST_STEP[0] = None
                _g = (np.asarray(_to_np(so["sim"]))[_mask] * _scale).T[:P]
                if _bias_on():
                    _g = np.maximum(_g + _bias(_d)[None, :], 0.0)
                outs.append(_g)
            return np.vstack(outs)

        from inverse.utils.ensemble_generation import FAULT_RANGE as _fr
        _lo = np.concatenate([np.full(n_, {"PERM": float(np.min(Low_K1)), "PORO": float(np.min(Low_P)),
                                           "FAULT": _fr[0]}[k_]) for k_, n_ in _comp_layout])
        _hi = np.concatenate([np.full(n_, {"PERM": float(np.max(High_K1)), "PORO": float(np.max(High_P)),
                                           "FAULT": _fr[1]}[k_]) for k_, n_ in _comp_layout])
        _post = np.hstack([_to_np(v_).T for k_, v_ in
                           (("PERM", ensemble), ("PORO", ensemblep), ("FAULT", ensemblef))
                           if k_ in input_variables]).astype(np.float64)
        def _nvrs_deck(z, tag):
            """The folder with the deck of rock vector z, ready to run."""
            import shutil
            from compare.sequential.misc_gather_utils import copy_files, save_files
            folder = to_absolute_path("../RESULTS/HM_RESULTS/COMPETITION/NVRS/" + tag.replace(" ", "_"))
            if os.path.isdir(folder):
                shutil.rmtree(folder)
            os.makedirs(folder)
            parts, o = {}, 0
            for k_, n_ in _comp_layout:
                parts[k_] = np.asarray(z[o:o + n_], float).reshape(-1, 1)
                o += n_
            kk = parts["PERM"] * (float(np.asarray(maxK).ravel()[0]) if parts["PERM"].max() <= 1.0 + 1e-6 else 1.0)  # deck in mD
            here = os.getcwd()
            copy_files(cfg.custom.file_location, folder)
            save_files(kk.astype(np.float32), parts["PORO"].astype(np.float32), parts["FAULT"].astype(np.float32),
                       folder, here, cfg.custom.FAULT_INCLUDE, cfg.custom.PERMX_INCLUDE, cfg.custom.PORO_INCLUDE)
            os.chdir(here)
            return folder

        def _nvrs_data(folder):
            """The assimilated data (WOPR | WWPR | WGPR as the surrogate's sim) of a finished run, masked and scaled."""
            from utils.ecl_binary import EclBinaryParser
            from utils.array_utils import find_first_numeric_row
            here = os.getcwd()
            deck = os.path.basename(cfg.custom.DECK)
            os.chdir(folder)
            try:
                vec = EclBinaryParser(os.path.splitext(deck)[0]).read_vectors()
                arr = []
                for q_ in ("WOPR", "WWPR", "WGPR"):
                    v = vec[q_][list(well_names)]
                    r0 = find_first_numeric_row(v)
                    arr.append(v.iloc[r0:].to_numpy(copy=True).astype(float)[np.asarray(steppi_indices) - 1, :])
                arr = np.hstack(arr)  # (steppi, 3 N_pr)
            finally:
                os.chdir(here)
            arr[arr <= 0] = 0
            return (np.reshape(arr, (-1, 1), "F")[_mask] * _scale).ravel()

        def _nvrs_many(zs, tags):
            """NVRS-CUDA runs side by side, NVRS_CHECK_PER_GPU on each GPU of NVRS_CHECK_GPUS (model_error.sh sets
            them; one at a time without), in rounds: yields (data, seconds of its round) in the order of zs."""
            import shlex
            import subprocess
            gpus = [g for g in os.environ.get("NVRS_CHECK_GPUS", "").split(",") if g.strip()] or [os.environ.get("NVRS_GPU", "1")]
            seats = [g for _ in range(max(1, int(os.environ.get("NVRS_CHECK_PER_GPU", "1")))) for g in gpus]
            deck = os.path.basename(cfg.custom.DECK)
            for lo in range(0, len(zs), len(seats)):
                t1 = time.time()
                part = [_nvrs_deck(z, t) for z, t in zip(zs[lo:lo + len(seats)], tags[lo:lo + len(seats)])]
                logger.info(f"  NVRS-CUDA: {len(part)} runs side by side on GPU {', '.join(dict.fromkeys(seats[:len(part)]))}")
                runs = [subprocess.Popen(shlex.split(f"bash {to_absolute_path('../scripts/run_nvrs.sh')} {deck} {g}"), cwd=f,
                                         env={**os.environ, "NVRS_PROGRESS": "0"}) for f, g in zip(part, seats)]
                for r in runs:
                    r.wait()
                secs = time.time() - t1
                for f in part:
                    yield _nvrs_data(f), secs

        def _comp_nvrs(z, tag):
            """ONE NVRS-CUDA run of rock vector z -> the assimilated data.  Used at most 10 times (inverse/competition.py)."""
            from compare.sequential.misc_gather_utils import Run_simulator
            folder = _nvrs_deck(z, tag)
            here = os.getcwd()
            deck = os.path.basename(cfg.custom.DECK)
            # NVRS_PROGRESS: run_nvrs.sh prints the latest report step every 30 s, so the HM log shows the
            # check moving (NORNE_NVRS_PROGRESS=0 keeps it quiet)
            os.environ["NVRS_PROGRESS"] = os.environ.get("NORNE_NVRS_PROGRESS", "30")
            logger.info(f"  NVRS-CUDA check [{tag}] started: 247 report steps, progress every "
                        f"{os.environ['NVRS_PROGRESS']} s")
            try:
                Run_simulator(folder, here,
                              f"bash {to_absolute_path('../scripts/run_nvrs.sh')} {deck} {os.environ.get('NVRS_GPU', '1')}")
            finally:
                os.environ.pop("NVRS_PROGRESS", None)
            return _nvrs_data(folder)
        _comp_nvrs.many = _nvrs_many

        def _me_pairs():
            """(user 2026-12-17) held-out members with an NVRS-CUDA run already on disk (the out-of-time
            test's True_Flow folders, members 100-109, never in a gradient step): their rock vector in the
            competition layout and their NVRS-CUDA data, masked and scaled as _comp_nvrs gives it.  Used by
            the samplers' model error (inverse/competition.py)."""
            import glob
            from inverse.inversion_operation_misc import read_until_line as _rul2
            from utils.ecl_binary import EclBinaryParser
            from utils.array_utils import find_first_numeric_row
            pat = os.environ.get("NORNE_ME_HELDOUT", to_absolute_path("../RESULTS/OOT/oot_d*_m1[0-9][0-9]/allsteps/RESULTS/True_Flow"))
            seen, Z, G, who = set(), [], [], []
            _pk = dict(_comp_layout)
            _o, _sl = 0, {}
            for k_, n_ in _comp_layout:
                _sl[k_] = slice(_o, _o + n_); _o += n_
            _perm_frac = float(np.max(np.atleast_2d(_comp_prior)[:, _sl["PERM"]])) <= 1.0 + 1e-6 if "PERM" in _sl else False
            deck = os.path.splitext(os.path.basename(cfg.custom.DECK))[0]
            here = os.getcwd()
            for f in sorted(glob.glob(pat)):
                mem = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f)))).split("_m")[-1].split("_")[0]
                if os.path.basename(f).startswith("Realisation"):   # a held-out rock of the labelling, runs/norne_wf/val_runs
                    mem = os.path.basename(f)[len("Realisation"):]
                if mem in seen or not os.path.exists(os.path.join(f, deck + ".UNSMRY")):
                    continue
                try:
                    parts = {}
                    if "PERM" in _sl:
                        k_ = np.asarray(_rul2(os.path.join(f, "permx.dat")), float).ravel()
                        parts["PERM"] = k_ / float(np.asarray(maxK).ravel()[0]) if _perm_frac else k_
                    if "PORO" in _sl:
                        parts["PORO"] = np.asarray(_rul2(os.path.join(f, "porosity.dat")), float).ravel()
                    if "FAULT" in _sl:
                        vals = []
                        for ln in open(os.path.join(f, "multflt.dat")):
                            t_ = ln.replace("/", " ").split()
                            if len(t_) >= 2:
                                try:
                                    vals.append(float(t_[1]))
                                except ValueError:
                                    pass
                        parts["FAULT"] = np.asarray(vals, float)
                    if any(parts[k_].size != _pk[k_] for k_ in parts):
                        logger.info(f"  model error: held-out member {mem} skipped (rock sizes "
                                    f"{ {k_: parts[k_].size for k_ in parts} } vs {_pk})")
                        continue
                    os.chdir(f)
                    try:
                        vec = EclBinaryParser(deck).read_vectors()
                        arr = []
                        for q_ in ("WOPR", "WWPR", "WGPR"):
                            v = vec[q_][list(well_names)]
                            r0 = find_first_numeric_row(v)
                            arr.append(v.iloc[r0:].to_numpy(copy=True).astype(float)[np.asarray(steppi_indices) - 1, :])
                        arr = np.hstack(arr)
                    finally:
                        os.chdir(here)
                    arr[arr <= 0] = 0
                    Z.append(np.concatenate([parts[k_] for k_, _ in _comp_layout]))
                    G.append((np.reshape(arr, (-1, 1), "F")[_mask] * _scale).ravel())
                    who.append(int(mem)); seen.add(mem)
                except Exception as _ex:
                    logger.info(f"  model error: held-out member {mem} not read ({type(_ex).__name__}: {_ex})")
            return (np.asarray(Z, float), np.asarray(G, float), who) if Z else None

        def _norne_method(areki_mode):
            """aREKI or ES-MDA from the prior, exactly as the loop above runs it (same update, data,
            scaling, Cd, perturbations, localisation); the loop's own state is put back after."""
            nonlocal use_k, use_p, use_f
            _CUR_LOOP[0] = "aREKI" if areki_mode else "ESMDA"
            keep = (use_k, use_p, use_f, len(alpha_big))
            _lists = (mean_cost, best_cost, ensemble_bestK, ensemble_meanK, ensemble_bestP, ensemble_meanP,
                      ensemble_bestf, ensemble_meanf)
            _lens = [len(l_) for l_ in _lists]
            ek = _comp_prior_parts.get("PERM", ensemble)
            ep = _comp_prior_parts.get("PORO", ensemblep)
            ef = _comp_prior_parts.get("FAULT", ensemblef)
            ek, ep, ef = (np.array(x_, copy=True) if isinstance(x_, np.ndarray) else x_ for x_ in (ek, ep, ef))
            st = dict(tinumeanprior=None, tinubestprior=None, best_cost_mean=None, best_cost_best=None, cc_ini=None)
            conv, it = 0.0, 0
            _t_nm = time.time()
            while True:
                if areki_mode and (conv >= 1.0 or it >= Termm):
                    break
                if not areki_mode and it >= n_iterations:
                    break
                r_ = _run_one_iteration(it, conv, ek, ep, ef, st["tinumeanprior"], st["tinubestprior"],
                                        st["best_cost_mean"], st["best_cost_best"], st["cc_ini"],
                                        alpha_fixed=None if areki_mode else n_iterations)
                ek, ep, ef = r_["ensemble"], r_["ensemblep"], r_["ensemblef"]
                for k_ in st:
                    st[k_] = r_[k_]
                conv += (r_["chok"].item() if torch.is_tensor(r_["chok"]) else float(r_["chok"])) if areki_mode \
                    else 1.0 / n_iterations
                it += 1
            if dist.rank == 0:
                logger.info(f"  {'aREKI' if areki_mode else 'ES-MDA'} total: {it} iterations, "
                            f"{time.time() - _t_nm:.0f} s (surrogate forwards + updates)")
            use_k, use_p, use_f = keep[:3]
            del alpha_big[keep[3]:]
            for l_, n_ in zip(_lists, _lens):  # the main run's cost history and best/mean models stay its own
                del l_[n_:]
            return np.hstack([_to_np(v_).T for k_, v_ in (("PERM", ek), ("PORO", ep), ("FAULT", ef))
                              if k_ in input_variables]).astype(np.float64)

        def _final_check(key, label, Zp):
            """The ensemble after the loop's last update has not been forwarded yet: one more forward
            now, then a table of every iteration against it (data RMSE), the best marked.  The best
            of them is the loop's posterior in the competition (its forward reused there)."""
            Zp = np.asarray(Zp, np.float64)
            Gp = _comp_forward(Zp)
            b_ = _BEST_IT.get(key)
            if b_ is None:
                return
            Rp = np.linalg.norm(Gp - b_["d"][None, :], axis=1) / b_["d"].size
            b_["hist"] = list(b_.get("hist", [])) + [("after last update", float(Rp.mean()), float(Rp.min()))]
            b_["finalZ"], b_["finalG"] = Zp, Gp
            if float(Rp.min()) < b_["rmse"]:
                b_.update(rmse=float(Rp.min()), Z=Zp, G=Gp)
            if dist.rank == 0:
                rows = b_["hist"]
                ib = int(np.argmin([r_[2] for r_ in rows]))
                logger.info("")
                logger.info(f"  {label}: one more forward, the ensemble after the last update, against every "
                            "iteration (data RMSE)")
                rule = "  " + "-" * 62
                logger.info(rule)
                logger.info(f"  | {'ensemble':<20s} | {'mean of all':>12s} | {'best member':>12s} | {'':<6s} |")
                logger.info(rule)
                for i_, (lab, mm, bb) in enumerate(rows):
                    lab = lab if isinstance(lab, str) else ("start (prior)" if lab == 0 else f"after update {lab}")
                    logger.info(f"  | {lab:<20s} | {mm:12.4f} | {bb:12.4f} | {'BEST' if i_ == ib else '':<6s} |")
                logger.info(rule)
                logger.info(f"  {label} enters the competition with its BEST ensemble")
            b_["printed"] = True

        if not solo:
            _final_check("main", "aREKI" if use_areki else "ES-MDA", _post)
        _norne_post = {("aREKI" if use_areki else "ESMDA"): _post}
        if solo:
            _norne_post = {}
        # competition_settings.entrants: the methods that run (default all); e.g. "aREKI" alone, then
        # its best member goes to the NVRS-CUDA check and L-BFGS as in the full competition
        _ents = str((cfg.custom.INVERSE_PROBLEM.get("competition_settings", {}) or {}).get("entrants", "aREKI"))
        _ents = None if _ents.strip().lower() == "all" else [e.strip() for e in _ents.replace(";", ",").split(",") if e.strip()]
        _other = "ESMDA" if use_areki else "aREKI"
        if dist.rank == 0 and not solo and (_ents is None or _other in _ents):
            # logger.info("  competition: ES-MDA from the same prior, as the Norne loop runs it"
            #             if use_areki else "  competition: aREKI from the same prior, as the Norne loop runs it")
            from utils.log_tidy import kv_table as _kv
            _nm = ("ES-MDA (Ensemble Smoother with Multiple Data Assimilation)" if use_areki
                   else "α-REKI (Adaptive Regularised Ensemble Kalman Inversion)")
            _kv(logger, "Competition entrant: " + _nm.split(" (")[0] + " now running", [
                ("Method", _nm), ("Starts from", "the same prior as the main run"),
                ("Loop", "the Norne loop (same localisation, data and forward)"),
                ("Forward", "surrogate only (no NVRS-CUDA)")], strong=True)
        if not solo and (_ents is None or ("ESMDA" if use_areki else "aREKI") in _ents):
            _norne_post["ESMDA" if use_areki else "aREKI"] = _norne_method(not use_areki)
        if not solo and ("ESMDA" if use_areki else "aREKI") in _norne_post:
            _final_check("ESMDA" if use_areki else "aREKI", "ES-MDA" if use_areki else "aREKI",
                         _norne_post["ESMDA" if use_areki else "aREKI"])
        if dist.rank == 0 and (_ents is None or len(_ents) > 1):  # the other entrants' set-up: its own section
            logger.info("")
            logger.info("\u2550" * 78)
            logger.info("  COMPETITION: SETTING UP THE OTHER ENTRANTS (same prior, data and forward)")
            logger.info("\u2550" * 78)
        _cd = np.asarray(_to_np(CDd), float)
        _cd = np.diag(_cd) if _cd.ndim == 2 else _cd.ravel()
        # the same localisation as the Norne loop (locmat, per cell) for the other ensemble entrants
        _loc_w = None
        if Do_parametrisation == "No" and do_localisation == "Yes" and locmat is not None:
            _lw = np.asarray(_to_np(locmat), float)
            _lw = _lw[:, 0] if _lw.ndim == 2 else _lw.ravel()
            _loc_w = np.concatenate([(_lw if k_ in ("PERM", "PORO") and n_ == _lw.size else np.ones(n_))
                                     for k_, n_ in _comp_layout])
        # champion rule: "rmse" (a field case: data misfit alone) or "rmse+ssim" (a synthetic case with a
        # known true rock: data misfit and the structural similarity of PERM / PORO to the truth, by rank)
        _comp_set = dict(cfg.custom.INVERSE_PROBLEM.get("competition_settings", {}) or {})
        _comp_truth = None
        if str(_comp_set.get("champion_rule", "rmse")) == "rmse+ssim":
            try:
                from inverse.inversion_operation_misc import read_until_line as _rul
                _kt = np.asarray(_rul(to_absolute_path("../simulator_data/permx.dat")), float).ravel()
                _pt = np.asarray(_rul(to_absolute_path("../simulator_data/porosity.dat")), float).ravel()
                # _comp_truth = {"PERM": _kt / float(np.asarray(maxK).ravel()[0]), "PORO": _pt}  # the HM variables: k / maxK, porosity
                # the competition's rock vectors carry PERM in mD (the champion figure showed 0-3000 against a
                # 0-0.6 truth, and SSIM compared mD to k/maxK): the truth in mD too (2026-12-12)
                _comp_truth = {"PERM": _kt, "PORO": _pt}
            except Exception as _ex:
                logger.info(f"  true rock not read ({type(_ex).__name__}: {_ex}); champion by RMSE alone")
        # the prior was already run at the main loop's iteration 1: reuse it when its data match
        _pG = None
        if _PRIOR_SIM and _PRIOR_SIM[0][0].shape == (len(_comp_prior), _d.size) \
                and np.allclose(_PRIOR_SIM[0][1], _d, rtol=1e-5, atol=1e-8):
            _pG = _PRIOR_SIM[0][0]
        def _phi_full():
            """Phi(G) = 1/2 (d - G)' (C_d + C_m)^-1 (d - G) with the covariance of aREKI's update; None without NORNE_HM_LOCAL."""
            if not solo or os.environ.get("NORNE_HM_LOCAL", "0") != "1" or os.environ.get("NORNE_ME_ONLY") == "1":
                return None
            from scipy.linalg import cholesky, solve_triangular
            if not np.allclose(np.asarray(_cd, float), 1.0, atol=1e-3):
                raise RuntimeError("the data are not in noise units")
            C_ = _local_setup(_d, _mask).C.cpu().numpy()
            L_ = cholesky(C_, lower=True)
            f_ = lambda G: 0.5 * (solve_triangular(L_, (_d[None, :] - np.atleast_2d(G)).T, lower=True) ** 2).sum(0)  # noqa: E731
            r_ = np.random.default_rng(0).standard_normal(_d.size)
            if not np.isclose(f_(_d - r_)[0], 0.5 * r_ @ np.linalg.solve(C_, r_), rtol=1e-6):
                raise RuntimeError("sampler misfit check failed")
            return f_
        _comp_cfg = dict(cfg.custom.INVERSE_PROBLEM.get("competition_settings", {}) or {})
        _comp_out = run_competition(
            _comp_prior, _norne_post, _comp_forward, _d, _cd, (_lo, _hi), _t_idx, _comp_layout,
            to_absolute_path("../RESULTS/HM_RESULTS"), loc_w=_loc_w, truth=_comp_truth, prior_G=_pG,
            # each Norne loop's best forwarded ensemble: the competition scores a method on its best
            norne_best={**({("aREKI" if use_areki else "ESMDA"): _BEST_IT["main"]} if "main" in _BEST_IT else {}),
                        **{k_: v_ for k_, v_ in _BEST_IT.items() if k_ != "main"}},
            only=(assimilation if solo else None), norne_seconds=_main_s,
            cfg=_comp_cfg,
            log=(logger.info if dist.rank == 0 else (lambda *a_, **k_: None)), write=(dist.rank == 0),
            nvrs=(_comp_nvrs if (dist.rank == 0 and str(cfg.custom.get("numerical_solver", "nvrs")) == "nvrs") else None),
            me_pairs=_me_pairs, phi_full=_phi_full(),
        )
        # (2026-12-17) a sampler run alone (SMC, pCN, MCMC): no main-loop prior, so the prior panel of
        # Cost_Function.png takes the competition's prior forward (same members, same data)
        try:
            if not _PRIOR_SIM and isinstance(_comp_out[2], dict) and _comp_out[2].get("_prior_G") is not None:
                _g0 = np.asarray(_comp_out[2]["_prior_G"], np.float64)
                _PRIOR_RMSE.append((np.linalg.norm(_g0 - np.asarray(_d, np.float64).ravel()[None, :], axis=1)
                                    / np.asarray(_d).size).reshape(-1, 1))
        except Exception as _ex:
            logger.info(f"  prior RMSE per member not taken from the competition ({type(_ex).__name__}: {_ex})")
        # the champion saved as BEST/MEAN_RESERVOIR_MODEL are (ensemble_results.py, the Norne way): rock
        # PERM/PORO/FAULT plus the surrogate's PRESSURE (bar), SWAT, SOIL, SGAS and Simulated_data_plots,
        # so well placement reads the matched model's states.  Every rank runs the forward (it is
        # collective); with one member only rank 0's input is computed; rank 0 writes.
        try:
            import gzip
            import pickle
            _zc = np.asarray(_comp_out[0], np.float64).ravel()
            # (2026-12-16) the overall champion: the mean when it beat the best member in NVRS-CUDA
            if isinstance(_comp_out[2], dict) and _comp_out[2].get("_overall") == "MEAN" \
                    and _comp_out[2].get("_z_mean_champion") is not None:
                _zc = np.asarray(_comp_out[2]["_z_mean_champion"], np.float64).ravel()
                logger.info("  the overall champion is the ensemble mean (lower NVRS-CUDA data RMSE than the best member)")
            _dc, _o = {}, 0
            for _k, _n in _comp_layout:
                _dc[_k] = _zc[_o:_o + _n].reshape(-1, 1).astype(np.float32)
                _o += _n
            _epy1 = ensemble_pytorch(
                _dc, nx, ny, nz, 1, effective, oldfolder,
                target_min, target_max, minK, maxK, minT, maxT, minP, maxP,
                minQ, maxQ, minQw, maxQw, minQg, maxQg,
                steppi, device, steppi_indices, input_variables, cfg,
            )
            _T1 = Time[:1] if getattr(Time, "shape", (0,))[0] == Ne else Time
            _so1 = _forward_chunk(_epy1, 1, _T1)
            if dist.rank == 0:
                _champ = dict(_dc)
                for _k in ("PRESSURE", "SWAT", "SOIL", "SGAS"):
                    if _k in _so1:
                        # _champ[_k] = np.asarray(_to_np(_so1[_k]), np.float32)
                        from utils.fields_10 import keep10 as _k10
                        _champ[_k] = np.asarray(_k10(np.asarray(_to_np(_so1[_k]), np.float32)))  # disk: 10 steps
                _champ["Simulated_data_plots"] = np.asarray(_to_np(_so1["ouut_p"]))
                _cdir = os.path.join(to_absolute_path("../RESULTS/HM_RESULTS"), "CHAMPION_RESERVOIR_MODEL")
                os.makedirs(_cdir, exist_ok=True)
                with gzip.open(os.path.join(_cdir, "CHAMPION_RESERVOIR_MODEL.pkl.gz"), "wb") as _f:
                    pickle.dump(_champ, _f)
                logger.info("  champion saved with its surrogate states: CHAMPION_RESERVOIR_MODEL.pkl.gz "
                            f"({', '.join(_champ)})")
        except Exception as _ex:  # the rock-only champion from competition.py stands
            logger.info(f"  champion states not saved: {type(_ex).__name__}: {_ex}")

    if _comp_out is not None:
        # every posterior output comes from the champion: the final ensemble (posterior plots,
        # percentiles) is the champion method's posterior, BEST is the champion itself and MEAN the
        # mean of that posterior; appended to the best / mean lists and picked by chm below
        _Zs = np.asarray(_comp_out[1], float)                     # (N, n_m), the champion's method
        _zc = np.asarray(_comp_out[0], float).ravel()             # the champion (possibly refined)
        # the second champion (2026-12-13): the method's mean or the mean refined by L-BFGS, the HM's MEAN
        _zm = _comp_out[2].get("_z_mean_champion") if isinstance(_comp_out[2], dict) else None
        _zm = None if _zm is None else np.asarray(_zm, float).ravel()
        _o = 0
        for _k, _n in _comp_layout:
            _blk = _Zs[:, _o:_o + _n].T                           # (n, N), as the loop keeps them
            _cb = _zc[_o:_o + _n].reshape(-1, 1)
            if _k == "PERM":
                ensemble = _blk
                ensemble_bestK.append(_cb)
                # ensemble_meanK.append(_blk.mean(1).reshape(-1, 1))
                ensemble_meanK.append(_blk.mean(1).reshape(-1, 1) if _zm is None else _zm[_o:_o + _n].reshape(-1, 1))
            elif _k == "PORO":
                ensemblep = _blk
                ensemble_bestP.append(_cb)
                # ensemble_meanP.append(_blk.mean(1).reshape(-1, 1))
                ensemble_meanP.append(_blk.mean(1).reshape(-1, 1) if _zm is None else _zm[_o:_o + _n].reshape(-1, 1))
            elif _k == "FAULT":
                ensemblef = _blk
                ensemble_bestf.append(_cb)
                # ensemble_meanf.append(_blk.mean(1).reshape(-1, 1))
                ensemble_meanf.append(_blk.mean(1).reshape(-1, 1) if _zm is None else _zm[_o:_o + _n].reshape(-1, 1))
            _o += _n
        _champ_idx = len(ensemble_meanK) - 1 if ensemble_meanK else len(ensemble_meanP) - 1
        _summ = _comp_out[2]
        if solo:  # no Norne loop ran: its costs are the method's own (data RMSE in noise units)
            _sm = _summ["methods"].get(assimilation, {})
            _nd = max(int(np.asarray(_d).size), 1)
            tinumeanprior = float(np.sqrt(2.0 * float(_sm.get("mean", 0.0)) / _nd))
            tinubestprior = float(np.sqrt(2.0 * float(_sm.get("best", 0.0)) / _nd))
            mean_cost.append(tinumeanprior)
            best_cost.append(tinubestprior)
            iteration_count, iteration_converged = 1, 1.0
        if dist.rank == 0:
            logger.info(f"  posterior outputs (plots, BEST, MEAN, percentiles) from the champion: "
                        f"{_summ['champion']['method']} of {_summ['best_of_best']['method']}")

    # ── α evolution plot (rank 0 only) ───────────────────────────────────────
    if dist.rank == 0:
        alpha_arr = np.array(alpha_big, dtype=float)
        sum_inv   = np.sum(1.0 / (alpha_arr + 1e-12))
        fig, ax   = plt.subplots(figsize=(8, 5))
        ax.plot(alpha_arr, marker="o", linestyle="-", color="#2471A3", lw=2)
        ax.set_xlabel("Iteration", fontsize=13, fontweight="bold")
        ax.set_ylabel(r"$\alpha$", fontsize=13, fontweight="bold")
        ax.set_title(r"$\alpha$ value evolution", fontsize=14, fontweight="bold")
        ax.text(0.05, 0.92,
                rf"$\Sigma (1/\alpha)$ = {sum_inv:.3f}",
                transform=ax.transAxes, fontsize=11,
                bbox=dict(facecolor="white", edgecolor="#AED6F1", alpha=0.9))
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        plt.savefig("../RESULTS/HM_RESULTS/alpha.png", dpi=150,
                    bbox_inches="tight", facecolor="white")
        plt.close()

    #_barrier()

    # Final ensembles returned as numpy for downstream consumers
    ensemble  = _to_np(ensemble)
    ensemblep = _to_np(ensemblep)
    ensemblef = _to_np(ensemblef)

    mean_cost.append(tinumeanprior)
    best_cost.append(tinubestprior)
    chm = int(np.argmin(np.vstack(mean_cost)))
    if _champ_idx is not None:  # the champion's entry, not the main run's lowest cost
        chm = _champ_idx

    return (
        use_k,
        use_p,
        use_f,
        mean_cost,
        best_cost,
        ensemble_bestK,
        ensemble_meanK,
        ensemble_bestP,
        ensemble_meanP,
        ensemble_bestf,
        ensemble_meanf,
        iteration_count,
        iteration_converged,
        alpha_big,
        ensemble,
        ensemblep,
        ensemblef,
        chm,
        # cc_ini,
        # the prior's per-member data RMSE from its forward with today's data (mask, scaling), the same
        # measure as the posterior panel; the loop's cc_ini could come from a different data set
        (np.linalg.norm(_PRIOR_SIM[0][0] - _PRIOR_SIM[0][1][None, :], axis=1) / _PRIOR_SIM[0][1].size).reshape(-1, 1)
        if _PRIOR_SIM else (_PRIOR_RMSE[0] if _PRIOR_RMSE else cc_ini),
        ensemble_dict,
        base_k,
        base_p,
        base_f,
    )


def _rmse_table(logger, prev_mean, prev_best, cur_mean, cur_best, best_mean, best_best, saved):
    """One aligned table per HM iteration: data RMSE of the ensemble mean and of the best member."""
    def f(v):
        return f"{float(v):12.4f}" if v is not None else f"{'-':>12s}"

    def ch(cur, prev):
        if prev is None:
            return f"{'prior':>10s}"
        d = float(cur) - float(prev)
        return f"{d:+10.4f}"

    # logger.info(f"  {'Data RMSE':14s} {'previous':>12s} {'this iter':>12s} {'change':>10s} {'best so far':>12s}")
    # logger.info("  " + "-" * 14 + " " + " ".join("-" * w for w in (12, 12, 10, 12)))
    # logger.info(f"  {'ensemble mean':14s} {f(prev_mean)} {f(cur_mean)} {ch(cur_mean, prev_mean)} {f(best_mean)}")
    # logger.info(f"  {'best member':14s} {f(prev_best)} {f(cur_best)} {ch(cur_best, prev_best)} {f(best_best)}")
    _rule = "  " + "-" * (14 + 12 + 12 + 10 + 12 + 16)
    logger.info(_rule)
    logger.info(f"  | {'Data RMSE':14s} | {'previous':>12s} | {'this iter':>12s} | {'change':>10s} | {'best so far':>12s} |")
    logger.info(_rule)
    logger.info(f"  | {'mean forecast':14s} | {f(prev_mean)} | {f(cur_mean)} | {ch(cur_mean, prev_mean)} | {f(best_mean)} |")
    logger.info(f"  | {'best member':14s} | {f(prev_best)} | {f(cur_best)} | {ch(cur_best, prev_best)} | {f(best_best)} |")
    logger.info(_rule)
    # logger.info("  ensemble saved: " + ("yes, the mean improved" if saved else "no, the mean did not improve"))
    if prev_mean is None:  # first iteration: the prior is the starting ensemble, kept as the best so far
        # logger.info("  ensemble saved: the prior, the starting point for the next iterations")
        logger.info("  best so far saved: the prior (the only ensemble scored yet); the updated ensemble "
                    "goes into the next iteration and is scored there")
    else:
        # logger.info("  ensemble saved: " + ("yes, the mean improved" if saved else "no, the mean did not improve"))
        logger.info("  best so far saved: " + ("yes, this ensemble improved the mean" if saved
                                               else "no, kept the earlier best (the update still goes on)"))


def _log_rmse_change(tinuke, tinukebest, prev_mean, prev_best, dist, logger):
    """Log RMSE change direction for mean and best ensemble members."""
    if dist.rank != 0:
        return
    for label, curr, prev in [("mean", tinuke, prev_mean),
                              ("best", tinukebest, prev_best)]:
        diff = abs(curr - prev)
        logger.info(f"  PREVIOUS RMSE {label} = {prev}")
        logger.info(f"  CURRENT  RMSE {label} = {curr}")
        if curr < prev:
            logger.info(f"  RMSE {label} ↓ decreased by {diff}")
        elif curr > prev:
            logger.info(f"  RMSE {label} ↑ increased by {diff}")
        else:
            logger.info(f"  RMSE {label} — no change")


def plot_localisation_3d(look_xyz, path):
    """look_xyz: (nx, ny, nz) localisation weight, NaN where inactive -> one 3-D corner-point figure."""
    import sys as _sys
    _viz = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                        "runs", "norne_wf", "viz"))
    if _viz not in _sys.path:
        _sys.path.insert(0, _viz)
    import norne3d
    return norne3d.rock_panel(path, "Covariance localisation (Gaspari-Cohn weight)",
                              [("Localisation weight", "jet", np.asarray(look_xyz, float))])


def _build_localisation_rank_aware(nx, ny, nz, Ne,
                                   gas_injectors, producers, injectors,
                                   effec, dist, oldfolder, device):
    """Build the spatial localisation matrix on every rank (deterministic).

    Localisation construction depends only on grid geometry and well
    positions — all of which are identical across ranks. We compute it
    locally on every rank and avoid the broadcast altogether. Plotting
    and disk write happen on rank 0 only.
    """
    # Every rank computes its own copy — deterministic, no comm needed
    locmat_np = Localisation(10, nx, ny, nz, Ne,
                             gas_injectors, producers, injectors)

    # Plot + save only on rank 0
    if dist.rank == 0:
        see1 = locmat_np[:nx * ny * nz, :] * effec
        look = np.reshape(see1[:, 1], (nx, ny, nz), "F")
        look[look == 0] = np.nan
        # see1 = locmat_np[:nx * ny * nz, :] * effec
        # XX, YY = np.meshgrid(np.arange(nx), np.arange(ny))
        # look = np.reshape(see1[:, 1], (nx, ny, nz), "F")
        # look[look == 0] = np.nan
        # plt.figure(figsize=(40, 40))
        # for kkt in range(nz):
        # plt.subplot(5, 5, int(kkt + 1))
        # plt.pcolormesh(XX.T, YY.T, look[:, :, kkt], cmap="jet")
        # plt.title(f"Layer {kkt + 1}", fontsize=13)
        # plt.ylabel("Y", fontsize=13)
        # plt.xlabel("X", fontsize=13)
        # plt.axis([0, (nx - 1), 0, (ny - 1)])
        # plt.gca().set_xticks([])
        # plt.gca().set_yticks([])
        # cbar1 = plt.colorbar()
        # cbar1.ax.set_ylabel(" Localisation Matrix", fontsize=13)
        # Add_marker2(plt, XX, YY, injectors, producers, gas_injectors)
        # plt.savefig("../RESULTS/HM_RESULTS/Localisation_matrix.png")
        # plt.clf()
        # plt.close()

        # the same weights as a 3-D field on Norne's corner-point grid (the renderer of the compare
        # pages: elev 30, azim 45, jet, well heads), inactive cells left out
        try:
            plot_localisation_3d(look, "../RESULTS/HM_RESULTS/Localisation_matrix.png")  # the name the HM page shows
        except Exception as _ex:  # a figure must never stop the history matching
            print(f"  localisation 3-D figure skipped: {type(_ex).__name__}: {_ex}", flush=True)

    return locmat_np


def _init_vcae_models(latent_dim, nz, nx, ny, maxK, device, cfg, logger, dist):
    """Load or train VCAE models for permeability and porosity, rank-aware.

    Training and saving happens on rank 0 only. Other ranks wait at a
    barrier and then load the trained weights from disk.
    """
    import os
    models = {}
    for field, fname in [
        ("perm", "../MODELS/perm_vcae.pth"),
        ("poro", "../MODELS/poro_vcae.pth"),
    ]:
        path  = to_absolute_path(fname)
        model = VCAE3D(latent_dim).to(device)
        _ = model(torch.randn(1, 1, nz, nx, ny, device=device))   # init lazy layers

        # Decide once on every rank whether the file exists *before* any rank
        # writes it. If it doesn't exist, only rank 0 trains + saves; others wait.
        file_exists_before = os.path.isfile(path)

        if not file_exists_before:
            if dist.rank == 0:
                if logger is not None:
                    logger.info(f"  Training VCAE for {field} …")
                permxi, poroxi, _ = NorneInitialEnsemble(
                    nx, ny, nz, ensembleSize=3000, randomNumber=1.2345e5
                )
                data = (permxi / maxK) if field == "perm" else poroxi
                opt   = optim.Adam(model.parameters(),
                                   lr=cfg.optimizer.lr, betas=(0.9, 0.999),
                                   weight_decay=cfg.optimizer.weight_decay)
                sched = optim.lr_scheduler.ExponentialLR(opt, gamma=cfg.optimizer.gamma)
                model = Train_VCAE(cfg.optimizer.lr, latent_dim, 500, 100,
                                   device, data, nz, nx, ny, model, opt, sched)
                # Make sure the directory exists before saving
                os.makedirs(os.path.dirname(path), exist_ok=True)
                torch.save(model.state_dict(), path)
                if logger is not None:
                    logger.info(f"  Saved VCAE for {field} to {path}")

            # Wait for rank 0 to finish training/saving, then everyone loads
            #_barrier()

        # Now every rank loads the weights from disk
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        if logger is not None and dist.rank == 0:
            logger.info(f"  Loaded VCAE for {field} from {path}")

        models[field] = model

    return models["perm"], models["poro"]