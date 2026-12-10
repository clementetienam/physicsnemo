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

"""Prior ensemble by multiple-point statistics with MPSlib (custom.geostats.type_geo = 3).

Each layer of the grid is simulated from a 2-D training image with MPSlib (SNESIM tree or list,
or GENESIM), n realisations per layer, as in resopt/cases/mps_ensemble.py. The facies of every
cell then gives its permeability and porosity: facies_perm and facies_poro hold the mean of each
facies (lowest code first; with more than two facies the means are interpolated geometrically),
with a log-normal spread (perm_log_sd) and a normal spread (poro_sd), clipped to the deck's
[minn, maxx] and [minnp, maxxp]. The cell order is natural (x fastest), as the Gaussian prior.

Training images (custom.geostats.mps.training_image):
    channels      sinuous sand channels, made here (no download)
    checkerboard  MPSlib's checkerboard, made here (no download)
    strebelle, lines, bangladesh, stones, maze
                  MPSlib's library images, downloaded from GitHub the first time and kept in
                  surrogate/data/training_images
    file          your own image: ti_file, a .npy 2-D array or a GSLIB / SGeMS (EAS) file

Preview without labelling (writes surrogate/data/mps_preview.png):

    cd surrogate/src && python -m data_extract.mps_prior --preview
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from glob import glob
from pathlib import Path

import numpy as np

if not hasattr(np, "NaN"):  # MPSlib still uses np.NaN, removed in NumPy 2
    np.NaN = np.nan

HERE = Path(__file__).resolve().parent
TI_CACHE = HERE.parents[1] / "data" / "training_images"
LIBRARY = ("strebelle", "lines", "bangladesh", "stones", "maze")


def _get(m, key, default):
    """A key of a DictConfig / dict with a default."""
    try:
        v = m.get(key, default) if hasattr(m, "get") else getattr(m, key, default)
    except Exception:
        v = default
    return default if v is None else v


def channel_ti(nx=160, ny=160, n_channels=8, width=4, seed=0):
    """Sinuous sand channels (1) in shale (0), channels running along y."""
    rng = np.random.default_rng(seed)
    ti = np.zeros((ny, nx), np.int8)
    for _ in range(int(n_channels)):
        x0, amp, per, ph = rng.uniform(0, nx), rng.uniform(5, 15), rng.uniform(30, 80), rng.uniform(0, 6.3)
        for j in range(ny):
            xc = x0 + amp * np.sin(2 * np.pi * j / per + ph)
            ti[j, int(max(0, xc - width)):int(min(nx, xc + width))] = 1
    return ti


def _codes(ti):
    """Facies codes 0..m-1. A continuous image (more than 6 values) is split at its median."""
    ti = np.asarray(ti, float)
    while ti.ndim > 2:
        ti = ti[..., 0]
    u = np.unique(ti[np.isfinite(ti)])
    if len(u) > 6:
        return (ti > np.nanmedian(ti)).astype(np.int16)
    return np.searchsorted(u, ti).astype(np.int16)


def training_image(mps_cfg, seed=1):
    """The 2-D training image (facies codes 0..m-1) named in custom.geostats.mps."""
    name = str(_get(mps_cfg, "training_image", "channels")).lower()
    if name == "channels":
        return _codes(channel_ti(160, 160, _get(mps_cfg, "ti_channels", 8), _get(mps_cfg, "ti_width", 4), seed))
    if name == "file":
        f = Path(str(_get(mps_cfg, "ti_file", "")))
        if not f.is_absolute():
            f = (HERE.parent / f).resolve()
        if not f.exists():
            raise FileNotFoundError(f"training image file not found: {f}")
        if f.suffix.lower() == ".npy":
            return _codes(np.load(f))
        from mpslib import eas
        return _codes(eas.read(str(f))["Dmat"])
    if name in LIBRARY or name == "checkerboard":
        from mpslib import trainingimages as T
        TI_CACHE.mkdir(parents=True, exist_ok=True)
        cwd = os.getcwd()
        os.chdir(TI_CACHE)  # MPSlib downloads into the working folder; kept for the next run
        try:
            out = T.checkerboard(nx=8, ny=8, cellsize=6) if name == "checkerboard" else getattr(T, name)()
        finally:
            os.chdir(cwd)
        return _codes(np.asarray(out[0] if isinstance(out, tuple) else out))
    raise ValueError(f"unknown training_image {name!r}: channels, checkerboard, {', '.join(LIBRARY)} or file")


def facies_ensemble(nx, ny, nz, n, ti, mps_cfg, seed=1):
    """(n, nx*ny*nz) facies codes, natural order (x fastest), layer by layer with MPSlib."""
    import mpslib as mps
    method = str(_get(mps_cfg, "method", "mps_snesim_tree"))
    exe = str(_get(mps_cfg, "exe_folder", "/root/mpslib_src"))
    tpl = list(_get(mps_cfg, "template", [15, 15]))
    out = np.zeros((n, nz, ny, nx), np.int16)
    work = Path(tempfile.mkdtemp(prefix="mps_"))
    cwd = os.getcwd()
    os.chdir(work)
    try:
        for k in range(nz):
            O = mps.mpslib(method=method, verbose_level=-1)
            O.mpslib_exe_folder = exe
            O.par["n_real"] = int(n)
            O.par["rseed"] = int(seed) * 1000 + k + 1
            O.par["n_cond"] = int(_get(mps_cfg, "n_cond", 16))
            if method.startswith("mps_snesim"):
                O.par["template_size"] = np.array([int(tpl[0]), int(tpl[1]), 1])
                O.par["n_multiple_grids"] = int(_get(mps_cfg, "n_multiple_grids", 4))
            O.par["simulation_grid_size"] = np.array([ny, nx, 1])
            O.ti = np.asarray(ti, float)[:, :, None]
            O.run_parallel()
            if len(O.sim) < n:
                raise RuntimeError(f"MPSlib returned {len(O.sim)} of {n} realisations for layer {k + 1}; "
                                   f"check exe_folder ({exe})")
            for r in range(n):
                out[r, k] = np.asarray(O.sim[r])[:, :, 0].astype(np.int16)
            for f in glob("thread*"):
                shutil.rmtree(f, ignore_errors=True)
            print(f"MPS layer {k + 1}/{nz}: {n} realisations", flush=True)
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)
    return out.reshape(n, -1)


def rock_of(facies, mps_cfg, minn, maxx, minnp, maxxp, seed=1):
    """(n, cells) facies -> (cells, n) perm (mD) and poro, the layout of the Gaussian prior."""
    rng = np.random.default_rng(seed)
    F = np.asarray(facies)
    m = max(int(F.max()) + 1, 2)
    kp = [float(v) for v in _get(mps_cfg, "facies_perm", [100.0, 3000.0])]
    pp = [float(v) for v in _get(mps_cfg, "facies_poro", [0.12, 0.28])]
    t = np.linspace(0, 1, m)
    kmean = np.exp(np.interp(t, np.linspace(0, 1, len(kp)), np.log(kp)))
    pmean = np.interp(t, np.linspace(0, 1, len(pp)), pp)
    lsd, psd = float(_get(mps_cfg, "perm_log_sd", 0.4)), float(_get(mps_cfg, "poro_sd", 0.02))
    perm = kmean[F] * np.exp(lsd * rng.standard_normal(F.shape))
    poro = pmean[F] + psd * rng.standard_normal(F.shape)
    return np.clip(perm, minn, maxx).T, np.clip(poro, minnp, maxxp).T


def mps_prior(nx, ny, nz, n, geostats, minn, maxx, minnp, maxxp):
    """Perm, poro (cells, n) and the training image for custom.geostats with type_geo = 3."""
    mc = _get(geostats, "mps", {})
    seed = int(_get(mc, "seed", 1))
    ti = training_image(mc, seed)
    print(f"MPS prior: training image {_get(mc, 'training_image', 'channels')} {ti.shape}, "
          f"{int(ti.max()) + 1} facies, proportions {np.round(np.bincount(ti.ravel()) / ti.size, 3).tolist()}", flush=True)
    F = facies_ensemble(nx, ny, nz, n, ti, mc, seed)
    perm, poro = rock_of(F, mc, minn, maxx, minnp, maxxp, seed)
    return perm, poro, ti


def _preview():
    """Training image and three realisations (layer 1, log perm, jet) of the current settings."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(HERE.parent / "conf" / "DECK_CONFIG.yaml")
    g, P = cfg.custom.geostats, cfg.custom.PROPS
    nx, ny = int(P.nx), int(P.ny)
    perm, poro, ti = mps_prior(nx, ny, 1, 3, g, float(P.minn), float(P.maxx), float(P.minnp), float(P.maxxp))
    fig, ax = plt.subplots(1, 4, figsize=(13, 5))
    ax[0].imshow(ti, cmap="jet", origin="lower")
    ax[0].set_title(f"training image: {_get(g.get('mps', {}), 'training_image', 'channels')} {ti.shape[1]} x {ti.shape[0]}")
    fig.suptitle(f"simulated on the reservoir grid nx {nx} x ny {ny}, each of the {int(P.nz)} layers in turn (layer 1 shown)")
    for r in range(3):
        im = ax[r + 1].imshow(np.log10(perm[:, r].reshape(ny, nx)), cmap="jet", origin="lower")
        ax[r + 1].set_title(f"member {r + 1}, layer 1")
    fig.colorbar(im, ax=ax[1:], shrink=0.8, label="log10 permeability, mD")
    out = HERE.parents[1] / "data" / "mps_preview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="plot the training image and three realisations")
    if ap.parse_args().preview:
        _preview()
