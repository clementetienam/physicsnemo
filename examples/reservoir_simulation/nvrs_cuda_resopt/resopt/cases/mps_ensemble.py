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

"""Initial ensemble with MPSlib from a training image (as C. Etienam's intial_ensemble in
physicsnemo-sym GenAI_workflows/2D/src/Inverse_problem.py): mps_snesim_tree, n_real
realisations, the facies training image as O.ti, run_parallel, each realisation reshaped in
Fortran order.  Each of the nz layers is simulated independently from the 2-D training image.

One realisation becomes the truth and the rest the prior ensemble (51 -> 1 truth + 50 members):
the truth is a draw from the same distribution as the prior.

Run where the MPSlib executables are (built from source: make in the MPSlib tree):

    python resopt/cases/mps_ensemble.py --exe /root/mpslib_src --n 51 --out decks/SMALL3P_MPS/mps_ensemble.npz

Writes facies (n, nx*ny*nz) in natural order (x fastest), the training image and the settings.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from glob import glob
from pathlib import Path

import numpy as np


def channel_training_image(nx=160, ny=160, n_channels=8, width=4, seed=0):
    """Sinuous-channel training image, 1 = sand, 0 = shale (resopt.hm.priors.channel_training_image)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from resopt.hm.priors import channel_training_image as cti
    return cti(nx, ny, n_channels=n_channels, width=width, seed=seed)


def initial_ensemble(nx, ny, nz, n, ti, exe_folder, seed=1, n_cond=16, template=(15, 15), n_grids=4):
    """(n, nx*ny*nz) facies, natural order; layer by layer, n_real = n per layer."""
    import mpslib as mps
    out = np.zeros((n, nz, ny, nx), np.int16)
    work = Path(tempfile.mkdtemp(prefix="mps_"))
    cwd = os.getcwd()
    os.chdir(work)
    try:
        for k in range(nz):
            O = mps.mpslib(method="mps_snesim_tree", verbose_level=-1)
            O.mpslib_exe_folder = str(exe_folder)  # the wrapper does not keep an exe folder passed to __init__
            O.par["n_real"] = n
            O.par["rseed"] = int(seed) * 1000 + k + 1
            O.par["n_cond"] = int(n_cond)
            # snesim's default 8 x 7 template with 3 multigrids lets the channel direction drift;
            # a larger template and one more multigrid keep the training image's meanders
            O.par["template_size"] = np.array([int(template[0]), int(template[1]), 1])
            O.par["n_multiple_grids"] = int(n_grids)
            O.par["simulation_grid_size"] = np.array([ny, nx, 1])
            O.ti = np.asarray(ti, float)[:, :, None]
            O.run_parallel()
            for r in range(n):
                # (ny, nx, 1) as in Inverse_problem.py: Fortran order -> natural (x fastest) per layer
                s = np.asarray(O.sim[r])[:, :, 0]
                out[r, k] = s.astype(np.int16)
            for f in glob("thread*"):
                shutil.rmtree(f, ignore_errors=True)
            for f in glob("*mps_snesim_tree_*") + glob("*ti_thread_*"):
                os.remove(f)
            print(f"layer {k + 1}/{nz}: {n} realisations, sand fraction {out[:, k].mean():.3f}", flush=True)
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)
    return out.reshape(n, -1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True, help="folder with the MPSlib executables built from source")
    ap.add_argument("--n", type=int, default=51)
    ap.add_argument("--dims", type=int, nargs=3, default=(50, 50, 10))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", type=int, nargs=2, default=(15, 15))
    ap.add_argument("--grids", type=int, default=4)
    a = ap.parse_args(argv)
    nx, ny, nz = a.dims
    ti = channel_training_image(160, 160, seed=a.seed)
    F = initial_ensemble(nx, ny, nz, a.n, ti, a.exe, seed=a.seed, template=a.template, n_grids=a.grids)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(a.out) + ".tmp.npz"
    np.savez_compressed(tmp, facies=F, ti=np.asarray(ti, np.int8), dims=np.array(a.dims), seed=a.seed,
                        template=np.array(a.template), n_grids=a.grids)
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {a.n} realisations, sand fraction {F.mean():.3f} (TI {np.mean(ti):.3f})")


if __name__ == "__main__":
    main()
