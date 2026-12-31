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
CCR (Composite Reservoir Characterisation) ML prediction utilities shared across all sub-modules.
@Author : Clement Etienam
"""

# ---- Standard Library ----
from utils.array_utils import rate_scale_on_axis  # one scale per rate type
import os
import time
import pickle

# ---- Third-party Libraries ----
import numpy as np
import torch
import xgboost as xgb
import gpytorch
from gpytorch.models import ExactGP
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import VariationalELBO
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from gpytorch.utils.cholesky import psd_safe_cholesky
# from sklearn.cluster import MiniBatchKMeans  (only for training a sparse GP: imported there)
from joblib import Parallel, delayed
import scipy.io as sio
from hydra.utils import to_absolute_path
import torch.distributed as torchdist

# ---- Logging ----
from utils.logging_utils import setup_logging

logger = setup_logging("CCR Utils")


class SparseGPModel(ExactGP):
    def __init__(self, train_x, train_y, likelihood, inducing_points):
        """Initialise a sparse variational Gaussian Process model.

        Sets up constant mean, RBF covariance kernel, Cholesky variational
        distribution, and variational strategy with learnable inducing locations.

        Parameters
        ----------
        train_x : torch.Tensor
            Training input tensor of shape (n_samples, n_features).
        train_y : torch.Tensor
            Training target tensor of shape (n_samples,).
        likelihood : gpytorch.likelihoods.GaussianLikelihood
            Gaussian observation likelihood model.
        inducing_points : torch.Tensor
            Initial inducing point locations of shape (n_inducing, n_features).
        """
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

        # Use inducing points for sparse variational GP
        self.variational_distribution = CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        self.variational_strategy = VariationalStrategy(
            self,
            inducing_points,
            self.variational_distribution,
            learn_inducing_locations=True,
        )

    def forward(self, x):
        """Compute the prior GP distribution at input locations.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (n_samples, n_features).

        Returns
        -------
        gpytorch.distributions.MultivariateNormal
            Prior multivariate normal distribution at the given inputs.
        """
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

    def _cholesky(self, A):
        """Fix Cholesky decomposition issue with jitter."""
        jitter = 1e-5  # Small positive value
        eye = torch.eye(A.size(-1), device=A.device)
        return psd_safe_cholesky(A + jitter * eye)  # Safe Cholesky

    def _mean_cache(self):
        """Uses safe Cholesky for covariance matrix."""
        train_train_covar = self.train_train_covar.evaluate_kernel()
        train_labels_offset = self.train_labels - self.train_mean

        # Use the safe Cholesky function
        jitter = 1e-5
        identity = torch.eye(
            train_train_covar.size(-1), device=train_train_covar.device
        )
        chol = self._cholesky(train_train_covar + jitter * identity)

        return torch.cholesky_solve(train_labels_offset, chol).squeeze(-1)


def fit_Gp(X, y, device, itery, percentage=50.0):
    """Train a SparseGPModel using VariationalELBO with an ExponentialLR scheduler.

    Selects inducing points via MiniBatchKMeans clustering of training inputs.

    Parameters
    ----------
    X : numpy.ndarray
        Training input feature matrix of shape (n_samples, n_features).
    y : numpy.ndarray
        Training target values of shape (n_samples,).
    device : torch.device
        Device on which to train the model (CPU or CUDA).
    itery : int
        Number of optimisation iterations.
    percentage : float, optional
        Percentage of training samples to use as inducing points (default 50.0).

    Returns
    -------
    SparseGPModel
        Trained sparse GP model in eval-ready state.
    """
    X = torch.tensor(X, dtype=torch.float32, device=device, requires_grad=True)
    y = torch.tensor(y, dtype=torch.float32, device=device)

    # Clone X but DO NOT detach it permanently
    X_clone = X.clone()

    # Temporarily disable autograd inside no_grad()
    with torch.no_grad():
        X_np = X_clone.cpu().numpy()  # Now safe to convert to NumPy
        num_inducing_points = max(
            int(X_np.shape[0] * (percentage / 100)), 1
        )  # Ensure at least one inducing point
        from sklearn.cluster import MiniBatchKMeans  # training only, not inference
        kmeans = MiniBatchKMeans(
            n_clusters=num_inducing_points, random_state=42, n_init="auto"
        )
        kmeans.fit(X_np)  # Uses clone, keeps autograd
        inducing_points = torch.tensor(
            kmeans.cluster_centers_, dtype=torch.float32, device=device
        )  # Move centroids to GPU

    # Initialize model and likelihood
    likelihood = GaussianLikelihood().to(device)
    model = SparseGPModel(X, y, likelihood, inducing_points).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=2e-2, betas=(0.9, 0.999), weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99998708)

    mll = VariationalELBO(likelihood, model, num_data=y.size(0))

    model.train()
    likelihood.train()
    # Training loop
    for _epoch in range(itery):
        optimizer.zero_grad()
        output = model(X)
        loss = -mll(output, y)

        loss = loss.mean()  # Ensure loss is a scalar
        loss.backward()  # Keep the graph intact
        optimizer.step()
        scheduler.step()

        del loss  # Free memory
        torch.cuda.empty_cache()

    return model


def endit(i, testt, training_master, oldfolder, pred_type, degg, big, experts, device):
    """Run prediction from a trained CCR machine for a single output index.

    Delegates to ``PREDICTION_CCR__MACHINE`` using the saved model artefacts
    for machine ``i``.

    Parameters
    ----------
    i : int
        Zero-based machine (output column) index to predict.
    testt : numpy.ndarray
        Test input feature matrix of shape (n_test_samples, n_features).
    training_master : str
        Directory containing saved model artefacts.
    oldfolder : str
        Original working directory to restore after loading models.
    pred_type : int
        Prediction variant selector passed to ``PREDICTION_CCR__MACHINE``.
    degg : int
        Polynomial degree for polynomial expert models.
    big : int
        Number of clusters for this machine.
    experts : int
        Expert type selector (1=XGBoost, 2=RandomForest, 3=Polynomial, 4=GP).
    device : torch.device
        Device used for GP inference.

    Returns
    -------
    numpy.ndarray
        Predicted output values for the i-th machine, shape (n_test_samples,).
    """
    logger.info("")
    logger.info(f"Starting prediction from machine {i + 1}")

    numcols = len(testt[0])
    prediction_result = PREDICTION_CCR__MACHINE(
        i,
        big,
        testt,
        numcols,
        training_master,
        oldfolder,
        pred_type,
        degg,
        experts,
        device,
    )

    logger.info("")
    logger.info(f"Finished Prediction from machine {i + 1}")
    return prediction_result


def predict_machine(a0, model):
    """Run XGBoost regression inference on a feature matrix.

    Parameters
    ----------
    a0 : numpy.ndarray
        Input feature matrix of shape (n_samples, n_features).
    model : xgboost.XGBRegressor
        Fitted XGBoost regressor produced by ``fit_machine``.

    Returns
    -------
    numpy.ndarray
        Predicted values of shape (n_samples,).
    """
    return model.predict(xgb.DMatrix(a0))



def predict_machine3(a0, deg, model, poly):
    """Run polynomial regression inference on a feature matrix.

    Parameters
    ----------
    a0 : numpy.ndarray
        Input feature matrix of shape (n_samples, n_features).
    deg : int
        Polynomial degree (unused here; retained for API consistency).
    model : sklearn.linear_model.LinearRegression
        Fitted linear model on polynomial features.
    poly : sklearn.preprocessing.PolynomialFeatures
        Fitted polynomial feature transformer.

    Returns
    -------
    numpy.ndarray
        Predicted values of shape (n_samples,).
    """
    return model.predict(poly.fit_transform(a0))


class SVGPExpert(gpytorch.models.ApproximateGP):
    """CCR expert for experts = 4 (XGBoost gate): a sparse variational GP (SVGP), constant mean, ARD RBF kernel,
    learned inducing locations; trained by mini-batch ELBO on the GPU."""

    def __init__(self, inducing_points):
        q = CholeskyVariationalDistribution(inducing_points.size(0))
        s = VariationalStrategy(self, inducing_points, q, learn_inducing_locations=True)
        super().__init__(s)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=inducing_points.size(1)))

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def fit_svgp(X, y, device, iters=1000, frac=0.2, max_ind=512, batch=1024, lr=1e-2, seed=42):
    """Fit an SVGPExpert; returns {"state_dict", "n_ind", "dim"} for torch.save.

    Inducing points start on a random subset of the inputs (frac of them, at most max_ind), so
    nothing runs on the CPU; iters counts optimiser steps on mini-batches."""
    yv = np.asarray(y, np.float32).ravel()
    if np.ptp(yv) < 1e-8:  # constant cluster (e.g. a shut well): no GP, exact constant
        return {"const": float(yv[0]) if yv.size else 0.0}
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.tensor(np.asarray(X, np.float32), device=device)
    t = torch.tensor(np.asarray(y, np.float32).ravel(), device=device)
    n = x.shape[0]
    m = int(min(max(int(n * frac), 8), max_ind, n))
    z = x[torch.randperm(n, generator=g)[:m].to(device)].clone()
    model = SVGPExpert(z).to(device)
    lik = GaussianLikelihood().to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(lik.parameters()), lr=lr)
    mll = VariationalELBO(lik, model, num_data=n)
    model.train(); lik.train()
    for _ in range(iters):
        j = torch.randint(0, n, (min(batch, n),), generator=g).to(device)
        opt.zero_grad(set_to_none=True)
        loss = -mll(model(x[j]), t[j])
        loss.backward()
        opt.step()
    sd = {"model": model.state_dict(), "lik": lik.state_dict()}
    return {"state_dict": sd, "n_ind": m, "dim": x.shape[1]}


def load_svgp(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    if "const" in ck:
        return ck
    model = SVGPExpert(torch.zeros(ck["n_ind"], ck["dim"], device=device)).to(device)
    model.load_state_dict(ck["state_dict"]["model"])
    model.eval()
    return model


# Loaded CCR artefacts, kept for the life of the process: the history match calls the CCR once per
# ensemble chunk and iteration, and reloading 66 gates, scalers and every expert from disk each
# time cost more than the predictions themselves.  Keyed by absolute file path.
_CCR_CACHE: dict = {}


def _warm_linalg(device):
    """Initialise torch's lazy CUDA linear algebra once, on the calling thread: the sparse-GP
    experts' first Cholesky from several threads at once fails ("lazy wrapper should be called at
    most once")."""
    if torch.cuda.is_available() and str(device).startswith("cuda") and not _CCR_CACHE.get("_linalg_warm"):
        a = torch.eye(2, device=device, dtype=torch.float64)
        torch.linalg.cholesky_ex(a); torch.linalg.cholesky_ex(a.float()); torch.linalg.solve_triangular(a, a, upper=False)
        _CCR_CACHE["_linalg_warm"] = True


def _cached(path, loader):
    path = os.path.abspath(path)
    if path not in _CCR_CACHE:
        _CCR_CACHE[path] = loader(path)
    return _CCR_CACHE[path]


def _load_pickle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _load_booster(path):
    b = xgb.Booster({"nthread": 4})
    # b.load_model(path)  (a .bin name holding UBJSON: XGBoost warns on every load, in every thread)
    with open(path, "rb") as fh:
        b.load_model(bytearray(fh.read()))  # same model, format read from the bytes
    if torch.cuda.is_available():  # GPU only: gates and experts predict on the GPU
        b.set_param({"device": "cuda"})
    return b


def _ccr_gate(loaded_model, inputtest, nclusters, experts):
    """Cluster membership probabilities (n, nclusters) from the CCR classifier.

    XGBoost classifier (experts 1, 3): the booster returns P(cluster) per row (one column for
    two clusters).  Random forest (experts 2): predict_proba, mapped onto the cluster ids the
    forest saw (a cluster absent from its training labels gets probability 0).
    """
    n = inputtest.shape[0]
    if experts == 2:
        pr = loaded_model.predict_proba(inputtest)
        P = np.zeros((n, nclusters))
        P[:, np.asarray(loaded_model.classes_, int)] = pr
        return P
    pr = np.asarray(loaded_model.predict(xgb.DMatrix(inputtest)))
    if pr.ndim == 1:  # binary: P(cluster 1)
        pr = np.stack([1.0 - pr, pr], axis=1)
    P = np.zeros((n, nclusters))
    P[:, : pr.shape[1]] = pr
    return P


def _load_sgp(path, device):
    checkpoint = torch.load(path, map_location=device)
    ind = checkpoint["variational_strategy.inducing_points"]
    n_ind, input_dim = ind.shape
    likelihood = GaussianLikelihood().to(device)
    model = SparseGPModel(
        torch.zeros(1, input_dim, device=device),
        torch.zeros(1, device=device),
        likelihood,
        torch.zeros(n_ind, input_dim, device=device),
    ).to(device)
    model.load_state_dict(checkpoint, strict=False)
    model.eval()
    return model


def _ccr_expert(ii, i, a00, numcols, training_master, oldfolder, deg, experts, device):
    """Prediction (m, 1) of expert i of machine ii on the scaled inputs a00 (m, numcols)."""
    a00 = np.reshape(a00, (-1, numcols), "F")
    if experts == 1:  # polynomial (ridge) expert
        model0 = _cached(os.path.join(training_master, f"Regressor_Machine_{ii}_Cluster_{i}.pkl"), _load_pickle)
        poly0 = _cached(os.path.join(training_master, f"polfeat_{ii}_Cluster_{i}.pkl"), _load_pickle)
        return np.reshape(predict_machine3(a00, deg, model0, poly0), (-1, 1))
    if experts == 4:  # SVGP expert (ApproximateGP)
        model = _cached(os.path.join(training_master, f"Regressor_Machine_{ii}_Cluster_{i}.pth"),
                        lambda q: load_svgp(q, device))
        if isinstance(model, dict):  # constant cluster
            return np.full((a00.shape[0], 1), model["const"], dtype=np.float64)
        x = torch.tensor(a00, dtype=torch.float32, device=device)
        out = []
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            for b in range(0, x.shape[0], 4096):
                out.append(model(x[b : b + 4096]).mean.cpu().numpy())
        # targets were MinMax-scaled to [0, 1] per machine: keep the GP inside that range, as tree
        # experts are by construction (a near-dry well's tiny range otherwise amplifies GP noise)
        return np.clip(np.reshape(np.concatenate(out), (-1, 1)), 0.0, 1.0)
    if experts == 2:  # sparse variational GP expert
        # os.chdir(training_master)
        # checkpoint = torch.load(f"Regressor_Machine_{ii}_Cluster_{i}.pth", map_location=device)
        # os.chdir(oldfolder)
        # ... model rebuilt from the checkpoint on every call
        # loaded once and kept on the GPU (absolute path: no chdir, which raced across the threads)
        model = _cached(os.path.join(training_master, f"Regressor_Machine_{ii}_Cluster_{i}.pth"),
                        lambda q: _load_sgp(q, device))
        x = torch.tensor(a00, dtype=torch.float32, device=device)
        out = []
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            for b in range(0, x.shape[0], 4096):
                out.append(model(x[b : b + 4096]).mean.detach().cpu().numpy())
        return np.reshape(np.concatenate(out), (-1, 1))
    loaded_modelr = _cached(os.path.join(training_master, f"Regressor_Machine_{ii}_Cluster_{i}.bin"),
                            _load_booster)  # XGBoost expert
    return np.reshape(predict_machine(a00, loaded_modelr), (-1, 1))


def PREDICTION_CCR__MACHINE(
    ii,
    nclusters,
    inputtest,
    numcols,
    training_master,
    oldfolder,
    pred_type,
    deg,
    experts,
    device,
):
    """Run CCR inference over all clusters for a single output machine.

    Loads the saved scaler, classifier (gate) and per-cluster experts.  Soft prediction (the
    default, NORNE_CCR_PRED=soft): y(x) = sum_i P(cluster i | x) f_i(x), the experts mixed by the
    classifier's cluster probabilities, so the response is continuous across cluster boundaries.
    NORNE_CCR_PRED=hard restores Norne's argmax routing, y(x) = f_argmax P(x).

    Parameters
    ----------
    ii : int
        Zero-based machine (output column) index.
    nclusters : int
        Number of clusters used during training for this machine.
    inputtest : numpy.ndarray
        Test input feature matrix of shape (n_test_samples, n_features).
    numcols : int
        Number of features in the test input matrix.
    training_master : str
        Directory containing saved model artefacts.
    oldfolder : str
        Original working directory to restore after loading.
    pred_type : int
        "soft" or "hard" picks the mode; anything else (the callers pass 1) falls back to
        NORNE_CCR_PRED.
    deg : int
        Polynomial degree for polynomial expert models.
    experts : int
        Expert type (1 = polynomial, 2 = sparse GP, 3 = XGBoost).
    device : torch.device
        Device used for sparse GP inference.

    Returns
    -------
    numpy.ndarray
        Predicted output values for machine ii, shape (n_test_samples, 1).
    """
    experts = int(np.asarray(experts).ravel()[0])  # callers pass an int or the array from exper.mat
    nclusters = int(np.asarray(nclusters).ravel()[0])
    tm = str(training_master)
    if experts == 2:
        loaded_model = _cached(os.path.join(tm, f"Classifier_{ii}.pkl"), _load_pickle)
    else:
        loaded_model = _cached(os.path.join(tm, f"Classifier_{ii}.bin"), _load_booster)
    clfx = _cached(os.path.join(tm, f"clfx_{ii}.asv"), _load_pickle)
    clfy = _cached(os.path.join(tm, f"clfy_{ii}.asv"), _load_pickle)
    inputtest = clfx.transform(inputtest)
    P = _ccr_gate(loaded_model, inputtest, nclusters, experts)
    mode = pred_type if pred_type in ("soft", "hard") else os.environ.get("NORNE_CCR_PRED", "soft")
    soft = str(mode).lower() != "hard"
    if soft:
        P = P / np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
    else:
        P = np.eye(nclusters)[np.argmax(P, axis=1)]
    processanswer = np.zeros((inputtest.shape[0], 1))
    for i in range(nclusters):
        rows = np.where(P[:, i] > 1e-6)[0]
        expert_file = os.path.join(
            training_master,
            f"Regressor_Machine_{ii}_Cluster_{i}." + {1: "pkl", 2: "pth", 4: "pth"}.get(experts, "bin"),
        )
        if rows.size == 0 or not os.path.exists(expert_file):  # empty cluster: no expert
            continue
        f_i = _ccr_expert(ii, i, inputtest[rows], numcols, training_master, oldfolder, deg, experts, device)
        processanswer[rows] += P[rows, i : i + 1] * f_i
    return clfy.inverse_transform(processanswer)


def predict_machine11(a0, model):
    """Generate predictions from an XGBoost model.

    Parameters
    ----------
    a0 : np.ndarray
        2-D input feature array for prediction.
    model : xgb.Booster
        Trained XGBoost booster model.

    Returns
    -------
    np.ndarray
        Predicted values from the XGBoost model.
    """
    return model.predict(xgb.DMatrix(a0))


def convert_backs(rescaled_tensor, max_val, N_pr, lenwels):
    """Denormalize a tensor by multiplying each well-group slice by its max value.

    Parameters
    ----------
    rescaled_tensor : np.ndarray
        Normalized 3-D array, shape ``(N_ens, n_timesteps, lenwels * N_pr)``.
    max_val : np.ndarray
        2-D array of maximum values per well group, shape ``(N_ens, lenwels)``.
    N_pr : int
        Number of producer wells per well-group block.
    lenwels : int
        Number of well-measurement types (groups).

    Returns
    -------
    np.ndarray
        Denormalized array with same shape as `rescaled_tensor`.
    """
    C = []
    for k in range(lenwels):
        rescaled_tensorr = (
            rescaled_tensor[:, :, k * N_pr : (k + 1) * N_pr] * max_val[:, k]
        )
        C.append(rescaled_tensorr)
    return np.concatenate(C, axis=-1)


def convert_backsin(rescaled_tensor, max_val, N_pr):
    """Normalize a flat input tensor by dividing each segment by its column max.

    Parameters
    ----------
    rescaled_tensor : np.ndarray
        2-D input array containing concatenated well segments to normalize.
    max_val : np.ndarray
        2-D array of maximum values, shape ``(N_ens, n_segments)``.
    N_pr : int
        Number of producer wells; determines segment boundary sizes.

    Returns
    -------
    np.ndarray
        Concatenated normalized array with the same number of rows as input.
    """
    C = []
    Anow = rescaled_tensor[:, :N_pr]
    max_vall = max_val[:, 0]
    rescaled_tensorr = Anow / max_vall
    C.append(rescaled_tensorr)
    Anow = rescaled_tensor[:, N_pr : N_pr + 1]
    max_vall = max_val[:, 1]
    rescaled_tensorr = Anow / max_vall
    C.append(rescaled_tensorr)
    Anow = rescaled_tensor[:, N_pr + 1 : 2 * N_pr + 1]
    max_vall = max_val[:, 2]
    rescaled_tensorr = Anow / max_vall
    C.append(rescaled_tensorr)
    Anow = rescaled_tensor[:, 2 * N_pr + 1 : 3 * N_pr + 1]
    max_vall = max_val[:, 3]
    rescaled_tensorr = Anow / max_vall
    C.append(rescaled_tensorr)
    Anow = rescaled_tensor[:, 3 * N_pr + 1 : 4 * N_pr + 1]
    max_vall = max_val[:, 4]
    rescaled_tensorr = Anow / max_vall
    C.append(rescaled_tensorr)
    Anow = rescaled_tensor[:, 4 * N_pr + 1 : 4 * N_pr + 2]
    max_vall = max_val[:, 5]
    rescaled_tensorr = Anow / max_vall
    C.append(rescaled_tensorr)
    return np.concatenate(C, axis=-1)


def run_transolver(x, model):
    """Run a Transolver model over a batched 6-D input tensor in chunks.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape ``(B, steppi, nz, nx, ny, C)`` where C is channels.
    model : torch.nn.Module
        Transolver model accepting 5-D input ``(B*t, nz, nx, ny, C)`` and
        returning ``(B*t, nz, nx, ny, out_dim)``.

    Returns
    -------
    torch.Tensor
        Predicted output tensor of shape ``(B, steppi, nz, nx, ny)``.
    """
    B, steppi, nz, nx, ny, _C = x.shape

    batch_chunk_size = 2
    time_chunk_size = 3

    # Output: (B, steppi, nz, nx, ny)
    output = torch.zeros(B, steppi, nz, nx, ny, device=x.device)

    (
        (B + batch_chunk_size - 1) // batch_chunk_size
        * (steppi + time_chunk_size - 1)
        // time_chunk_size
    )
    current_chunk = 0

    for batch_start in range(0, B, batch_chunk_size):
        batch_end = min(batch_start + batch_chunk_size, B)

        for time_start in range(0, steppi, time_chunk_size):
            time_end = min(time_start + time_chunk_size, steppi)

            current_chunk += 1

            # input_chunk: (b, t, nz, nx, ny, C)
            input_chunk = x[batch_start:batch_end, time_start:time_end]
            b, t, nz_c, nx_c, ny_c, C_c = input_chunk.shape

            # Merge batch and time for TransolverModel:
            # x_5d: (b * t, nz, nx, ny, C)
            x_5d = input_chunk.view(b * t, nz_c, nx_c, ny_c, C_c)

            # model(...) returns (b * t, nz, nx, ny, out_dim)
            pred_5d = model(x_5d)

            # Remove out_dim=1 and restore (b, t, nz, nx, ny)
            pred_5d = pred_5d.squeeze(-1)
            pred_3d = pred_5d.view(b, t, nz_c, nx_c, ny_c)

            output[batch_start:batch_end, time_start:time_end] = pred_3d

            # Clean up
            del input_chunk, x_5d, pred_5d, pred_3d
            if current_chunk % 3 == 0:
                torch.cuda.empty_cache()

    return output



_DYNA_IDX = {}
_SAID = set()
_FWD_ROWS = []


def _say_once(key):
    """True the first time key is asked for, on rank 0: a method line once per run, not per call."""
    if key in _SAID or os.environ.get("RANK", "0") != "0":
        return False
    _SAID.add(key)
    return True


def _get_dyna_gpu(steppi, well_indices, field, device):
    """get_dyna on the GPU: the mean of the field over each well's completion cells, every step.
    Same cells and same equal weights as the loop (a completion k..l counts each layer once)."""
    if os.environ.get("NORNE_DYNA_GPU", "1") == "0":
        return get_dyna(steppi, well_indices, field)
    key = id(well_indices)
    if key not in _DYNA_IDX:
        I, J, K, W = [], [], [], []
        for w, lst in enumerate(well_indices.values()):
            for i_idx, j_idx, k_idx, l_idx in lst:
                for kk in range(k_idx, (l_idx + 1) if l_idx != k_idx else (k_idx + 1)):
                    I.append(i_idx); J.append(j_idx); K.append(kk); W.append(w)
        t = lambda v: torch.as_tensor(v, dtype=torch.long, device=device)  # noqa: E731
        Wt = t(W)
        cnt = torch.zeros(len(well_indices), device=device).index_add_(0, Wt, torch.ones(len(W), device=device))
        _DYNA_IDX[key] = (t(I), t(J), t(K), Wt, cnt, len(well_indices))
    I, J, K, Wt, cnt, nw = _DYNA_IDX[key]
    f = torch.as_tensor(np.asarray(field)[:steppi], dtype=torch.float64, device=device)
    v = f[:, I, J, K]                                                  # (steppi, n_cells)
    out = torch.zeros(v.shape[0], nw, dtype=torch.float64, device=device).index_add_(1, Wt, v)
    return (out / cnt.double()[None, :]).cpu().numpy()


def Forward_model_ensemble(
    N,
    x_true,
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
    active_cells_ensemble,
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
    producer_wells,
    unique_entries,
    output_variables,
    well_measurements,
    cfg,
    N_pr,
    lenwels,
    active_mask_3d,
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
):
    """Run the full forward model ensemble producing reservoir states and well rates.

    Parameters
    ----------
    N : int
        Number of ensemble members.
    x_true : dict
        Dict of input tensors keyed by property name (``'perm'``, ``'poro'``, etc.).
    steppi : int
        Number of simulation time steps.
    min_inn_fcn : float
        Minimum normalization value for the Peacemann input features.
    max_inn_fcn : float
        Maximum normalization value for the Peacemann input features.
    target_min : float
        Target minimum for denormalization of model outputs.
    target_max : float
        Target maximum for denormalization of model outputs.
    minK : float
        Minimum permeability value for denormalization.
    maxK : float
        Maximum permeability value for denormalization.
    minT : float
        Minimum time value for normalization.
    maxT : float
        Maximum time value for normalization.
    minP : float
        Minimum pressure value for denormalization.
    maxP : float
        Maximum pressure value for denormalization.
    models : dict
        Dict of loaded ``torch.nn.Module`` objects keyed by output variable name.
    device : torch.device
        Compute device for all tensor operations.
    min_out_fcn : float
        Minimum normalization scalar for the FNO Peacemann output.
    max_out_fcn : float
        Maximum normalization scalar for the FNO Peacemann output.
    Time : np.ndarray
        Time array of shape ``(N, steppi, nz, nx, ny)``.
    active_cells_ensemble : np.ndarray
        Boolean or integer mask of active grid cells (unused in body).
    Trainmoe : str
        Model type selector; ``'FNO'`` uses the FNO Peacemann path.
    num_cores : int
        Number of parallel CPU cores for mixture-of-experts prediction.
    pred_type : int
        Prediction type passed to ``PREDICTION_CCR__MACHINE``.
    oldfolder : str
        Original working directory to restore after directory changes.
    degg : int
        Polynomial degree for polynomial-regression experts.
    experts : int
        Expert type: 1 = polynomial, 2 = sparse GP, 3 = XGBoost.
    min_out_fcn2 : np.ndarray
        Per-column minimum normalization values for MOE Peacemann output.
    max_out_fcn2 : np.ndarray
        Per-column maximum normalization values for MOE Peacemann output.
    min_inn_fcn2 : np.ndarray
        Per-column minimum normalization values for MOE Peacemann input.
    max_inn_fcn2 : np.ndarray
        Per-column maximum normalization values for MOE Peacemann input.
    producer_wells : list
        List of producer well descriptors used to build well index mapping.
    unique_entries : list of tuple
        Unique well location entries ``(name, i, j, k_start, k_end)``.
    output_variables : list of str
        Names of output variables to compute (e.g. ``['PRESSURE', 'SWAT']``).
    well_measurements : list of str
        Well measurement types (e.g. ``['WOPR', 'WWPR', 'WGPR']``).
    cfg : object
        Hydra/OmegaConf configuration object with ``cfg.custom.model_type``.
    N_pr : int
        Number of producer wells.
    lenwels : int
        Number of well-measurement types.
    active_mask_3d : np.ndarray
        3-D boolean mask of active cells, shape ``(nz, nx, ny)``.
    awater : np.ndarray
        Water injection rate field, shape ``(steppi, nx, ny, nz)``.
    agas : np.ndarray
        Gas injection rate field, shape ``(steppi, nx, ny, nz)``.
    aoil : np.ndarray
        Oil production rate field, shape ``(steppi, nx, ny, nz)``.
    aqq : np.ndarray
        Total injection rate field, shape ``(steppi, nx, ny, nz)``.
    nx : int
        Grid dimension in the x-direction.
    ny : int
        Grid dimension in the y-direction.
    nz : int
        Grid dimension in the z-direction.
    minQ : float
        Minimum total injection rate for normalization.
    maxQ : float
        Maximum total injection rate for normalization.
    minQw : float
        Minimum water injection rate for normalization.
    maxQw : float
        Maximum water injection rate for normalization.
    minQg : float
        Minimum gas injection rate for normalization.
    maxQg : float
        Maximum gas injection rate for normalization.

    Returns
    -------
    dict
        Results dictionary containing predicted fields (e.g. ``'PRESSURE'``,
        ``'SWAT'``, ``'SOIL'``, ``'SGAS'``), ``'sim'`` (flattened well rates),
        and ``'ouut_p'`` (raw Peacemann model output).
    """

    # training_mode "physics": states and rates from the equations, without networks trained on data
    from physics_only import client as label_free
    if label_free.enabled(cfg):
        return label_free.forward(N, x_true, steppi, producer_wells, N_pr, active_mask_3d, cfg, output_variables)

    # Import helper functions locally to avoid circular imports
    from utils.array_utils import (
        Make_correct,
        convert_back,
        fit_operation,
        Split_Matrix,
    )
    from compare.sequential.misc_forward_enact import (
        process_data,
        get_dyna,
    )

    # ── Distributed setup ─────────────────────────────────────────────────────
    is_dist = torchdist.is_available() and torchdist.is_initialized()
    if is_dist:
        world_size = torchdist.get_world_size()
        rank = torchdist.get_rank()
    else:
        world_size = 1
        rank = 0

    # Strided sharding: rank r owns ensemble indices [r, r+W, r+2W, ...]
    indices_local = list(range(rank, N, world_size))
    N_local = len(indices_local)

    # ── Model setup ───────────────────────────────────────────────────────────
    if "PRESSURE" in output_variables:
        modelP = models["pressure"].eval()
    if "SWAT" in output_variables:
        modelS = models["saturation"].eval()
    if "SOIL" in output_variables:
        modelO = models["oil"].eval()
    if "SGAS" in output_variables:
        modelG = models["gas"].eval()
    modelPe = models["peacemann"].eval()
    # NORNE_FWD_TIMING=1: wall time of each stage of the forward (synchronised GPU), one line per call
    _tm_on = os.environ.get("NORNE_FWD_TIMING", "0") == "1"
    _tm_t = [time.time()]
    _tm_rows = []

    def _tm(name):
        if _tm_on:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            _now = time.time()
            _tm_rows.append(f"{name} {_now - _tm_t[0]:.2f}")
            _tm_t[0] = _now

    # ── All report steps from the 10 trained ones (NORNE_AR_ANCHORS, 2026-12-12) ─────────────
    # The surrogate predicts only the anchor steps (the trained ones, the same dT as in training);
    # the well inputs (per-well means, mean pressure, time) are then interpolated in time to every
    # report step and the well model gives rates at all of them.  A mean over well cells and a linear
    # interpolation in time commute, so this equals interpolating the 3-D fields, without holding
    # (members x 247 x 113,344) arrays: that ran out of host memory in the 200-member HM.
    _anc0 = os.environ.get("NORNE_AR_ANCHORS", "").strip()
    _anc = sorted({int(v) for v in _anc0.split(",") if v.strip()}) if _anc0 else []
    _anc = [t for t in _anc if 0 <= t < steppi]
    _compact = bool(_anc) and len(_anc) < steppi
    if _compact:
        _steppi_full = steppi
        _days_full = np.asarray(Time)[0, :, 0, 0, 0].astype(np.float64)   # days (Time is not scaled yet)
        _TimeF = (_days_full / float(np.ravel(maxT)[0]))[None, :, None, None, None]
        Time = np.asarray(Time)[:, _anc]
        agas, awater = np.asarray(agas)[_anc], np.asarray(awater)[_anc]
        aoil, aqq = np.asarray(aoil)[_anc], np.asarray(aqq)[_anc]
        steppi = len(_anc)
        if _say_once("compact"):
            # logger.info(f"  surrogate on the {steppi} trained report steps; the well inputs are "
            #             f"interpolated in time to all {_steppi_full}")
            # _FWD_ROWS.append(("state networks", f"the {steppi} trained report steps"))
            # the out-of-time restart adds anchors past the last trained step: count them apart
            _ntr = len([v for v in os.environ.get("NORNE_WELL_ANCHORS", "").split(",") if v.strip()]) or steppi
            _ntr = min(_ntr, steppi)
            _FWD_ROWS.append(("state networks", f"the {_ntr} trained report steps"
                              + (f" + {steppi - _ntr} restart steps past the last" if steppi > _ntr else "")))
            _FWD_ROWS.append(("well inputs", f"interpolated in time to all {_steppi_full} report steps"))

    _IW = {}

    def _to_all_steps(arr):
        """(A, ...) at the anchors -> (all steps, ...), linear in time (held after the last)."""
        # xa = _days_full[_anc]
        # out = np.empty((_steppi_full,) + arr.shape[1:], dtype=np.float64)
        # flat = arr.reshape(arr.shape[0], -1)
        # o2 = out.reshape(_steppi_full, -1)
        # for c in range(flat.shape[1]):
        #     o2[:, c] = np.interp(_days_full, xa, flat[:, c])
        # return out
        # the same np.interp weights as one (all steps x anchors) matrix: one product, no cell loop
        if "W" not in _IW:
            A = len(_anc)
            _IW["W"] = np.stack([np.interp(_days_full, _days_full[_anc], np.eye(A)[j]) for j in range(A)], axis=1)
        flat = np.asarray(arr, dtype=np.float64).reshape(arr.shape[0], -1)
        return (_IW["W"] @ flat).reshape((_steppi_full,) + arr.shape[1:])

    # ── Local result tensors (only this rank's slice) ─────────────────────────
    if "PRESSURE" in output_variables:
        pressure_local = torch.zeros(N_local, steppi, nz, nx, ny, device=device, dtype=torch.float32)
    if "SWAT" in output_variables:
        swater_local = torch.zeros(N_local, steppi, nz, nx, ny, device=device, dtype=torch.float32)
    if "SOIL" in output_variables:
        soil_local = torch.zeros(N_local, steppi, nz, nx, ny, device=device, dtype=torch.float32)
    if "SGAS" in output_variables:
        sgas_local = torch.zeros(N_local, steppi, nz, nx, ny, device=device, dtype=torch.float32)

    # ── Build local Q/Qg/Qw/Qo for this rank's ensemble slice ─────────────────
    Qg_local = torch.zeros(N_local, steppi, nz, nx, ny, device=device, dtype=torch.float32)
    Qw_local = torch.zeros(N_local, steppi, nz, nx, ny, device=device, dtype=torch.float32)
    Qo_local = torch.zeros(N_local, steppi, nz, nx, ny, device=device, dtype=torch.float32)
    Q_local  = torch.zeros(N_local, steppi, nz, nx, ny, device=device, dtype=torch.float32)

    Qg1 = torch.zeros(N_local, steppi, nx, ny, nz, device=device, dtype=torch.float32)
    Qw1 = torch.zeros(N_local, steppi, nx, ny, nz, device=device, dtype=torch.float32)
    Qo1 = torch.zeros(N_local, steppi, nx, ny, nz, device=device, dtype=torch.float32)
    Q1  = torch.zeros(N_local, steppi, nx, ny, nz, device=device, dtype=torch.float32)

    agas   = torch.from_numpy(agas).to(device, dtype=torch.float32)
    awater = torch.from_numpy(awater).to(device, dtype=torch.float32)
    aoil   = torch.from_numpy(aoil).to(device, dtype=torch.float32)
    aqq    = torch.from_numpy(aqq).to(device, dtype=torch.float32)

    for i in range(N_local):
        Qg1[i] = agas
        Qw1[i] = awater
        Qo1[i] = aoil
        Q1[i]  = aqq

    for i in range(nz):
        Qw_local[:, :, i, :, :] = Qw1[:, :, :, :, i]
        Qg_local[:, :, i, :, :] = Qg1[:, :, :, :, i]
        Qo_local[:, :, i, :, :] = Qo1[:, :, :, :, i]
        Q_local[:,  :, i, :, :] = Q1[:,  :, :, :, i]

    del Qg1, Qw1, Qo1, Q1

    # Normalize flow rates
    if not torch.is_tensor(maxQ):
        maxQ = torch.tensor(maxQ, device=device, dtype=torch.float32)
    if not torch.is_tensor(maxQg):
        maxQg = torch.tensor(maxQg, device=device, dtype=torch.float32)
    if not torch.is_tensor(maxQw):
        maxQw = torch.tensor(maxQw, device=device, dtype=torch.float32)

    # as training (seq_misc_operation_1.py): rates <= 0 (the producer completions' -1 flags) are 0 before
    # scaling, so they become 0.1 below like every closed cell (2026-12-14: inference kept the flags,
    # ~0 against training's 0.1 on the producer cells)
    # Q_local  = torch.clamp(Q_local,  min=0.0)
    # Qg_local = torch.clamp(Qg_local, min=0.0)
    # Qw_local = torch.clamp(Qw_local, min=0.0)
    # rates below 1e-3 sm3/day are shut too: the summary reports a shut injector as ~1e-11..1e-9 where the
    # training data holds exactly 0 (real injection rates are >= ~100 sm3/day)
    Q_local  = torch.where(Q_local  < 1e-3, torch.zeros_like(Q_local),  Q_local)
    Qg_local = torch.where(Qg_local < 1e-3, torch.zeros_like(Qg_local), Qg_local)
    Qw_local = torch.where(Qw_local < 1e-3, torch.zeros_like(Qw_local), Qw_local)
    Q_local  = Q_local  / maxQ
    Qg_local = Qg_local / maxQg
    Qw_local = Qw_local / maxQw
    Q_local[Q_local == 0]   = 0.1
    Qw_local[Qw_local == 0] = 0.1
    Qg_local[Qg_local == 0] = 0.1

    # ── Time setup ────────────────────────────────────────────────────────────
    Timeafter = Time
    Timebefore = np.zeros_like(Timeafter)
    Timebefore[:, 1:, :, :, :] = Timeafter[:, :-1, :, :, :]
    dt = Timeafter - Timebefore
    dt = dt / maxT
    Time = Time / maxT
    dt_full = torch.from_numpy(dt).to(device, dtype=torch.float32)
    t_full  = torch.from_numpy(Time).to(device, dtype=torch.float32)

    input_keys = [
        "perm", "poro", "pini", "sini", "sgini", "soini",
        "fault", "Q", "Qg", "Qw", "dt", "t",
    ]

    # _anch = os.environ.get("NORNE_AR_ANCHORS", "").strip()
    _anch = "" if _compact else os.environ.get("NORNE_AR_ANCHORS", "").strip()
    _ar_steps = sorted({int(v) for v in _anch.split(",") if v.strip()}) if _anch else list(range(steppi))
    _ar_steps = [t for t in _ar_steps if 0 <= t < steppi] or list(range(steppi))
    _t_days = np.asarray(Timeafter)[0, :, 0, 0, 0].astype(np.float64)
    _ar_dt, _tp = {}, 0.0
    for t in _ar_steps:  # dT of each jump, from the previous anchor (0 before the first)
        _ar_dt[t] = torch.tensor(max(_t_days[t] - _tp, 1e-6) / float(np.asarray(maxT, dtype=np.float64).ravel()[0]), device=device, dtype=torch.float32)
        _tp = _t_days[t]
    _anchored = len(_ar_steps) < steppi
    if _anchored and logger is not None:
        logger.info(f"  state networks step between {len(_ar_steps)} anchor report steps "
                    f"(dT {np.diff(np.r_[0.0, _t_days[_ar_steps]]).min():.0f} to "
                    f"{np.diff(np.r_[0.0, _t_days[_ar_steps]]).max():.0f} days); the other "
                    f"{steppi - len(_ar_steps)} steps are interpolated in time")

    def _fill_between_anchors(arr, init):
        """arr (n, steppi, ...) holds the anchors; fill the rest linearly in time (init at day 0)."""
        if not _anchored:
            return arr
        ta = np.r_[0.0, _t_days[_ar_steps]]
        for t in range(steppi):
            if t in _ar_dt:
                continue
            j = int(np.searchsorted(ta, _t_days[t], side="right"))
            j = min(max(j, 1), len(ta) - 1)
            t0, t1 = ta[j - 1], ta[j]
            w = float(np.clip((_t_days[t] - t0) / max(t1 - t0, 1e-9), 0.0, 1.0))
            a0 = init if j == 1 else arr[:, _ar_steps[j - 2]]
            a1 = arr[:, _ar_steps[j - 1]]
            arr[:, t] = (1.0 - w) * a0 + w * a1
        return arr

    # ── Autoregressive forwarding, NORNE_INFER_BATCH members per FNO call ─────
    # Members are independent, so a chunk of B of this rank's members goes through each
    # head in one call (B x fewer kernel launches; the FNO is batch-wise, so the result is
    # the same as one member at a time).  NORNE_INFER_BATCH=1 restores the old loop.
    B = max(1, int(os.environ.get("NORNE_INFER_BATCH", "8")))
    for c0 in range(0, N_local, B):
        loc = list(range(c0, min(c0 + B, N_local)))
        glob = [indices_local[k] for k in loc]
        nb = len(loc)
        perm_sample  = x_true["perm"][glob]
        poro_sample  = x_true["poro"][glob]
        Q_sample     = Q_local[loc]
        Qg_sample    = Qg_local[loc]
        Qw_sample    = Qw_local[loc]
        fault_sample = x_true["fault"][glob]
        pbefore  = x_true["pini"][glob]
        swbefore = x_true["sini"][glob]
        sgbefore = x_true["sgini"][glob]
        sobefore = x_true["soini"][glob]

        # for t in range(steppi):
        #     dt_in = dt_full[0, t, 0, 0, 0] * torch.ones_like(perm_sample, device=device)
        #     t_in  = t_full[0, t, 0, 0, 0] * torch.ones_like(perm_sample, device=device)
        # NORNE_AR_ANCHORS (set by inference.py in the all-steps run): the state networks step only
        # between these report steps (the trained ones, so the same dT as in training); the states at
        # the other steps are interpolated in time afterwards (_fill_between_anchors below).
        # NORNE_T_SHIFT_DAYS (time-shift test for forecasting past the last trained day, 2026-12-12):
        # the state networks' absolute-time input moved back by that many days (not below 0); dT and the
        # rest unchanged.  If the rates barely change, the networks do not lean on absolute time and a
        # forecast past day 3312 can step with time shifted back into the trained range.
        _tshift = float(os.environ.get("NORNE_T_SHIFT_DAYS", "0") or 0) / float(np.ravel(maxT)[0])
        _tafter = float(os.environ.get("NORNE_T_SHIFT_AFTER_DAYS", "0") or 0) / float(np.ravel(maxT)[0])
        _trs = float(os.environ.get("NORNE_OOT_RESTART_DAY", "0") or 0) / float(np.ravel(maxT)[0])
        for t in _ar_steps:
            dt_in = _ar_dt[t] * torch.ones_like(perm_sample, device=device)
            # t_in  = t_full[0, t, 0, 0, 0] * torch.ones_like(perm_sample, device=device)
            # t_in  = torch.clamp(t_full[0, t, 0, 0, 0] - _tshift, min=0.0) * torch.ones_like(perm_sample, device=device)
            # NORNE_T_SHIFT_AFTER_DAYS (out-of-time test): the shift only for steps past that day (3312, the
            # last trained day), so the forecast steps sit back inside the trained time range; earlier steps as trained
            _sh = _tshift if (_tafter <= 0 or float(t_full[0, t, 0, 0, 0]) > _tafter) else 0.0
            t_in  = torch.clamp(t_full[0, t, 0, 0, 0] - _sh, min=0.0) * torch.ones_like(perm_sample, device=device)
            # NORNE_OOT_RESTART_DAY (out-of-time restart, 2026-12-13): past that day (the last trained one) the
            # run restarts from its states: T = 0 there, the time input is the restart clock t - day
            # NORNE_OOT_CLOCK: restart (t - day, T = 0 at the restart), hold (the time input stays at the restart
            # day, the last trained time: dT and the previous state drive the step), absolute (t, extrapolated)
            if _trs > 0 and float(t_full[0, t, 0, 0, 0]) > _trs + 1e-9:
                _clk = os.environ.get("NORNE_OOT_CLOCK", "hold").strip()
                if _clk == "restart":
                    t_in = (t_full[0, t, 0, 0, 0] - _trs) * torch.ones_like(perm_sample, device=device)
                elif _clk == "hold":
                    t_in = _trs * torch.ones_like(perm_sample, device=device)
            temp = {
                "perm":  perm_sample, "poro":  poro_sample,
                "pini":  pbefore,     "sini":  swbefore,
                "sgini": sgbefore,    "soini": sobefore,
                "fault": fault_sample,
                "Q":     Q_sample[:,  t : t + 1, :, :, :],
                "Qg":    Qg_sample[:, t : t + 1, :, :, :],
                "Qw":    Qw_sample[:, t : t + 1, :, :, :],
                "dt":    dt_in, "t": t_in,
            }

            with torch.no_grad():
                if cfg.custom.model_type == "FNO":
                    tensors = [v for v in temp.values() if isinstance(v, torch.Tensor)]
                    if not tensors:
                        raise ValueError("No valid input tensors found for the model!")
                    input_tensor = torch.cat(tensors, dim=1)
                else:
                    vars_for_cat = [temp[key].unsqueeze(-1) for key in input_keys]
                    input_tensor = torch.cat(vars_for_cat, dim=-1)

                if cfg.custom.model_type == "FNO":
                    if "PRESSURE" in output_variables and modelP is not None:
                        pafter  = torch.clamp(modelP(input_tensor),  0.0, 1.0)
                    if "SWAT"     in output_variables and modelS is not None:
                        swafter = torch.clamp(modelS(input_tensor),  0.0, 1.0)
                    if "SOIL"     in output_variables and modelO is not None:
                        soafter = torch.clamp(modelO(input_tensor),  0.0, 1.0)
                    if "SGAS"     in output_variables and modelG is not None:
                        sgafter = torch.clamp(modelG(input_tensor),  0.0, 1.0)
                else:
                    if "PRESSURE" in output_variables and modelP is not None:
                        pafter  = torch.clamp(run_transolver(input_tensor, modelP), 0.0, 1.0)
                    if "SWAT"     in output_variables and modelS is not None:
                        swafter = torch.clamp(run_transolver(input_tensor, modelS), 0.0, 1.0)
                    if "SOIL"     in output_variables and modelO is not None:
                        soafter = torch.clamp(run_transolver(input_tensor, modelO), 0.0, 1.0)
                    if "SGAS"     in output_variables and modelG is not None:
                        sgafter = torch.clamp(run_transolver(input_tensor, modelG), 0.0, 1.0)

            # NORNE_DUMP_INPUTS=<dir> (debug, 2026-12-14): the network input and the pressure output of every
            # step for the first member of the chunk, to compare with train.py's NORNE_EVAL_ONLY rollout
            if os.environ.get("NORNE_DUMP_INPUTS"):
                np.save(os.path.join(os.environ["NORNE_DUMP_INPUTS"], f"infer_in_{t}.npy"), input_tensor[:1].float().cpu().numpy())
                np.save(os.path.join(os.environ["NORNE_DUMP_INPUTS"], f"infer_p_{t}.npy"), pafter[:1].float().cpu().numpy())
            # Store this step for the chunk's local slots, feed back as next-step state
            if "PRESSURE" in output_variables and modelP is not None:
                puse = pafter[:nb, 0]
                pressure_local[loc, t] = puse
                pbefore = puse[:, None]
            if "SWAT" in output_variables and modelS is not None:
                swuse = swafter[:nb, 0]
                swater_local[loc, t] = swuse
                swbefore = swuse[:, None]
            if "SOIL" in output_variables and modelO is not None:
                souse = soafter[:nb, 0]
                # NORNE_OIL_FROM (2026-12-15): "head" = the oil network's output (default so far); "derived" =
                # 1 - Sw - Sg from this step's water and gas, as NVRS-CUDA defines oil and as the well models and
                # the oil network were trained; it also feeds the next restart step
                # if os.environ.get("NORNE_OIL_FROM", "head").strip() == "derived" and "swafter" in locals() and "sgafter" in locals():
                # 2026-12-15: 1 - Sw - Sg is the default (won out of time on the 10 held-out members, oil_pick.py);
                # NORNE_OIL_FROM=head brings back the oil network's output
                if os.environ.get("NORNE_OIL_FROM", "derived").strip() == "derived" and "swafter" in locals() and "sgafter" in locals():
                    souse = torch.clamp(1.0 - swafter[:nb, 0] - sgafter[:nb, 0], 0.0, 1.0)
                soil_local[loc, t] = souse
                sobefore = souse[:, None]
            if "SGAS" in output_variables and modelG is not None:
                sguse = sgafter[:nb, 0]
                sgas_local[loc, t] = sguse
                sgbefore = sguse[:, None]

    # ─────────────────────────────────────────────────────────────────────────
    # Hybrid per-well source mask for Trainmoe == "BOTH".
    # Length 66: 0..21 = WOPR, 22..43 = WWPR, 44..65 = WGPR.
    # Convention: 0 = CCR, 1 = FNO.
    # ─────────────────────────────────────────────────────────────────────────
    _HYBRID_SOURCE_MASK = np.array([
        # WOPR (0..21)
        0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0,
        # WWPR (22..43)
        0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0,
        # WGPR (44..65)
        0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0,
    ], dtype=np.int32)

    def _assemble_hybrid_per_well(ouut_fno, ouut_ccr):
        """Assemble a hybrid (B, T, 66) by per-well source assignment."""
        assert ouut_fno.shape == ouut_ccr.shape, \
            f"FNO/CCR shapes differ: {ouut_fno.shape} vs {ouut_ccr.shape}"
        assert ouut_fno.shape[-1] == _HYBRID_SOURCE_MASK.size, (
            f"Last dim is {ouut_fno.shape[-1]} but the hybrid mask has "
            f"{_HYBRID_SOURCE_MASK.size} entries; they must match."
        )
        pick_fno = _HYBRID_SOURCE_MASK.reshape(1, 1, -1).astype(bool)
        return np.where(pick_fno, ouut_fno, ouut_ccr)

    if _anchored:  # the report steps between anchors, per member, from the initial state at day 0
        _ini = {"PRESSURE": "pini", "SWAT": "sini", "SOIL": "soini", "SGAS": "sgini"}
        _loc_arr = {"PRESSURE": "pressure_local", "SWAT": "swater_local",
                    "SOIL": "soil_local", "SGAS": "sgas_local"}
        for _k, _nm in _loc_arr.items():
            if _k in output_variables and _nm in locals():
                _init = x_true[_ini[_k]][list(indices_local)][:, 0]
                _fill_between_anchors(locals()[_nm], _init)

    # ── All-gather strided slices back into full (N, ...) arrays ─────────────
    def _gather_strided(local_t, full_N):
        """All-gather strided slices and reorder into the original layout."""
        if not is_dist or world_size == 1:
            return local_t

        max_local = (full_N + world_size - 1) // world_size
        pad_amount = max_local - local_t.shape[0]
        if pad_amount > 0:
            pad = torch.zeros(pad_amount, *local_t.shape[1:],
                              device=local_t.device, dtype=local_t.dtype)
            local_padded = torch.cat([local_t, pad], dim=0)
        else:
            local_padded = local_t

        local_padded = local_padded.contiguous()
        gathered = [torch.zeros_like(local_padded) for _ in range(world_size)]
        torchdist.all_gather(gathered, local_padded)

        full = torch.zeros(full_N, *local_t.shape[1:],
                           device=local_t.device, dtype=local_t.dtype)
        for r in range(world_size):
            r_indices = list(range(r, full_N, world_size))
            for j, idx in enumerate(r_indices):
                full[idx] = gathered[r][j]
        return full

    if "PRESSURE" in output_variables:
        pressure = _gather_strided(pressure_local, N)
    if "SWAT" in output_variables:
        swater = _gather_strided(swater_local, N)
    if "SOIL" in output_variables:
        soil = _gather_strided(soil_local, N)
    if "SGAS" in output_variables:
        sgas = _gather_strided(sgas_local, N)

    if is_dist:
        torchdist.barrier()

    _tm("states_gpu")
    # ── Convert to numpy & post-process ──────────────────────────────────────
    if "PRESSURE" in output_variables:
        pressure = pressure.detach().cpu().numpy()
        pressure = Make_correct(pressure)
        pressure = convert_back(pressure, target_min, target_max, minP, maxP)
        pressure = np.clip(pressure, a_min=0, a_max=None)

    if "SWAT" in output_variables:
        swater = swater.detach().cpu().numpy()
        swater = Make_correct(swater)
        swater = np.clip(swater, 0, 1)

    if "SGAS" in output_variables:
        sgas = sgas.detach().cpu().numpy()
        sgas = Make_correct(sgas)
        sgas = np.clip(sgas, 0, 1)

    if "SOIL" in output_variables:
        soil = soil.detach().cpu().numpy()
        soil = Make_correct(soil)
        soil = np.clip(soil, 0, 1)

    perm = convert_back(
        x_true["perm"].detach().cpu().numpy(), target_min, target_max, minK, maxK
    )
    perm = Make_correct(perm)

    # actnum lists the layers from the top, the fields from the bottom
    active_mask_3d = np.asarray(active_mask_3d)[None, None, :, :, ::-1]
    resultss = {}

    if "PRESSURE" in output_variables:
        resultss["PRESSURE"] = pressure * active_mask_3d
    if "SWAT" in output_variables:
        resultss["SWAT"]     = swater * active_mask_3d
    if "SOIL" in output_variables:
        resultss["SOIL"]     = soil * active_mask_3d
    if "SGAS" in output_variables:
        resultss["SGAS"]     = sgas * active_mask_3d
    # NORNE_DUMP_STATES (out-of-time test, 2026-12-15): the unmasked fields too, the ones the well models read
    # below (presure_use = pressure[i]), so the test scores the well models on what the chain feeds them.
    # Off unless set; nothing else changes.
    if os.environ.get("NORNE_DUMP_STATES", "").strip():
        for _k, _a in (("PRESSURE", pressure), ("SWAT", swater), ("SOIL", soil), ("SGAS", sgas)):
            resultss["RAW_" + _k] = np.asarray(_a, np.float32)

    if _compact:
        _big = N * _steppi_full * int(np.prod(np.asarray(active_mask_3d).shape)) * 4 * 4
        if _big < 6e9:  # a few members (compare, best / mean member): the fields at every step too
            # (in memory only: every save to disk keeps the 10 trained steps, utils/fields_10.py)
            # for _k in ("PRESSURE", "SWAT", "SOIL", "SGAS"):
            for _k in ("PRESSURE", "SWAT", "SOIL", "SGAS", "RAW_PRESSURE", "RAW_SWAT", "RAW_SOIL", "RAW_SGAS"):
                if _k in resultss:
                    _a = resultss[_k]
                    resultss[_k] = np.stack([_to_all_steps(_a[m]) for m in range(_a.shape[0])]).astype(np.float32)
        elif _say_once("fields"):
            # logger.info(f"  {N} members: the 3-D fields are kept at the {steppi} trained steps "
            #             f"(all {_steppi_full} would need {_big / 1e9:.0f} GB); rates at all {_steppi_full}")
            _FWD_ROWS.append(("3-D fields kept", f"at the {steppi} trained steps (all {_steppi_full} "
                                                 f"would need {_big / 1e9:.0f} GB per {N} members)"))

    _tm("fields_cpu")
    # ── Decide which Peacemann inputs need to be built ───────────────────────
    # "LSTM" (NVRS-CUDA resopt): the LSTM well model on the same inputs as the 1-D FNO
    # "HYBRID": the best well model per quantity (WOPR, WWPR, WGPR) of the 12-way competition
    # (runs/norne_wf/well_models_110/well_model_choice.json, utils/well_hybrid.py)
    run_fno = Trainmoe in ("FNO", "BOTH", "LSTM", "HYBRID")
    modelPl = models.get("peacemann_lstm") if Trainmoe == "LSTM" else None
    if Trainmoe == "LSTM" and modelPl is None:
        raise ValueError("Train_Moe = LSTM needs models['peacemann_lstm'] (train_well_lstm.py)")
    run_ccr = Trainmoe in ("MoE", "BOTH")

    n_chan = (N_pr * 4) + 2
    well_indices = process_data(unique_entries)
    # NVRS-CUDA resopt (2026-12-07): the producers in the order of the labels (WOPR, WWPR, WGPR
    # columns follow producer_wells), not first-COMPDAT order, so input well j is output well j
    _order = [w[-1] for w in producer_wells]
    well_indices = {n: well_indices[n] for n in _order if n in well_indices}

    # Allocate full and local per-rank input tensors only for the model(s) we run.
    innn_fno_full = innn_ccr_full = None
    _S_out = steppi
    if _compact:
        _S_out = _steppi_full
        steppi_states = steppi
    # the allocations below are for the well model's steps (all report steps when compact)
    _steppi_keep = steppi
    steppi = _S_out
    # the per-well head also reads well-cell pressure and the controls: 5 n more columns, built
    # below as in training (utils/well_extras.py); every other well model reads the first n_chan
    from utils.well_extras import extras_on as _xon, N_EXTRA as _NX
    _extras = run_fno and _xon()
    n_chan_fno = n_chan + (_NX * N_pr if _extras else 0)
    if run_fno:
        # innn_fno_full  = np.zeros((N, n_chan, steppi))
        # innn_fno_local = (np.zeros((N_local, n_chan, steppi))
        #                   if N_local > 0
        #                   else np.zeros((0, n_chan, steppi)))
        innn_fno_full  = np.zeros((N, n_chan_fno, steppi))
        innn_fno_local = (np.zeros((N_local, n_chan_fno, steppi))
                          if N_local > 0
                          else np.zeros((0, n_chan_fno, steppi)))
    if run_ccr:
        innn_ccr_full  = np.zeros((N, steppi, n_chan))
        innn_ccr_local = (np.zeros((N_local, steppi, n_chan))
                          if N_local > 0
                          else np.zeros((0, steppi, n_chan)))

    # ── Build Peacemann inputs (shard across ranks) ──────────────────────────
    for local_idx, i in enumerate(indices_local):
        permuse = perm[i, 0, :, :, :]
        mean_big = []
        for indices_list in well_indices.values():
            values = [
                permuse[i_idx, j_idx, k_idx]
                if k_idx == l_idx
                else permuse[i_idx, j_idx, k_idx : l_idx + 1]
                for i_idx, j_idx, k_idx, l_idx in indices_list
            ]
            mean_big.append(np.mean(values))
        permxx       = np.tile(mean_big, (_steppi_keep, 1))
        presure_use  = pressure[i, :, :, :, :]
        gas_use      = sgas[i, :, :, :, :]
        water_use    = swater[i, :, :, :, :]
        oil_use      = soil[i, :, :, :, :]
        Time_usee    = Time[i, :, :, :, :]
        # a3 = get_dyna(steppi, well_indices, water_use)
        # a2 = get_dyna(steppi, well_indices, gas_use)
        # a5 = get_dyna(steppi, well_indices, oil_use)
        # the same per-well means in one GPU gather (NORNE_DYNA_GPU=0: the loop above)
        a3 = _get_dyna_gpu(_steppi_keep, well_indices, water_use, device)
        a2 = _get_dyna_gpu(_steppi_keep, well_indices, gas_use, device)
        a5 = _get_dyna_gpu(_steppi_keep, well_indices, oil_use, device)
        a1 = np.zeros((_steppi_keep, 1))
        a4 = np.zeros((_steppi_keep, 1))
        for k in range(_steppi_keep):
            a1[k, 0] = np.mean(presure_use[k, :, :, :])
            # a4[k, 0] = Time_usee[k, :, :, :][0, 0, 0]  (Time is t / maxT here: divided twice below)
            # time in days, as the well models were trained (Get_data_FFNN, then / max_inn_fcn)
            a4[k, 0] = Time_usee[k, :, :, :][0, 0, 0] * float(np.ravel(maxT)[0])
        inn1 = np.hstack((permxx, a1, a5, a2, a3, a4))   # shape (steppi, n_chan)
        if _extras:  # well-cell pressure (as So / Sg / Sw) and the controls at each row's report step
            from utils.well_extras import well_pressure as _wpr, controls as _wctl, steps_of_days as _wsd
            _pw = _wpr(presure_use[:_steppi_keep], well_indices,
                       lambda T, wi, f: _get_dyna_gpu(T, wi, f, device))
            _rd = _days_full if _compact else a4[:, 0]
            try:
                from hydra.utils import to_absolute_path as _tap2
                _deck = _tap2(cfg.custom.DECK)
            except Exception:
                _deck = None
            _ext1 = (_to_all_steps(_pw) if _compact else _pw, _wctl(_wsd(_rd, _deck), list(well_indices), _deck))
        if _compact:  # anchors -> every report step; the time column is the exact day
            inn1 = _to_all_steps(inn1)
            inn1[:, -1] = _days_full
            # out-of-time restart: the well model's time input held at the restart day (its trained range)
            _trd = float(os.environ.get("NORNE_OOT_RESTART_DAY", "0") or 0)
            if _trd > 0:
                inn1[:, -1] = np.minimum(inn1[:, -1], _trd)

        # Build each model's input independently. Each uses its own normalization.
        if run_fno:
            inn1_fno = fit_operation(inn1, target_min, target_max,
                                     min_inn_fcn, max_inn_fcn)
            # innn_fno_local[local_idx, :, :] = inn1_fno.T   # (n_chan, steppi)
            if _extras:
                inn1_fno = np.hstack([inn1_fno, _ext1[0], _ext1[1]])
            innn_fno_local[local_idx, :, :] = inn1_fno.T   # (n_chan_fno, steppi)
        if run_ccr:
            inn1_ccr = fit_operation(inn1, target_min, target_max,min_inn_fcn, max_inn_fcn)
            innn_ccr_local[local_idx, :, :] = inn1_ccr     # (steppi, n_chan)

    # Gather input tensors from all ranks
    if run_fno:
        if is_dist and world_size > 1:
            t = torch.from_numpy(innn_fno_local).to(device).contiguous()
            innn_fno_full = _gather_strided(t, N).detach().cpu().numpy()
        else:
            innn_fno_full = innn_fno_local

    if run_ccr:
        if is_dist and world_size > 1:
            t = torch.from_numpy(innn_ccr_local).to(device).contiguous()
            innn_ccr_full = _gather_strided(t, N).detach().cpu().numpy()
        else:
            innn_ccr_full = innn_ccr_local

    _tm("well_inputs")
    # ── Peacemann forward (FNO, MoE, or BOTH) ────────────────────────────────
    ouut_fno = None
    ouut_ccr = None

    if Trainmoe == "HYBRID":
        from utils.well_hybrid import get_hybrid
        _rk = [x_true.get(k) for k in ("_rock_k", "_rock_p", "_rock_f")]
        # member-first in the ensemble dict -> (cells, n) and (53, n), as well_hybrid reads them
        _rock = None if any(v is None for v in _rk) else tuple(np.asarray(v).T for v in _rk)
        # ouut_hyb = get_hybrid(device).predict(np.transpose(innn_fno_full, (0, 2, 1)), modelPe, _rock)
        _hy = get_hybrid(device)
        _flds = None
        if _hy.needs_fields():  # the analytical well model reads the fields (bar, fractions, mD)
            _dd = np.asarray(Time)[0, :, 0, 0, 0].astype(np.float64)
            if _compact:  # Time holds the anchors here: days, or days / maxT once scaled
                _dd = _days_full[_anc]
            elif _dd.max() <= 1.0 + 1e-9:
                _dd = _dd * float(np.ravel(maxT)[0])
            _flds = {"perm": np.asarray(perm)[:, 0], "P": pressure, "SW": swater, "SG": sgas, "days": _dd,
                     "days_out": (_days_full if _compact else None)}
            try:  # the run's deck folder (simulator_data_oot for a forecast past the history)
                from hydra.utils import to_absolute_path as _tap
                _flds["sim_dir"] = _tap(cfg.custom.file_location)
            except Exception:
                pass
        ouut_hyb = _hy.predict(np.transpose(innn_fno_full, (0, 2, 1)), modelPe, _rock, fields=_flds)
        run_fno = False

    # ── FNO Peacemann (every rank processes its slice, then gather) ──────────
    if run_fno:
        innn_fno_t = torch.from_numpy(innn_fno_full).to(device, torch.float32)
        ouut_local = []
        # the 1-D well inputs are small: 256 members per call (member-wise models, same result)
        for c0 in range(0, N_local, 256):
            temp = innn_fno_t[indices_local[c0:c0 + 256]]   # (b, n_chan, steppi)
            with torch.no_grad():
                if modelPl is not None:  # (b, steppi, n_chan) -> (b, steppi, 66) -> (b, 66, steppi)
                    # out1 = (modelPl(temp.transpose(1, 2)).transpose(1, 2)).detach().cpu().numpy() * rate_scale_on_axis(max_out_fcn, 1, 3)
                    # the LSTM reads the 4 n + 2 columns only (the extras are the per-well FNO's)
                    out1 = (modelPl(temp[:, :n_chan].transpose(1, 2)).transpose(1, 2)).detach().cpu().numpy() * rate_scale_on_axis(max_out_fcn, 1, 3)
                else:
                    out1 = modelPe(temp).detach().cpu().numpy() * rate_scale_on_axis(max_out_fcn, 1, 3)
            ouut_local.append(out1)
        if len(ouut_local) > 0:
            ouut_local_arr = np.vstack(ouut_local)
        else:
            ouut_local_arr = np.zeros((0, 3 * N_pr, steppi))
            
        if is_dist and world_size > 1:
            ouut_local_t = torch.from_numpy(ouut_local_arr).to(device).contiguous()
            gathered = _gather_strided(ouut_local_t, N)
            ouut_fno = gathered.detach().cpu().numpy()
        else:
            ouut_fno = ouut_local_arr

        ouut_fno = np.transpose(ouut_fno, (0, 2, 1))     # (B, T, 66)
        ouut_fno[ouut_fno <= 0] = 0

    # ── CCR/MoE Peacemann (every rank runs it locally — no broadcast needed) ─
    if run_ccr:
        useq = lenwels * N_pr
        innn_flat = np.vstack(innn_ccr_full)
        cluster_all = sio.loadmat(
            to_absolute_path("../ML_MACHINE/clustersizescost.mat")
        )["cluster"]
        cluster_all = np.reshape(cluster_all, (-1, 1), "F")
        # in this process, on the GPU, with the machines cached (_CCR_CACHE) and 8 threads: no
        # worker processes reloading every machine from disk on each call (5.4 s -> 0.6 s for 240
        # rows, same numbers).  The random-forest gate (experts 2) changes directory: serial there.
        from concurrent.futures import ThreadPoolExecutor
        _ccr_dir = to_absolute_path("../ML_MACHINE")
        _one = lambda ib: PREDICTION_CCR__MACHINE(
            ib, int(cluster_all[ib, 0]), innn_flat, innn_flat.shape[1], _ccr_dir,
            oldfolder, pred_type, degg, experts, device)
        _warm_linalg(device)
        with ThreadPoolExecutor(1 if int(np.asarray(experts).ravel()[0]) == 2 else 8) as _pool:
            ies = list(_pool.map(_one, range(useq)))
        ouut_ccr = np.array(Split_Matrix(np.hstack(ies), N))
        ouut_ccr = ouut_ccr * rate_scale_on_axis(max_out_fcn, 2, 3)
        ouut_ccr[ouut_ccr <= 0] = 0
    _tm("well_model")
    # ── Decide the final ouut_p ───────────────────────────────────────────────
    if Trainmoe in ("FNO", "LSTM"):
        ouut_p = ouut_fno

    elif Trainmoe == "HYBRID":
        ouut_p = ouut_hyb

    elif Trainmoe == "MoE":
        ouut_p = ouut_ccr

    elif Trainmoe == "BOTH":
        ouut_p = _assemble_hybrid_per_well(ouut_fno, ouut_ccr)
        if rank == 0:
            n_fno = int((_HYBRID_SOURCE_MASK == 1).sum())
            n_ccr = int((_HYBRID_SOURCE_MASK == 0).sum())
            print(f"  BOTH-mode (fixed per-well assignment): "
                  f"FNO {n_fno}/66, CCR {n_ccr}/66")

    else:
        raise ValueError(
            f"Unknown Trainmoe value: {Trainmoe!r}. "
            f"Expected 'FNO', 'MoE', 'BOTH', 'LSTM' or 'HYBRID'."
        )

    # ── Build sim ────────────────────────────────────────────────────────────
    # sim = []
    # for zz in range(ouut_p.shape[0]):
        # lista = []
        # for k in range(lenwels):
            # rescaled_tensorr = ouut_p[zz, :, k * N_pr : (k + 1) * N_pr]
            # lista.append(rescaled_tensorr)
        # lista = np.hstack(lista)
        # spit  = np.reshape(lista, (-1, 1), "F")
        # sim.append(spit)
    # sim = np.hstack(sim)
    

    # ── Open/shut flag per producer and step (deck SCHEDULE): a well that is shut or not yet
    #    drilled produces nothing in the simulator, so its predicted oil, water and gas are zero
    #    there.  Same in compare and HM (both call this function).  NORNE_WELL_OPEN_MASK=0: off.
    from utils.well_open_mask import apply_open_mask
    # all-steps run (NORNE_AR_ANCHORS): rates between the trained steps from the anchors, per rate
    # if _anchored and os.environ.get("NORNE_RATE_FILL", "") != "off":
    #     from utils.well_open_mask import fill_rates_between_anchors
    #     ouut_p = fill_rates_between_anchors(ouut_p, Time, maxT, [w[-1] for w in producer_wells], cfg,
    #                                         _ar_steps, logger)
    # ouut_p, _open = apply_open_mask(ouut_p, Time, maxT, [w[-1] for w in producer_wells], cfg)
    _T_rates = _TimeF if _compact else Time
    if (_anchored or _compact) and os.environ.get("NORNE_RATE_FILL", "") != "off":
        from utils.well_open_mask import fill_rates_between_anchors
        _keep = None
        if Trainmoe == "HYBRID" and _compact:
            # the analytical well model already gives every step (states linear in time, the equation at
            # each step with its own controls): 95 / 94 / 97 % over 247 steps on the held-out NVRS runs
            # against 93 / 87 / 93 % for the fill (analytic_fill_test.py, 2026-12-13), so the fill leaves
            # its quantities alone
            from utils.well_hybrid import SPEC as _SPEC, QUANT as _QUANT, get_hybrid as _gh
            _ch = _gh(device).choice
            _keep = [q for q, k in enumerate(_QUANT) if _SPEC[_ch[k]][0] == "analytic"]
            _pre = np.array(ouut_p, copy=True)
        ouut_p = fill_rates_between_anchors(ouut_p, _T_rates, maxT, [w[-1] for w in producer_wells], cfg,
                                            (_anc if _compact else _ar_steps), logger)
        if _keep:
            for _q in _keep:
                ouut_p[..., _q * N_pr:(_q + 1) * N_pr] = _pre[..., _q * N_pr:(_q + 1) * N_pr]
    ouut_p, _open = apply_open_mask(ouut_p, _T_rates, maxT, [w[-1] for w in producer_wells], cfg)
    resultss["well_open"] = _open  # (steps, 3 * N_pr) 1 open / 0 shut, or None

    # ── Build sim ────────────────────────────────────────────────────────────
    sim = []
    for zz in range(ouut_p.shape[0]):
        lista = ouut_p[zz, :, : 3 * N_pr]  # WOPR | WWPR | WGPR (the history data, historydata())
        spit  = np.reshape(lista, (-1, 1), "F")
        sim.append(spit)
    sim = np.hstack(sim)    
    

    resultss["sim"]    = sim
    resultss["ouut_p"] = ouut_p
    if _FWD_ROWS and _say_once("fwd_table"):  # the method, once per run (not per chunk of members)
        try:
            from utils.well_hybrid import get_hybrid as _gh
            _FWD_ROWS.append(("well model", f"HYBRID: {_gh(device).describe()}"))
        except Exception:
            pass
        from utils import well_open_mask as _wom
        if getattr(_wom, "LAST_FILL_MODES", None):
            m_ = _wom.LAST_FILL_MODES
            _FWD_ROWS.append(("rates between steps", f"oil {m_[0]}, water {m_[1]}, gas {m_[2]}"))
        _FWD_ROWS.append(("rates", f"every report step ({ouut_p.shape[1]})"))
        from utils.log_tidy import kv_table
        kv_table(logger, "Surrogate forward", _FWD_ROWS, heading=True, before_iter=True)
        _FWD_ROWS.clear()
    _tm("fill_sim")
    if _tm_on:
        logger.info(f"  forward timing ({N} members, s): " + ", ".join(_tm_rows))
    return resultss
