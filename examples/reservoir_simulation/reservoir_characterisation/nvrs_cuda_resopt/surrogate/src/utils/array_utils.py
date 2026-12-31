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
@Author : Clement Etienam
Pure array/tensor manipulation utilities shared across all sub-modules.
"""

# Standard Library
import re

# Third-party Libraries
import os
import numpy as np
import torch

# Local Modules
from utils.logging_utils import setup_logging


def replace_nans_and_infs(tensor, value=0.0):
    """Replace NaN and Inf entries of a tensor in-place with a constant value.

    Parameters
    ----------
    tensor : torch.Tensor
        Input tensor modified in-place.
    value : float, optional
        Replacement scalar value. Default is 0.0.

    Returns
    -------
    torch.Tensor
        The same tensor with NaN/Inf entries replaced.
    """
    tensor[torch.isnan(tensor) | torch.isinf(tensor)] = value
    return tensor


def replace_large_and_invalid_values(arr, placeholder=0.0):
    """Replace NaN, Inf, and float32-overflow values in an array with a placeholder.

    Parameters
    ----------
    arr : np.ndarray
        Input array modified in-place.
    placeholder : float, optional
        Scalar replacement for invalid entries. Default is 0.0.

    Returns
    -------
    np.ndarray
        Array with all invalid entries replaced by ``placeholder``.
    """
    threshold = np.finfo(np.float32).max
    invalid_indices = (np.isnan(arr)) | (np.isinf(arr)) | (np.abs(arr) > threshold)
    arr[invalid_indices] = placeholder
    return arr


def clean_dict_arrays(data_dict):
    """Apply ``replace_large_and_invalid_values`` to every array in a dictionary.

    Parameters
    ----------
    data_dict : dict
        Dictionary mapping string keys to ``np.ndarray`` values.

    Returns
    -------
    dict
        The same dictionary with all arrays cleaned in-place.
    """
    for key in data_dict:
        data_dict[key] = replace_large_and_invalid_values(data_dict[key])
    return data_dict


def clip_and_convert_to_float32(array):
    """Clip an array to float32 representable range and cast it to float32.

    Parameters
    ----------
    array : np.ndarray
        Input array of any dtype.

    Returns
    -------
    np.ndarray
        Float32 array clipped to ``[np.finfo(np.float32).min, np.finfo(np.float32).max]``.
    """
    max_float32 = np.finfo(np.float32).max
    min_float32 = np.finfo(np.float32).min
    array_clipped = np.clip(array, min_float32, max_float32)
    # array_clipped = round_array_to_4dp(array_clipped)
    return array_clipped.astype(np.float32)


def clip_and_convert_to_float3(array):
    """Clip an array to float32 range and return it as float32 (alias variant).

    Parameters
    ----------
    array : np.ndarray
        Input array of any dtype.

    Returns
    -------
    np.ndarray
        Float32 array clipped to the float32 representable range.
    """
    max_float32 = np.finfo(np.float32).max
    min_float32 = np.finfo(np.float32).min

    array_clipped = np.clip(array, min_float32, max_float32)
    # array_clipped = round_array_to_4dp(array_clipped)
    return array_clipped.astype(np.float32)


def replace_nan_with_zero(tensor):
    """Replace NaN and Inf entries in a tensor with the mean of the finite elements.

    Parameters
    ----------
    tensor : torch.Tensor
        Input tensor of any shape that may contain NaN or Inf.

    Returns
    -------
    torch.Tensor
        Tensor with invalid entries replaced by the finite-element mean (or 1e-6).
    """
    nan_mask = torch.isnan(tensor)
    inf_mask = torch.isinf(tensor)
    invalid_mask = nan_mask | inf_mask
    valid_elements = tensor[~invalid_mask]  # Elements that are not NaN or Inf
    if valid_elements.numel() > 0:  # Ensure there are valid elements to calculate mean
        mean_value = valid_elements.mean()
    else:
        mean_value = torch.tensor(1e-6, device=tensor.device)
    return torch.where(invalid_mask, mean_value, tensor)


def sort_key(s):
    """Extract the number from the filename for sorting."""
    return int(re.search(r"\d+", s).group())


def Split_Matrix(matrix, sizee):
    """Split a matrix into equal parts along axis 0.

    Parameters
    ----------
    matrix : np.ndarray
        Input array to split along the first axis.
    sizee : int
        Number of equal sections to split into.

    Returns
    -------
    list of np.ndarray
        List of sub-arrays resulting from the split.
    """
    return np.split(matrix, sizee, axis=0)


def rescale_linear(array, new_min, new_max):
    """Rescale an arrary linearly."""
    minimum, maximum = np.min(array), np.max(array)
    m = (new_max - new_min) / (maximum - minimum)
    b = new_min - m * minimum
    return m * array + b


def rescale_linear_numpy_pytorch(array, new_min, new_max, minimum, maximum):
    """Rescale an arrary linearly."""
    m = (new_max - new_min) / (maximum - minimum)
    b = new_min - m * minimum
    return m * array + b


def rescale_linear_pytorch_numpy(array, new_min, new_max, minimum, maximum):
    """Rescale an arrary linearly."""
    m = (maximum - minimum) / (new_max - new_min)
    b = minimum - m * new_min
    return m * array + b


def round_array_to_4dp(arr):
    """Round all elements of an array to four decimal places.

    Parameters
    ----------
    arr : array-like
        Input data convertible to a NumPy array.

    Returns
    -------
    np.ndarray or None
        Array rounded to 4 decimal places, or ``None`` if an error occurs.
    """
    try:
        # Convert input to a numpy array if it's not already
        arr = np.asarray(arr)
        return np.around(arr, 4)
    except Exception as e:
        logger = setup_logging()
        logger.error(f"An error occurred: {e!s}")
        return None  # You can choose to return None or handle the error differently


def scale_operation(tensor, target_min, target_max):
    """
    Clean invalid values and normalise a numpy array by its maximum.

    Parameters
    ----------
    tensor : np.ndarray
        Array to clean and normalise; modified in-place for NaN/Inf.
    target_min : float
        Unused target minimum (reserved for interface consistency).
    target_max : float
        Unused target maximum (reserved for interface consistency).

    Returns
    -------
    min_val : float
        Minimum value of the cleaned array.
    max_val : float
        Maximum value of the cleaned array.
    rescaled_tensor : np.ndarray
        Array divided by max_val.
    """
    tensor[np.isnan(tensor)] = 0  # Replace NaN with 0
    tensor[np.isinf(tensor)] = 0  # Replace infinity with 0
    min_val = np.min(tensor)
    max_val = np.max(tensor)
    rescaled_tensor = tensor / max_val
    return min_val, max_val, rescaled_tensor

def Make_correct(array):
    """Reorder a 5-D array/tensor from (N, C, nz, H, W) to (N, C, H, W, nz).

    Works with both numpy arrays and torch tensors. Stays on whatever
    device the input is on — no host transfers, no copies.
    """
    if isinstance(array, torch.Tensor):
        # torch: permute(0, 1, 3, 4, 2). Add .contiguous() so downstream
        # ops that expect contiguous memory (e.g. Conv3d, view) work.
        return array.permute(0, 1, 3, 4, 2).contiguous()
    else:
        # numpy: transpose(0, 1, 3, 4, 2). The .copy() makes the result
        # contiguous in memory (transpose returns a view, which can break
        # later code that expects a real array).
        return np.ascontiguousarray(np.transpose(array, (0, 1, 3, 4, 2)))

def linear_interp(x, xp, fp):
    """Perform 1-D piecewise-linear interpolation using PyTorch tensors.

    Parameters
    ----------
    x : torch.Tensor
        Query points at which to interpolate.
    xp : torch.Tensor
        1-D tensor of sorted breakpoint coordinates.
    fp : torch.Tensor
        1-D tensor of function values at each breakpoint in ``xp``.

    Returns
    -------
    torch.Tensor
        Interpolated values at the query points ``x``.
    """
    contiguous_xp = xp.contiguous()
    left_indices = torch.clamp(
        torch.searchsorted(contiguous_xp, x) - 1, 0, len(contiguous_xp) - 2
    )
    denominators = contiguous_xp[left_indices + 1] - contiguous_xp[left_indices]
    close_to_zero = denominators.abs() < 1e-10
    denominators[close_to_zero] = 1.0  # or any non-zero value to avoid NaN
    return (
        ((fp[left_indices + 1] - fp[left_indices]) / denominators)
        * (x - contiguous_xp[left_indices])
    ) + fp[left_indices]


def interp_torch(cuda, reference_matrix1, reference_matrix2, tensor1):
    """Apply linear interpolation to a tensor using a reference lookup table.

    Parameters
    ----------
    cuda : str
        Device identifier (e.g., ``"cuda:0"`` or ``"cpu"``); currently unused.
    reference_matrix1 : torch.Tensor
        1-D sorted breakpoint coordinates.
    reference_matrix2 : torch.Tensor
        1-D function values corresponding to ``reference_matrix1``.
    tensor1 : torch.Tensor
        Query tensor to interpolate; processed in a single chunk.

    Returns
    -------
    list of torch.Tensor
        List containing the single interpolated chunk tensor.
    """
    chunk_size = 1
    chunks = torch.chunk(tensor1, chunks=chunk_size, dim=0)
    processed_chunks = []
    for start_idx in range(chunk_size):
        interpolated_chunk = linear_interp(
            chunks[start_idx], reference_matrix1, reference_matrix2
        )
        processed_chunks.append(interpolated_chunk)
    torch.cuda.empty_cache()
    return processed_chunks


def convert_back(rescaled_tensor, target_min, target_max, min_val, max_val):
    """Reverse a max-normalisation by multiplying back by the original maximum.

    Parameters
    ----------
    rescaled_tensor : np.ndarray or torch.Tensor
        Normalised tensor produced by fit_operation.
    target_min : float
        Unused (reserved for interface consistency).
    target_max : float
        Unused (reserved for interface consistency).
    min_val : float
        Unused (reserved for interface consistency).
    max_val : float
        Original maximum value used during normalisation.

    Returns
    -------
    np.ndarray or torch.Tensor
        Tensor scaled back to original range.
    """
    return rescaled_tensor * max_val


def fit_operation(tensor, target_min, target_max, tensor_min, tensor_max):
    """Normalise a tensor by dividing by its maximum value.

    Parameters
    ----------
    tensor : np.ndarray
        Array to normalise.
    target_min : float
        Unused target minimum (reserved for interface consistency).
    target_max : float
        Unused target maximum (reserved for interface consistency).
    tensor_min : float
        Unused observed minimum (reserved for interface consistency).
    tensor_max : float
        Divisor used to normalise the tensor.

    Returns
    -------
    rescaled_tensor : np.ndarray
        Tensor divided by tensor_max.
    """
    return tensor / tensor_max


def find_first_numeric_row(df):
    """Find the first row in the DataFrame where all data is numeric.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame whose rows will be scanned.

    Returns
    -------
    int or None
        Zero-based index of the first fully-numeric row, or None if absent.
    """
    for i in range(len(df)):
        if df.iloc[i].apply(np.isreal).all():
            return i
    return None


# ── Norne scaling rules (2026-12-10), shared by extract_data.py and rescale_training_data.py ──────
# Pressure: p / maxP with maxP a fixed reservoir bound (NORNE_MAXP_BAR, default 600 bar), clipped at
# 1.  The data maximum (2322 bar, ~2,000 injector cells) squeezed 98 % of Norne into 0.08 of the
# range.  Pini is scaled by the same maxP.
# Well-model inputs (Get_data_FFNN rows: perm | pressure | So | Sg | Sw | time): one scale per
# quantity, not one scalar for all (4915 = max perm left the saturations near 2e-4).  The scale is a
# (1, 4 N_pr + 2) vector; every consumer divides or multiplies along the feature axis.


def norne_maxp_bar():
    import os
    return float(os.environ.get("NORNE_MAXP_BAR", "600"))


def well_input_blocks(n_pr):
    """Column slices of the well-model input: perm, pressure, So, Sg, Sw, time."""
    return [slice(0, n_pr), slice(n_pr, n_pr + 1), slice(n_pr + 1, 2 * n_pr + 1),
            slice(2 * n_pr + 1, 3 * n_pr + 1), slice(3 * n_pr + 1, 4 * n_pr + 1),
            slice(4 * n_pr + 1, 4 * n_pr + 2)]


def well_input_scale(inn, n_pr):
    """(1, 4 N_pr + 2) per-quantity maximum of the unscaled well inputs inn (..., 4 N_pr + 2)."""
    a = np.asarray(inn, dtype=np.float64).reshape(-1, inn.shape[-1])
    v = np.ones((1, a.shape[1]), dtype=np.float64)
    for sl in well_input_blocks(n_pr):
        m = float(np.nanmax(np.abs(a[:, sl]))) if a[:, sl].size else 1.0
        v[0, sl] = m if m > 0 else 1.0
    return v


def well_output_scale(out, n_pr, lenwels=3):
    """(1, lenwels N_pr) per-rate-type maximum of the unscaled well outputs out (..., lenwels N_pr):
    one scale for all WOPR columns, one for all WWPR, one for all WGPR (blocks oil | water | gas)."""
    a = np.asarray(out, dtype=np.float64).reshape(-1, out.shape[-1])
    v = np.ones((1, a.shape[1]), dtype=np.float64)
    for k in range(lenwels):
        sl = slice(k * n_pr, (k + 1) * n_pr)
        m = float(np.nanmax(np.abs(a[:, sl]))) if a[:, sl].size else 1.0
        v[0, sl] = m if m > 0 else 1.0
    return v


def rate_scale_block(max_out_fcn, k, n_pr):
    """Scale of rate block k (0 oil, 1 water, 2 gas): a scalar for the old one-scale data, else the
    block's slice of the (1, lenwels N_pr) vector."""
    a = np.asarray(max_out_fcn, dtype=np.float64)
    return a.reshape(-1)[0] if a.size == 1 else a.reshape(1, -1)[:, k * n_pr:(k + 1) * n_pr]


def rate_scale_on_axis(max_out_fcn, axis, ndim):
    """max_out_fcn shaped to broadcast against rates whose rate columns sit on the given axis."""
    a = np.asarray(max_out_fcn, dtype=np.float64)
    if a.size == 1:
        return a.reshape(-1)[0]
    shape = [1] * ndim
    shape[axis] = a.size
    return a.reshape(shape)


def format_conversions(mat, title="conversions.mat"):
    """Readable tables of conversions.mat (a dict from scipy.io.loadmat), grouped by role, for the
    logs of every script that writes or reads it."""
    def g(k):
        v = mat.get(k)
        if v is None:
            return None
        a = np.asarray(v)
        return a.ravel()[0] if a.dtype.kind in "US" else a.astype(np.float64).ravel()

    def num(x):
        x = float(x)
        if x == int(x) and abs(x) < 1e12:
            return str(int(x))
        r = f"{x:.4f}".rstrip("0").rstrip(".")
        return r if abs(x) >= 1 else f"{x:.4g}"

    def v1(k):
        a = g(k)
        return "-" if a is None else num(a[0])

    def table(heading, header, rows):
        rows = [[str(c) for c in r] for r in rows]
        w = [max(len(header[c]), *(len(r[c]) for r in rows)) for c in range(len(header))]
        fmt = lambda r: ("  " + "   ".join(r[c].ljust(w[c]) for c in range(len(r)))).rstrip()
        out = ["", heading, "-" * len(heading), fmt(header), "  " + "   ".join("-" * x for x in w)]
        return out + [fmt(r) for r in rows]

    n_pr = int(g("N_pr")[0]) if g("N_pr") is not None else 0
    nl = int(g("lenwels")[0]) if g("lenwels") is not None else 3
    L = ["=" * 78, f"  {title}", "=" * 78]

    rows = [["N_ens", v1("N_ens"), "members"], ["N_pr", v1("N_pr"), "producers"],
            ["lenwels", v1("lenwels"), "rate types per producer (oil, water, gas)"],
            ["steppi", v1("steppi"), "report steps"]]
    si = g("steppi_indices")
    if si is not None:
        rows.append(["steppi_indices", ", ".join(str(int(x)) for x in si), "which simulator steps are kept"])
    if g("train_interest") is not None:
        rows.append(["train_interest", v1("train_interest"), "flag"])
    eff = mat.get("effective")
    if eff is not None:
        e = np.asarray(eff)
        rows.append(["effective", f"array {tuple(e.shape)}, values {num(e.min())}-{num(e.max())}, mean {e.mean():.3f}",
                     "active-cell mask per member"])
    ver = g("scaling_version")
    rows.append(["scaling_version", ver if ver is not None else "none", "scaling tag (none = before 2026-12-10)"])
    L += table("Run layout", ["Key", "Value", "Meaning"], rows)

    L += table("State scaling (the 3-D surrogate inputs and outputs)", ["Key", "Min", "Max", "Note"], [
        ["perm minK / maxK", v1("minK"), v1("maxK") + " mD", "k / maxK"],
        ["pressure minP / maxP", v1("minP"), v1("maxP") + " bar", "p / maxP" + (", clipped at 1" if g("scaling_version") is not None else "")],
        ["time minT / maxT", v1("minT"), v1("maxT") + " days", ""],
        ["water injection minQW / maxQW", v1("minQW"), v1("maxQW"), ""],
        ["gas injection minQg / maxQg", v1("minQg"), v1("maxQg"), ""],
        ["source term minQ / maxQ", v1("minQ"), v1("maxQ"), ""]])

    L += table("Field statistics (data summaries; they don't scale anything)", ["Quantity", "Mean", "Std"], [
        ["pressure (meanPp, stdPp)", v1("meanPp") + " bar", v1("stdPp")],
        ["Sw (meanSwp, stdSwp)", v1("meanSwp"), v1("stdSwp")],
        ["So (meanSop, stdSop)", v1("meanSop"), v1("stdSop")],
        ["Sg (meanSgp, stdSgp)", v1("meanSgp"), v1("stdSgp")],
        ["well inputs (meanX, stdX)", v1("meanX"), v1("stdX")],
        ["well outputs (meanY, stdY)", v1("meanY"), v1("stdY")]])

    mx, mn = g("max_inn_fcn"), g("min_inn_fcn")
    names = ("perm", "mean pressure", "So", "Sg", "Sw", "time")
    if mx is not None and n_pr:
        per_q = mx.size > 1
        rows = []
        for name, sl in zip(names, well_input_blocks(n_pr)):
            hi = np.unique(mx[sl]) if per_q else mx[:1]
            lo = np.unique(mn[sl]) if (mn is not None and mn.size > 1) else (mn[:1] if mn is not None else np.zeros(1))
            cols = f"{sl.start + 1}" if sl.stop - sl.start == 1 else f"{sl.start + 1}-{sl.stop}"
            rows.append([name, cols, num(hi[0]) if len(hi) == 1 else f"{num(hi.min())}..{num(hi.max())} (NOT one scale)",
                         num(lo[0])])
        L += table(f"Well model inputs ({4 * n_pr + 2} columns, "
                   + ("one scale per quantity)" if per_q else "one scalar scale for all)"),
                   ["Block", "Columns", "max_inn_fcn", "min_inn_fcn"], rows)
    mx2, mn2 = g("max_inn_fcn2"), g("min_inn_fcn2")
    if mx2 is not None and mx2.size == 6:
        L += ["", "  max_inn_fcn2 / min_inn_fcn2: per-block range from extract_data, not used by the models"]
        L += table("", ["", *names], [["max", *map(num, mx2)],
                                       ["min", *map(num, mn2 if mn2 is not None else np.zeros(6))]])[2:]

    mo, mn_o, mo2, mn_o2 = g("max_out_fcn"), g("min_out_fcn"), g("max_out_fcn2"), g("min_out_fcn2")
    if mo is not None and n_pr:
        per_t = mo.size > 1
        rows = []
        for k, name in enumerate(("WOPR (oil)", "WWPR (water)", "WGPR (gas)")[:nl]):
            sl = slice(k * n_pr, (k + 1) * n_pr)
            hi = np.unique(mo[sl]) if per_t else mo[:1]
            lo = np.unique(mn_o[sl]) if (mn_o is not None and mn_o.size > 1) else (mn_o[:1] if mn_o is not None else np.zeros(1))
            rows.append([name, f"{sl.start + 1}-{sl.stop}",
                         num(hi[0]) if len(hi) == 1 else f"{num(hi.min())}..{num(hi.max())} (NOT one scale)", num(lo[0])])
        L += table(f"Well model outputs ({nl * n_pr} rate columns, "
                   + ("one scale per rate type)" if per_t else "one scalar scale for all)"),
                   ["Rate", "Columns", "max_out_fcn", "min_out_fcn"], rows)
    if mo2 is not None and mo2.size == 3:
        L += ["", "  max_out_fcn2 / min_out_fcn2: per-type range from extract_data, not used by the models",
              f"  max {num(mo2[0])} (oil), {num(mo2[1])} (water), {num(mo2[2])} (gas); "
              f"min {', '.join(num(x) for x in (mn_o2 if mn_o2 is not None else np.zeros(3)))}"]
    L.append("=" * 78)
    return "\n".join(L)


def log_conversions(mat_or_path, logger=None, title="conversions.mat"):
    """Print (or log) format_conversions for a loaded dict or a path to the .mat file."""
    if os.environ.get("RANK", "0") != "0":
        return
    if isinstance(mat_or_path, (str, os.PathLike)):
        import scipy.io as _sio
        title = f"{title}  ({os.path.abspath(mat_or_path)})"
        mat_or_path = _sio.loadmat(mat_or_path)
    text = format_conversions(mat_or_path, title)
    for line in text.splitlines():
        (logger.info if logger is not None else print)(line)


def format_wells(producers, injectors, gas_injectors):
    """One table of the wells read from the deck: name, role(s) and (i, j) location.  Entries are
    (i, j, name) as read_compdats2 returns them."""
    roles, loc, order = {}, {}, []
    for group, role in ((producers, "producer"), (injectors, "water injector"), (gas_injectors, "gas injector")):
        for e in group:
            name = str(e[-1])
            if name not in roles:
                roles[name], loc[name] = [], (e[0], e[1])
                order.append(name)
            roles[name].append(role)
    rows = [[str(n + 1), name, " + ".join(roles[name]), str(loc[name][0]), str(loc[name][1])]
            for n, name in enumerate(order)]
    head = ["#", "Well", "Role", "i", "j"]
    w = [max(len(head[c]), *(len(r[c]) for r in rows)) if rows else len(head[c]) for c in range(5)]
    fmt = lambda r: ("  " + "   ".join(r[c].rjust(w[c]) if c in (0, 3, 4) else r[c].ljust(w[c]) for c in range(5))).rstrip()
    L = ["=" * 78, "  Wells", "=" * 78,
         f"  {len(producers)} producers | {len(injectors)} water injectors | {len(gas_injectors)} gas injectors",
         "  (a well listed as water + gas injector alternates water and gas)", "",
         fmt(head), "  " + "   ".join("-" * x for x in w)] + [fmt(r) for r in rows]
    import textwrap
    L.append("")
    for label, group in (("producers", producers), ("water injectors", injectors), ("gas injectors", gas_injectors)):
        lines = textwrap.wrap(", ".join(str(e[-1]) for e in group), width=56) or ["-"]
        L.append(f"  {label:<16s}: {lines[0]}")
        L += [f"  {'':<16s}  {x}" for x in lines[1:]]
    L.append("=" * 78)
    return "\n".join(L)


def log_wells(producers, injectors, gas_injectors, logger=None):
    if os.environ.get("RANK", "0") != "0":
        return
    for line in format_wells(producers, injectors, gas_injectors).splitlines():
        (logger.info if logger is not None else print)(line)


def format_data_check(data, title="data"):
    """One table for a dict of arrays (numpy or torch): shape, min, max, mean and the number of
    +inf, -inf and NaN entries per key."""
    rows = []
    for key, v in data.items():
        try:
            if hasattr(v, "detach"):
                v = v.detach().float().cpu().numpy()
            a = np.asarray(v)
            if a.dtype.kind not in "fiub":
                rows.append([str(key), str(tuple(a.shape)), "-", "-", "-", "-", "-", "-"]); continue
            af = a.astype(np.float64, copy=False) if a.dtype.kind != "f" else a
            fin = np.isfinite(af)
            pinf, ninf, nan = int(np.isposinf(af).sum()), int(np.isneginf(af).sum()), int(np.isnan(af).sum())
            ok = af[fin] if not fin.all() else af
            mn, mx, me = (f"{float(ok.min()):.6g}", f"{float(ok.max()):.6g}", f"{float(ok.mean(dtype=np.float64)):.6g}") \
                if ok.size else ("-", "-", "-")
            rows.append([str(key), str(tuple(a.shape)), mn, mx, me, str(pinf), str(ninf), str(nan)])
        except Exception as e:  # never let a log line stop a run
            rows.append([str(key), "?", f"({type(e).__name__})", "", "", "", "", ""])
    head = ["Key", "Shape", "Min", "Max", "Mean", "+inf", "-inf", "NaN"]
    w = [max(len(head[c]), *(len(r[c]) for r in rows)) if rows else len(head[c]) for c in range(8)]
    fmt = lambda r: ("  " + "   ".join(r[c].rjust(w[c]) if c >= 2 else r[c].ljust(w[c]) for c in range(8))).rstrip()
    bad = sum(int(r[5]) + int(r[6]) + int(r[7]) for r in rows if r[5].isdigit())
    L = ["=" * 78, f"  {title}", "=" * 78, fmt(head), "  " + "   ".join("-" * x for x in w)]
    L += [fmt(r) for r in rows]
    L += [f"  {'all finite' if bad == 0 else f'{bad} non-finite values (set to 0 / clipped downstream)'}", "=" * 78]
    return "\n".join(L)


_CHECKED = set()


def log_data_check(data, logger=None, title="data"):
    if os.environ.get("RANK", "0") != "0":
        return
    if title in _CHECKED:  # the same file loaded again later in the run: shown once
        return
    _CHECKED.add(title)
    for line in format_data_check(data, title).splitlines():
        (logger.info if logger is not None else print)(line)


_SYSTEM_LOGGED = False


def format_system_info():
    """A short block: CPU, software versions and the GPUs this process can see."""
    import platform
    L = ["=" * 78, "  System", "=" * 78]
    try:
        from cpuinfo import get_cpu_info
        c = get_cpu_info()
        l3 = c.get("l3_cache_size")
        l3s = f", L3 {int(l3) / 2**20:.0f} MiB" if isinstance(l3, (int, float)) else ""
        L.append(f"  CPU      {c.get('brand_raw', platform.processor())}, {c.get('count', os.cpu_count())} cores, "
                 f"{c.get('hz_advertised_friendly', '?')}{l3s}")
    except Exception:
        L.append(f"  CPU      {platform.processor() or 'unknown'}, {os.cpu_count()} cores")
    try:
        import torch
        cud = torch.backends.cudnn.version()
        cud_s = f"{cud // 10000}.{cud // 100 % 100}.{cud % 100}" if cud else "-"
        L.append(f"  Python   {platform.python_version()} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | cuDNN {cud_s}")
        if torch.cuda.is_available():
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                L.append(f"  GPU {i}    {p.name}, {p.total_memory / 2**30:.0f} GB" + (f"   (CUDA_VISIBLE_DEVICES={vis})" if i == 0 else ""))
        else:
            L.append("  GPU      none visible")
    except Exception as e:
        L.append(f"  PyTorch  unavailable ({type(e).__name__})")
    L.append("=" * 78)
    return "\n".join(L)


def log_system_info(logger=None):
    """Once per process, rank 0 only."""
    global _SYSTEM_LOGGED
    if _SYSTEM_LOGGED or os.environ.get("RANK", "0") != "0":
        return
    _SYSTEM_LOGGED = True
    for line in format_system_info().splitlines():
        (logger.info if logger is not None else print)(line)


# ── Report steps the surrogate is trained on (rule, 2026-12-11) ─────────────────────────────────
# Always the first and the last report step of the deck (Norne: step 1 = day 8, step 247 =
# day 3312) and steppi - 2 distinct steps drawn at random in between, sorted.  The draw is logged
# and saved in conversions.mat (steppi_indices), which every later stage reads.
def norne_report_steps(steppi, n_report=None, seed=None, given=None):
    import os
    n = int(n_report or os.environ.get("NORNE_N_REPORT", "247"))
    if steppi < 2 or steppi > n:
        raise ValueError(f"steppi = {steppi} must be between 2 and the {n} report steps")
    # NORNE_STEP_LIST: a relabel keeps the report steps the network was trained on
    if os.environ.get("NORNE_STEP_LIST"):
        out = np.array([int(v) for v in os.environ["NORNE_STEP_LIST"].split(",")])
        if len(out) != steppi or out[0] != 1 or out[-1] != n or np.any(np.diff(out) <= 0):
            raise ValueError(f"NORNE_STEP_LIST {out.tolist()} does not fit {steppi} steps up to {n}")
        return out
    s = os.environ.get("NORNE_STEP_SEED", "") if seed is None else seed
    # custom.report_steps: the steps the released networks were trained on, so that a new labelling repeats them.
    # A seed, "random", or a list that does not fit this deck: drawn below.
    if s in ("", None) and given is not None and not isinstance(given, str):
        out = np.array([int(v) for v in given])
        if len(out) == steppi and out[0] == 1 and out[-1] == n and not np.any(np.diff(out) <= 0):
            return out
    rng = np.random.default_rng(None if s in ("", None) else int(s))
    mid = np.sort(rng.choice(np.arange(2, n), size=steppi - 2, replace=False))
    return np.concatenate([[1], mid, [n]]).astype(int)
