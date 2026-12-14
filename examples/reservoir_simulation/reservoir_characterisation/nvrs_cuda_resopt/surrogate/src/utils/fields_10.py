"""Pressure and saturations are saved to disk at the 10 trained report steps only (user rule 2026-12-14).

The forward model may hold the fields at every report step (247 for Norne) in memory for a few members;
before any save, keep10() takes the trained steps (conversions.mat steppi_indices) out of them.  Arrays
already at the trained steps pass through unchanged.  Well rates are not touched: they stay at all steps.
"""
from pathlib import Path

import numpy as np
import scipy.io as sio

_SI = {}


def trained_indices():
    if "si" not in _SI:
        conv = sio.loadmat(str(Path(__file__).resolve().parents[2] / "data" / "conversions.mat"))
        _SI["si"] = np.ravel(conv["steppi_indices"]).astype(int) - 1
    return _SI["si"]


def keep10(a):
    """(members, T, nx, ny, nz) or (T, nx, ny, nz) -> the trained steps only, when T is more than 10."""
    if a is None:
        return a
    arr = np.asarray(a)
    ax = 1 if arr.ndim >= 5 else 0
    si = trained_indices()
    if arr.ndim < 4 or arr.shape[ax] <= len(si) or arr.shape[ax] <= int(si.max()):
        return a
    return np.take(arr, si, axis=ax)
