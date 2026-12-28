"""Calls the C code of the catch22 authors, compiled by scripts/get_external.sh"""

import ctypes, os, numpy as np
from .config import EXT

_l = None


def catch22(X):
    global _l
    if _l is None:
        _l = ctypes.CDLL(EXT + "catch22/catch22-main/libcatch22.so")
        _l.catch22_compute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
    X = np.ascontiguousarray(X, "f8")
    out = np.zeros((len(X), 24))
    for i in range(len(X)):
        _l.catch22_compute(X[i].ctypes.data, X.shape[1], 0, 1, out[i].ctypes.data, None)
    return np.nan_to_num(out[:, :22]).astype("f4")
