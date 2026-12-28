"""Folders and sizes shared by all scripts. Each folder can be set in the environment; the defaults lie inside the repository."""

import os
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


QUICK = os.environ.get("EXIF_QUICK", "0") == "1"  # small sizes that only check that everything runs


def _folder(name, default):
    return os.path.join(os.path.abspath(os.path.expanduser(os.environ.get(name) or os.path.join(ROOT, default))), "")


DATA = _folder("EXIF_DATA", "data")  # raw data, see Section 2 of README.md
EXT = _folder("EXIF_EXT", "external")  # code of the compared methods, see scripts/get_external.sh
WORK = _folder("EXIF_WORK", "quick/work" if QUICK else "work")  # signal pools, windows, trained versions, predictions
RES = _folder("EXIF_RESULTS", "quick/results" if QUICK else "results")  # JSON files behind the tables and figures
PRED = os.path.join(WORK, "pred", "")
for _d in (PRED, RES):
    os.makedirs(_d, exist_ok=True)

THREADS = int(os.environ.get("EXIF_THREADS", 2))  # threads of PyTorch and LightGBM
PROCS = int(os.environ.get("EXIF_PROCS", 2))  # worker processes
Pool = get_context("fork").Pool  # the workers share the signals and trained versions of the parent process


def size(full, quick):
    """full: the size used in the article"""
    return quick if QUICK else full


N = size(2500, 150)  # windows per domain for training and for evaluation
