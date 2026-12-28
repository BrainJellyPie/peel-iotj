"""Source-signal pools for eight IoT signal domains. Every pool is a list of (signal_id, 1-D float array)."""

import os, glob, numpy as np, pandas as pd, scipy.io as sio
from .config import DATA, WORK

DOMAINS = ["vibration", "motion", "hydraulic", "gas", "traffic", "microclimate", "airquality", "load"]
FOLDS = [("vibration", "airquality"), ("motion", "load"), ("hydraulic", "microclimate"), ("gas", "traffic")]
MINLEN = 642


def _segments(x, minlen=MINLEN):
    """contiguous runs without missing values"""
    ok = np.isfinite(x)
    e = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    return [x[a:b] for a, b in zip(e[::2], e[1::2]) if b - a >= minlen]


def load_pool(dom):
    P = []
    if dom == "vibration":
        for f in sorted(glob.glob(DATA + "x/cwru/cwru/*.mat")):
            m = sio.loadmat(f)
            for k in m:
                if k.endswith("DE_time") or k.endswith("FE_time"):
                    P.append((os.path.basename(f)[:-4] + k[-7:-5], m[k].ravel()[:120000].astype(float)))
    elif dom == "motion":
        for f in sorted(glob.glob(DATA + "x/mhealth/MHEALTHDATASET/*.log")):
            a = pd.read_csv(f, sep="\t", header=None).values
            for c in (0, 1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 19):
                P.append((f"{os.path.basename(f)[8:-4]}_{c}", a[:, c].astype(float)))
    elif dom == "hydraulic":
        for s in ("PS1", "PS2", "PS3", "PS5", "PS6", "EPS1"):
            fn = DATA + f"x/hydraulic/{s}.txt"
            a = pd.read_csv(fn, sep="\t", header=None, dtype="f4").values
            for i in range(0, len(a), 15):
                P.append((f"{s}_{i}", a[i].astype(float)))
    elif dom == "gas":
        for g in ("ethylene_CO", "ethylene_methane"):
            a = pd.read_csv(
                DATA + f"x/gas/{g}.txt", sep=r"\s+", header=None, skiprows=1, dtype="f4", engine="c"
            ).values[
                ::10, 3:
            ]  # 10 Hz
            for c in range(a.shape[1]):
                for b in range(4):
                    L = len(a) // 4
                    P.append((f"{g}_{c}", a[b * L : b * L + 60000, c].astype(float)))
    elif dom == "traffic":
        a = pd.read_csv(DATA + "pemsbay.csv", index_col=0)
        for c in a.columns[::2]:
            P.append((c, a[c].values.astype(float)))
    elif dom == "microclimate":
        f = pd.read_csv(DATA + "freiburg.csv", skiprows=1, names=["t", "s", "v", "x", "q"])
        f["t"] = pd.to_datetime(f.t)
        f.loc[f.q != "observed", "x"] = np.nan
        for v in f.v.unique():
            X = f[f.v == v].pivot(index="t", columns="s", values="x")
            for c in X.columns:
                P += [(f"{c}_{v}", s) for s in _segments(X[c].values)]
    elif dom == "airquality":
        for p in sorted(glob.glob(DATA + "x/beijing/PRSA_Data*/*.csv")):
            b = pd.read_csv(p)
            for c in ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3"):
                P += [(f"{b.station.iloc[0]}_{c}", s) for s in _segments(b[c].values.astype(float), 642)]
    elif dom == "load":
        e = pd.read_csv(DATA + "x/elec/LD2011_2014.txt", sep=";", decimal=",", nrows=140256, index_col=0)
        for c in e.columns:
            x = e[c].values[70128:].astype(float)  # 2013-2014
            if (x > 0).mean() > 0.995 and len(np.unique(x)) > 100:
                P.append((c, x))
    return P


def build_pools():
    """cache pools as concatenated arrays"""
    out = {}
    for d in DOMAINS:
        fn = WORK + f"pool_{d}.npz"
        if not os.path.exists(fn):
            P = load_pool(d)
            np.savez(
                fn,
                x=np.concatenate([p[1] for p in P]),
                off=np.r_[0, np.cumsum([len(p[1]) for p in P])],
                sid=np.array([p[0] for p in P]),
            )
        z = np.load(fn)
        out[d] = dict(x=z["x"], off=z["off"], sid=z["sid"])
    return out


def signal(pool, i):
    return pool["x"][pool["off"][i] : pool["off"][i + 1]]


if __name__ == "__main__":
    p = build_pools()
    for d in DOMAINS:
        L = np.diff(p[d]["off"])
        print(
            f"{d:13s} segments {len(L):5d}  signals {len(np.unique(p[d]['sid'])):4d}  length {L.min()}-{L.max()}  total {L.sum()/1e6:.2f}M"
        )
