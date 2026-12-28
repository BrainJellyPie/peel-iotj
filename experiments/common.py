"""Shared pieces of the experiments: accepted orders, evaluation windows, folds, the single-pass classifier, and the scoring of parameters."""

import sys, os, json, time, pickle, itertools, warnings, numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exif import data, ops, peel, traces, metrics, baselines as bl
from exif.config import WORK, RES, PRED, EXT, N, THREADS, PROCS, Pool, QUICK, size
from exif.ops import OPS, IX, W, TAIL, HEAD

FR = W + TAIL + HEAD


def load(f):
    return json.load(open(RES + f))


def store(obj, f, **k):
    json.dump(obj, open(RES + f, "w"), **k)


def split(z):
    return [c.split(">") if c else [] for c in z["chain"].tolist()]


# ---------------------------------------------------------------- accepted orders and windows
def orders_free(x, chain, out, tol=1e-9):
    """orders of the same operations that give the same window. The clipping level may be moved onto the grid of a rounding that now comes first"""
    n = len(chain)
    ok = [[o for o, _ in chain]]
    k = {o: i for i, (o, _) in enumerate(chain)}
    two = "CLIP" in k and "QUANT" in k
    for p in itertools.permutations(range(n)):
        if p == tuple(range(n)):
            continue
        c = [chain[i] for i in p]
        alt = [c]
        if two and p.index(k["QUANT"]) < p.index(k["CLIP"]) and k["CLIP"] < k["QUANT"]:
            t = chain[k["QUANT"]][1]
            lv = chain[k["CLIP"]][1]["level"]
            g = np.round((lv - t["b"]) / t["q"]) * t["q"] + t["b"]
            alt.append([(o, dict(th, level=g)) if o == "CLIP" else (o, th) for o, th in c])
        for z in alt:
            try:
                y = ops.window(ops.run(x, z))
            except Exception:
                continue
            if len(y) == W and np.abs(y - out).max() < tol:
                ok.append([o for o, _ in z])
                break
    return ok


_AO = ops.acceptable_orders


def windows():
    """evaluation windows (natural signals) and training windows (half of them with a randomised spectrum), drawn independently for every domain.
    Half of all windows are stored in double precision, the other half with a finite step"""
    fn = WORK + "windows.pkl"
    if not os.path.exists(fn):
        pools = data.build_pools()
        S = {"eval": {}, "train": {}}
        for k, d in enumerate(data.DOMAINS):
            S["eval"][d] = ops.make_windows(pools[d], N, 4000 + k, store=0.5)
            S["train"][d] = ops.make_windows(pools[d], N, 2000 + k, store=0.5, color=0.5)
            for z in S.values():
                for a in z[d]:
                    a["dom"] = d
        pickle.dump(S, open(fn, "wb"))
    return pickle.load(open(fn, "rb"))


def eval_windows():
    """windows() with all accepted orders of the evaluation windows. The windows are drawn again from the same seeds and compared"""
    S = windows()
    fn = WORK + "orders_eval.pkl"
    if not os.path.exists(fn):
        pools = data.build_pools()
        ops.acceptable_orders = lambda x, c, o, t: orders_free(x, c, o)
        out = {}
        for k, d in enumerate(data.DOMAINS):
            A = ops.make_windows(pools[d], N, 4000 + k, store=0.5)
            assert all(np.array_equal(a["x"], b["x"]) for a, b in zip(A, S["eval"][d])), d
            out[d] = [a["orders"] for a in A]
        ops.acceptable_orders = _AO
        pickle.dump(out, open(fn, "wb"))
    O = pickle.load(open(fn, "rb"))
    for d in data.DOMAINS:
        for a, o in zip(S["eval"][d], O[d]):
            a["orders"] = o
    return S


def split_val(S, frac=0.12):
    """validation signals of the training domains, used only for the decision thresholds of the compared methods"""
    sid = np.array([a["dom"] + a["sid"] for a in S])
    u = np.unique(sid)
    v = set(np.random.default_rng(0).permutation(u)[: int(frac * len(u))])
    return np.array([z in v for z in sid])


def fold_data(S, f):
    te = data.FOLDS[f]
    return [a for d in data.DOMAINS if d not in te for a in S["train"][d]], [a for d in te for a in S["eval"][d]]


# ---------------------------------------------------------------- trained versions of PEEL
def peeler(f):
    return pickle.load(open(WORK + f"peeler_f{f}.pkl", "rb"))


def peeler_all():
    """one version trained with all eight domains, for the public collections"""
    fn = WORK + "peeler_all.pkl"
    if not os.path.exists(fn):
        S = windows()
        P = peel.Peeler(0).fit([a for d in data.DOMAINS for a in S["train"][d]])
        P.slim(fn)
    return pickle.load(open(fn, "rb"))


# ---------------------------------------------------------------- single-pass classifier
def feats(S):
    return np.array([z.f for z in peel.pmap(peel._root, [(i, a["x"]) for i, a in enumerate(S)])])


def single_pass(Fa, T, Fv, Yv, Fs, seed=0):
    """trained with the measurements of the received windows and as many boosting rounds as PEEL. Returns (scores, chains) for each entry of Fs"""
    o = bl.tree_heads(Fa, T, [Fv] + Fs, seed, rounds=260)
    th = bl.fit_thresholds(o[0], Yv)
    return [(v, bl.decode_heads(v, th)) for v in o[1:]]


def single_pass_sets(A):
    """training measurements, targets, validation measurements, and validation labels from the training windows A"""
    va = split_val(A)
    Sva = [a for a, v in zip(A, va) if v]
    Sfi = [a for a, v in zip(A, va) if not v]
    return feats(Sfi), bl.targets(Sfi), feats(Sva), metrics.label_matrix(Sva)


def single_pass_all():
    fn = WORK + "one_all.pkl"
    if not os.path.exists(fn):
        S = windows()
        pickle.dump(single_pass_sets([a for d in data.DOMAINS for a in S["train"][d]]), open(fn, "wb"))
    return pickle.load(open(fn, "rb"))


def single_pass_fold(f, s=0):
    """file with the predictions for the evaluation windows of fold f"""
    fn = WORK + f"one260_f{f}" + (f"_s{s}" if s else "") + ".npz"
    if not os.path.exists(fn):
        S = eval_windows()
        c = WORK + f"onef_{f}.pkl"
        if not os.path.exists(c):
            A, E = fold_data(S, f)
            Fa, T, Fv, Yv = single_pass_sets(A)
            pickle.dump((Fa, T, Fv, Yv, feats(E)), open(c, "wb"))
        Fa, T, Fv, Yv, Fe = pickle.load(open(c, "rb"))
        ((o, ch),) = single_pass(Fa, T, Fv, Yv, [Fe], s)
        np.savez_compressed(
            fn,
            heads=o,
            M=o[:, :8],
            chain=np.array([">".join(c) for c in ch]),
            lat=np.exp(Fe[:, peel.FNAMES.index("lat_step")]) - 1e-5,
        )
    return fn


# ---------------------------------------------------------------- parameters
HIT = dict(
    r=lambda a, b: a == b,
    w_ma=lambda a, b: a == b,
    w_med=lambda a, b: a == b,
    alpha=lambda a, b: abs(a - b) <= 0.05,
    q=lambda a, b: abs(a / b - 1) <= 0.05,
    level=lambda a, b: abs(a - b) <= 0.02,
)
KEY = ("r", "ph", "w_ma", "w_med", "alpha", "q", "level")
OPK = dict(w_ma=("MA",), w_med=("MED",), alpha=("EMA",), q=("QUANT",), level=("CLIP",), r=ops.UP, ph=ops.UP)


def params_true(a):
    """parameters in units of the window"""
    th = dict(a["chain"])
    sd = a["x"].std()
    g = a["gain"]
    o = {}
    if "LIN" in th or "HOLD" in th:
        o["r"] = th.get("LIN", th.get("HOLD"))["r"]
    if "MA" in th:
        o["w_ma"] = th["MA"]["w"]
    if "MED" in th:
        o["w_med"] = th["MED"]["w"]
    if "EMA" in th:
        o["alpha"] = th["EMA"]["alpha"]
    if "QUANT" in th:
        o["q"] = th["QUANT"]["q"] * g / sd
    if "CLIP" in th:
        o["level"] = (th["CLIP"]["level"] * g + a["shift"] - a["x"].mean()) / sd
    return o


def truth(a):
    """params_true with the phase, the position of the first knot in the window, and the tolerance of the clipping level"""
    t = params_true(a)
    for o, th in a["chain"]:
        if o in ops.UP:
            k = int(np.ceil((W + TAIL + HEAD) / th["r"])) + 3
            L = ((k - 1) * th["r"] + 1 if o == "LIN" else k * th["r"]) - th["ph"]
            t["ph"] = int(-(L - (W + TAIL)) % th["r"])
    c = [o for o, _ in a["chain"]]
    if "CLIP" in c and "QUANT" in c and c.index("CLIP") < c.index("QUANT"):
        t["ltol"] = 0.02 + 0.5 * t["q"]
    return t


def right(p, t, k):
    if k not in p:
        return False
    if k == "ph":
        return p.get("r") == t["r"] and p[k] % t["r"] == t[k]
    if k == "level":
        return abs(p[k] - t[k]) <= t.get("ltol", 0.02)
    return bool(HIT[k](p[k], t[k]))


def hits(chain, p, t):
    """{parameter: whether its operation is named and its value is right}"""
    return {k: int(any(o in chain for o in OPK[k]) and right(p, t, k)) for k in KEY if k in t}


def par_peel(seq, pr):
    """seq and pr from the first operation to the last. Positions are referred back to the received window"""
    o = {}
    sh = 0
    for k, t in zip(seq[::-1], pr[::-1]):
        if not t:
            continue
        if k in ops.UP:
            o["r"] = t["r"]
            o["ph"] = int((t["ph"] + sh) % t["r"])
        elif k == "MA":
            o["w_ma"] = t["w"]
            h = t["w"] // 2
            sh += -(t["w"] - 1 - h) if t["inv"] else 0
        elif k == "MED":
            o["w_med"] = t["w"]
        elif k == "EMA":
            o["alpha"] = t["alpha"]
            sh += 1 if t["inv"] else 0
        elif k == "QUANT":
            o["q"] = t["q"]
        elif k == "CLIP":
            o["level"] = t["level"]
    return o


def par_single(h, c, sol, y, lat):
    """parameters of the single-pass classifier from its scores h and chain c. Step, level, and phase are read from the measurements sol of the window y"""
    sl = bl.SL
    p = dict(
        r=int(h[sl["r"]].argmax() + 2),
        w_ma=int(h[sl["ma"]].argmax() + 3),
        w_med=int(h[sl["med"]].argmax() * 2 + 3),
        alpha=float(h[sl["alpha"]][0]),
        q=float(lat),
        level=float(y.max() if sol[13] > 0 else y.min()),
    )
    k = {o: j for j, o in enumerate(c)}
    if (
        "QUANT" in k
    ):  # an average of w multiples of q is a multiple of q/w, and a point between two knots is a multiple of q/r
        if "MA" in k and k["MA"] > k["QUANT"]:
            p["q"] *= p["w_ma"]
        if "LIN" in k and k["LIN"] > k["QUANT"]:
            p["q"] *= p["r"]
    nz = np.abs(np.diff(y, 1 if "HOLD" in k else 2))
    r = p["r"]
    v = [-np.sort(nz[(j - 1) % r :: r])[len(nz[(j - 1) % r :: r]) // 2] for j in range(r)]
    p["ph"] = int(np.argmin(v))
    return p


def note_inversions():
    """records in the parameters of each removed operation whether its filter was inverted"""
    u = traces.undo

    def undo(op, y, *a, **k):
        r = u(op, y, *a, **k)
        r[5]["inv"] = int(len(r[0]) != len(y))
        return r

    peel.undo = undo


def strip(b):
    return [{k: v for k, v in t.items() if k != "mask"} for t in b[2]]


def rocket_input(q):
    return bl.norm(np.array([a["x"] for a in q]))
