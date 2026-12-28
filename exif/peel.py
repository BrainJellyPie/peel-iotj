"""PEEL: a classifier names the last operation, its effect is removed or accounted for, and the remaining series is read again."""

import numpy as np, lightgbm as lgb
from .ops import OPS, IX, W
from .traces import features, undo, store_step, STORE, NF, NAMES
from .config import THREADS, PROCS, Pool

STOP = 8
CAT = np.array([0, 0, 0, 1, 2, 2, 3, 4])  # smoothers and upsamplers appear at most once each
PRI = ["HOLD", "LIN", "GAP", "CLIP", "QUANT", "MED", "MA", "EMA"]
NCTX = 19
CTX = [f"done_{o}" for o in OPS] + [
    "step",
    "log_step",
    "log_store",
    "log_err",
    "log_n",
    "masked",
    "depth",
    "log_ratio",
    "prev_lat_share",
    "prev_lat_step",
    "prev_decay",
]
FNAMES = NAMES + CTX


class State:
    __slots__ = ("y", "bad", "q", "d", "e", "done", "par", "R", "prev", "f", "sol", "seq", "lp", "root", "yp")

    def __init__(s, y, bad, q=0.0, d=0.0, e=0.0, done=0, R=1, prev=(0.0, -11.0, 0.0), seq=(), par=(), lp=0.0, root=-1):
        s.y, s.bad, s.q, s.d, s.e, s.done, s.R, s.prev, s.seq, s.par, s.lp, s.root = (
            y,
            bad,
            q,
            d,
            e,
            done,
            R,
            prev,
            seq,
            par,
            lp,
            root,
        )
        s.f = None

    def feat(s):
        f, s.sol = features(s.y, s.bad, s.q, s.d, s.e)
        c = [(s.done >> i) & 1 for i in range(8)]
        s.f = np.r_[
            f,
            c,
            s.q,
            np.log(s.q + 1e-7),
            np.log(s.d + 1e-7),
            np.log(s.e + 1e-7),
            np.log(len(s.y)),
            s.bad.mean(),
            len(s.seq),
            np.log(s.R),
            s.prev,
        ].astype("f4")
        return s


def root_state(x, i=-1, off=()):
    """the observed window: normalised, with the step at which its values were stored"""
    y = (x - x.mean()) / (x.std() + 1e-300)
    d = 0.0 if "store" in off else store_step(y)
    d = d if d < STORE else 0.0
    return State(y, np.zeros(len(y), bool), d, d, 0.0, root=i).feat()


def peel(s, op, par, lp=0.0, off=()):
    """remove op from state s; None when too little is left"""
    try:
        y, bad, q, d, e, th = undo(op, s.y, s.bad, s.q, s.d, s.e, s.sol, par, off)
    except Exception:
        return None
    if (
        op == "QUANT" and s.seq and s.seq[-1] == "MA" and s.prev[0] > 0.9
    ):  # an average of w lattice values lies on a lattice of step q/w
        th = dict(q=s.par[-1]["w"] * float(np.exp(s.prev[1]) - 1e-5))
        q = q if "step" in off else th["q"]
    if "undo" in off:
        y, bad, q, d, e = s.y, s.bad, s.q, s.d, s.e
    if len(y) < 24 or (~bad).sum() < 20 or not np.isfinite(y).all() or y[~bad].std() < 1e-9:
        return None
    fr, ql = s.sol[10], s.sol[11]
    R = s.R * (th["r"] if op in ("HOLD", "LIN") else 1)
    return State(
        y,
        bad,
        q,
        d,
        e,
        s.done | (1 << IX[op]),
        R,
        (fr, np.log(ql + 1e-5), s.sol[15]),
        s.seq + (op,),
        s.par + (th,),
        lp,
        s.root,
    ).feat()


def last_op(orders):
    """preferred last operation among the accepted orders, and the orders that remain once it is removed"""
    if not orders or not orders[0]:
        return None, []
    c = {o[-1] for o in orders}
    a = min(c, key=PRI.index)
    return a, [o[:-1] for o in orders if o[-1] == a]


# ---------------------------------------------------------------- training states
def _walk(a):
    """follow the true history from the last operation to the first. par: predicted smoother parameters, or None to stop at the smoother"""
    x, orders, par, i, off = a
    s = root_state(x, i, off)
    out = []
    od = orders
    while True:
        op, od = last_op(od)
        out.append((s.f, STOP if op is None else IX[op], i, len(s.seq)))
        if op is None or (par is None and op in ("MA", "EMA", "MED")):
            break
        s = peel(s, op, par, 0.0, off)
        if s is None:
            break
    return out


def _one_thread():
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


def pmap(f, items, procs=PROCS, chunk=64):
    if procs < 2 or len(items) < 200:
        return [f(a) for a in items]
    with Pool(procs, initializer=_one_thread) as p:
        return p.map(f, items, chunksize=chunk)


GB = dict(
    n_estimators=260,
    learning_rate=0.06,
    num_leaves=31,
    min_child_samples=25,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.35,
    reg_lambda=2.0,
    verbose=-1,
    n_jobs=THREADS,
)


class ParamHeads:
    """window lengths of MA and MED, coefficient of EMA, read from the state in which the smoother is the last operation"""

    def fit(s, F, op, th, seed=0):
        k = dict(GB, n_estimators=120, random_state=seed)
        s.m = {}
        for o in ("MA", "MED"):
            j = np.flatnonzero(op == IX[o])
            s.m[o] = lgb.LGBMClassifier(**k).fit(F[j], [th[i]["w"] for i in j])
        j = np.flatnonzero(op == IX["EMA"])
        s.m["EMA"] = lgb.LGBMRegressor(**k).fit(F[j], [th[i]["alpha"] for i in j])
        return s

    def predict(s, F):
        return {o: s.m[o].predict(F) for o in s.m}


def true_theta(sample):
    return {o: t for o, t in sample["chain"]}


class Peeler:
    def __init__(s, seed=0, procs=PROCS, gb=None, off=(), drop=()):
        s.off, s.cols = tuple(off), np.array(
            [i for i, n in enumerate(FNAMES) if not any(n.startswith(z) for z in drop)]
        )
        s.seed, s.procs, s.gb = seed, procs, dict(GB, random_state=seed, **(gb or {}))

    def fit(s, S, cache=None):
        """S: list of samples from the training domains"""
        items = [(a["x"], a["orders"], None, i, s.off) for i, a in enumerate(S)]
        if cache is not None and "T" in cache:
            s.states = cache["T"]
            s.heads = cache["H"]
        else:
            A = pmap(_walk, items, s.procs)
            F = np.array([w[-1][0] for w in A])
            op = np.array([w[-1][1] for w in A])
            T = [true_theta(a) for a in S]
            th = [T[i].get(OPS[o], {}) if o < 8 else {} for i, o in enumerate(op)]
            sid = np.array([a["dom"] + a["sid"] for a in S])
            u = np.unique(sid)
            rng = np.random.default_rng(0)
            grp = dict(zip(u, rng.integers(0, 3, len(u))))
            g = np.array([grp[z] for z in sid])
            sm = op < 3
            par = [None] * len(S)
            for k in range(3):  # cross-fitted parameters, so that training states carry realistic errors
                tr = sm & (g != k)
                te = np.flatnonzero(sm & (g == k))
                h = ParamHeads().fit(F[tr], op[tr], [th[i] for i in np.flatnonzero(tr)])
                P = h.predict(F[te])
                for a, i in enumerate(te):
                    par[i] = P[OPS[op[i]]][a]
            s.heads = ParamHeads().fit(F[sm], op[sm], [th[i] for i in np.flatnonzero(sm)], s.seed)
            todo = [(S[i]["x"], S[i]["orders"], par[i], i, s.off) for i in np.flatnonzero(sm)]
            B = pmap(_walk, todo, s.procs)
            s.states = [w for w in A]
            for i, w in zip(np.flatnonzero(sm), B):
                s.states[i] = w
            if cache is not None:
                cache["T"] = s.states
                cache["H"] = s.heads
        X = np.array([r[0] for w in s.states for r in w])
        y = np.array([r[1] for w in s.states for r in w])
        s.policy = lgb.LGBMClassifier(**s.gb).fit(X[:, s.cols], y)
        return s

    def slim(s, fn):
        """store the trained version without its training states"""
        import pickle

        st, s.states = s.states, None
        pickle.dump(s, open(fn, "wb"))
        s.states = st

    def decode(s, X, keep=0.01, width=12, maxdepth=5, greedy=False):
        """weighted tree of histories for all windows. Returns per window a list of (operations from the last to the first, weight, parameters, state)"""
        n = len(X)
        leaves = [[] for _ in range(n)]
        front = pmap(_root, [(i, x, s.off) for i, x in enumerate(X)], s.procs)
        for depth in range(maxdepth + 1):
            if not front:
                break
            F = np.array([a.f for a in front])
            P = s.policy.predict_proba(F[:, s.cols])
            M = np.ones_like(P)
            for k in range(8):
                M[:, k] = [not any((a.done >> j) & 1 for j in np.flatnonzero(CAT == CAT[k])) for a in front]
            P = P * M
            P /= P.sum(1, keepdims=True)
            par = s.heads.predict(F)
            jobs = []
            for i, a in enumerate(front):
                for k in (np.argsort(-P[i])[:1] if greedy else np.argsort(-P[i])):
                    lp = a.lp + np.log(P[i, k] + 1e-300)
                    if not greedy and lp < np.log(keep) and not (k == np.argmax(P[i]) and lp > np.log(keep / 4)):
                        continue
                    if k == STOP or depth == maxdepth:
                        leaves[a.root].append((a.seq, float(np.exp(lp)), a.par, a))
                    else:
                        jobs.append((a, OPS[k], par[OPS[k]][i] if k < 3 else None, lp, s.off))
            by = {}
            for j in jobs:
                by.setdefault(j[0].root, []).append(j)
            jobs = [j for v in by.values() for j in sorted(v, key=lambda t: -t[3])[:width]]
            nxt = pmap(_peel, jobs, s.procs, 32)
            front = []
            for j, b in zip(jobs, nxt):
                if b is None:
                    leaves[j[0].root].append((j[0].seq + (j[1],), float(np.exp(j[3])), j[0].par + ({},), j[0]))
                else:
                    front.append(b)
        return leaves


def _root(a):
    return root_state(a[1], a[0], *a[2:])


def _peel(j):
    return peel(*j)


def marginals(leaves):
    M = np.zeros((len(leaves), 8))
    for i, L in enumerate(leaves):
        z = sum(p for _, p, _, _ in L) + 1e-12
        for q, p, _, _ in L:
            for o in q:
                M[i, IX[o]] += p / z
    return M


def best(leaves):
    """most probable history of each window, first operation first"""
    out = []
    for L in leaves:
        q = max(L, key=lambda t: t[1])
        out.append((list(q[0][::-1]), q[1], list(q[2][::-1])))
    return out
