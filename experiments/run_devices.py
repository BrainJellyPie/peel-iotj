"""Classification on simulated devices with unknown processing (Section VI-F, Section S-VII, Table S-XV, Fig. 6(e)).
usage: python experiments/run_devices.py devices | align | further    [task,...]
devices : accuracy with histories from PEEL, from the single-pass classifier, from random candidates, and with the true chain
align   : alignment of the feature statistics to each device, and accuracy without any processing
further : accuracy on 60 further windows of each device that take no part in the recovery"""

from common import *
import pandas as pd, scipy.io as sio
from collections import Counter, defaultdict
from exif.config import DATA
from exif.traces import store_step, STORE

NDEV, NW, NTR = size(40, 3), 60, size(1600, 300)


def sources():
    """{task: (training signals, test signals, fold in which the domain of the task is absent from training)}"""
    S = {}
    C = {97: 0, 98: 0, 99: 0, 100: 0}
    tr, te = [], []
    for k, b in enumerate((105, 118, 130, 169, 185, 197, 209, 222, 234)):
        C.update({b + i: k + 1 for i in range(4)})
    for n, y in C.items():
        m = sio.loadmat(DATA + f"x/cwru/cwru/{n}.mat")
        v = [m[k].ravel() for k in m if k.endswith("DE_time")][0][:120000].astype(float)
        (te if n - min(j for j in C if C[j] == y) == 3 else tr).append((v[None], y))
    S["Bearing fault"] = (tr, te, 0)
    tr, te = [], []
    for s in range(1, 11):
        a = pd.read_csv(DATA + f"x/mhealth/MHEALTHDATASET/mHealth_subject{s}.log", sep="\t", header=None).values
        y = a[:, 23].astype(int)
        for c in range(1, 13):
            i = np.flatnonzero(y == c)
            if len(i) > FR + 50:
                (te if s > 7 else tr).append((a[i][:, [14, 15, 16]].T.astype(float), c - 1))
    S["Activity"] = (tr, te, 1)
    p = pd.read_csv(DATA + "x/hydraulic/PS1.txt", sep="\t", header=None, dtype="f4").values.astype(float)
    y = pd.read_csv(DATA + "x/hydraulic/profile.txt", sep="\t", header=None).values[:, 3]
    lab = {v: k for k, v in enumerate(sorted(set(y)))}
    test = np.random.default_rng(0).random(len(p)) < 0.3
    S["Accumulator state"] = tuple(
        [(p[j][None, 700 : 700 + FR + 300], lab[y[j]]) for j in np.flatnonzero(q)] for q in (~test, test)
    ) + (2,)
    return S


def excerpts(rng, src, n):
    """n excerpts with balanced classes"""
    ys = np.array([y for _, y in src])
    cl = np.unique(ys)
    X, Y = [], []
    for i in range(n):
        y = cl[i % len(cl)]
        a = src[rng.choice(np.flatnonzero(ys == y))][0]
        o = int(rng.integers(0, a.shape[1] - FR + 1))
        X.append(a[:, o : o + FR])
        Y.append(y)
    return X, np.array(Y)


def push(X, chain, rng):
    """apply a chain to all channels of all excerpts. Filled gaps are drawn anew for each excerpt"""
    out = []
    for a in X:
        c = [
            (o, dict(t, runs=[(int(rng.integers(L + 2, len(a[0]) - 2)), L) for L in t["lens"]]) if o == "GAP" else t)
            for o, t in chain
        ]
        out.append(np.stack([ops.window(ops.run(z, c)) for z in a]))
    return np.array(out)


def device_chain(rng, X):
    """one chain per device with fixed operations, order, and parameters in the units of the signal"""
    while True:
        t = ops.draw_types(rng, (0, 0.3, 0.35, 0.2, 0.15))
        x = X[int(rng.integers(len(X)))][0]
        c = []
        s = np.mean([a[0].std() for a in X])
        for o in t:
            th = ops.draw_theta(rng, x, o, 1)
            if o == "QUANT":
                th = dict(q=float(s * np.exp(rng.uniform(np.log(0.02), np.log(0.3)))), b=0.0)
            if o == "GAP":
                th["lens"] = [L for _, L in th["runs"]]
            if o == "CLIP":
                v = np.concatenate([a[0] for a in X])
                p = rng.uniform(0.03, 0.12)
                th["level"] = float(np.quantile(v, 1 - p if th["side"] > 0 else p))
            c.append((o, th))
            x = ops.apply_op(x, o, th)
        if not ops.noble(c):
            return c


def write(T, step):
    return np.round(T / step) * step if step else T


def alive(T):
    return [a[0] for a in T if a[0].std() > 1e-9]


# ---------------------------------------------------------------- histories of a device
def pool_peel(P, T):
    """weights of whole histories added over the windows of a device, and their parameters in the units of the signal"""
    V = defaultdict(float)
    par = defaultdict(list)
    X = alive(T)
    for x, l in zip(X, P.decode(X)):
        m, s = x.mean(), x.std()
        for q, p, th, _s in l:
            V[q[::-1]] += p
            if p < 0.3:
                continue
            for o, t in zip(q, th):
                if not t:
                    continue
                par[o].append(
                    t["q"] * s
                    if o == "QUANT"
                    else (
                        (t["side"], t["level"] * s + m)
                        if o == "CLIP"
                        else (
                            t["r"]
                            if o in ops.UP
                            else t["alpha"] if o == "EMA" else t["share"] if o == "GAP" else t["w"]
                        )
                    )
                )
    return V, par


def pool_single(T, o, ch):
    """the same for the single-pass classifier. Step, level, and filled share are read from the measurements as in PEEL"""
    V = defaultdict(float)
    par = defaultdict(list)
    sl = bl.SL
    for x, h, c in zip(alive(T), o, ch):
        V[tuple(c)] += 1
        m, s = x.mean(), x.std()
        st = peel.root_state(x)
        v = st.y
        for op in c:
            if op == "QUANT":
                par[op].append(st.sol[11] * s)
            elif op == "CLIP":
                par[op].append((int(st.sol[13]), (v.max() if st.sol[13] > 0 else v.min()) * s + m))
            elif op in ops.UP:
                par[op].append(int(h[sl["r"]].argmax() + 2))
            elif op == "EMA":
                par[op].append(float(np.clip(h[sl["alpha"]][0], 0.05, 0.95)))
            elif op == "GAP":
                par[op].append(traces.undo("GAP", v, st.bad, st.q, st.d, st.e, st.sol, None)[5]["share"])
            elif op == "MA":
                par[op].append(int(h[sl["ma"]].argmax() + 3))
            else:
                par[op].append(int(h[sl["med"]].argmax() * 2 + 3))
    return V, par


def settle(seq, par):
    """one parameter per operation: the most frequent integer, the median of real numbers, the most extreme level"""
    c = []
    mode = lambda v: Counter(v).most_common(1)[0][0]
    for o in seq:
        v = par.get(o)
        if not v:
            continue
        if o == "QUANT":
            c.append((o, dict(q=float(np.median(v)), b=0.0)))
        elif o == "CLIP":
            sd = mode([z[0] for z in v])
            lv = [z[1] for z in v if z[0] == sd]
            c.append((o, dict(side=sd, level=float(max(lv) if sd > 0 else min(lv)))))
        elif o in ops.UP:
            c.append((o, dict(r=int(mode(v)), ph=0)))
        elif o == "EMA":
            c.append((o, dict(alpha=float(np.median(v)))))
        elif o == "GAP":
            c.append((o, dict(lens=[7] * max(1, int(round(float(np.median(v)) * FR / 7))))))
        else:
            c.append((o, dict(w=int(mode([int(z) for z in v])))))
    return c


def relative(e, b):
    """history relative to the reference signals: operations that both share at the start of their histories are left out"""
    i = 0
    same = lambda x, y: x[0] == y[0] and (x[0] != "QUANT" or abs(np.log(x[1]["q"] / y[1]["q"])) < 0.2)
    while i < min(len(e), len(b)) and same(e[i], b[i]):
        i += 1
    return e[i:]


def candidates(V, par, ref, top=5):
    """the histories with the largest weights and the same histories without one of their operations"""
    C = {}
    for q in sorted(V, key=V.get, reverse=True)[:top]:
        e = relative(settle(q, par), ref)
        for z in [e] + [e[:i] + e[i + 1 :] for i in range(len(e))]:
            C.setdefault(tuple(o for o, _ in z), z)
    return C


def trace_means(T):
    F = np.array([s.f[: peel.NF] for s in peel.pmap(peel._root, list(enumerate(alive(T))), 1)])
    return F.mean(0), F.std(0)


def memory_step(T):
    """step at which a device stores its values, 0 when none is found"""
    X = alive(T)
    s = [store_step((a - a.mean()) / a.std()) * a.std() for a in X]
    z = [v for v, a in zip(s, X) if 0 < v < STORE * a.std()]
    return float(np.median(z)) if len(z) > len(s) / 2 else 0.0


def match(C, T, Xr, rng):
    """the candidate whose mean trace measurements on processed reference signals are closest to those of the device"""
    m, s = trace_means(T)
    best = None
    st = memory_step(T)
    for z in C.values():
        if ops.noble(z):
            continue
        mc, sc = trace_means(write(push(Xr, z, rng), st))
        d = float(np.minimum(np.abs(mc - m) / (np.sqrt((s**2 + sc**2) / 2) + 1e-3), 3.0).mean())
        if best is None or d < best[0]:
            best = (d, z)
    return best[1]


# ---------------------------------------------------------------- classifier
def rocket_fit(A, y, seed=0):
    """MiniRocket with a ridge classifier. Returns the feature function, the mean and spread of the features, and the classifier"""
    sys.path.insert(0, EXT + "minirocket/minirocket-main/code")
    import minirocket as mr
    from sklearn.linear_model import RidgeClassifierCV

    nz = lambda Z: ((Z - Z.mean(-1, keepdims=True)) / (Z.std(-1, keepdims=True) + 1e-9)).astype("f4")
    np.random.seed(seed)
    A = nz(A)
    par = [mr.fit(A[:, k], 1680) for k in range(A.shape[1])]
    f = lambda Z: np.concatenate([mr.transform(nz(Z)[:, k].copy(), par[k]) for k in range(Z.shape[1])], 1)
    F = f(A)
    m, s = F.mean(0), F.std(0) + 1e-3
    return f, m, s, RidgeClassifierCV(np.logspace(-1, 4, 8)).fit((F - m) / s, y)


def accuracy(M, Z, y):
    return float((M[3].predict((M[0](Z) - M[1]) / M[2]) == y).mean())


def setup(ds, src):
    """reference signals and the 40 devices of a task: (labels, chain, step, processed windows, raw windows, further windows, their labels)"""
    tr, te, fold = src
    rng = np.random.default_rng(21)
    Xr, yr = excerpts(rng, tr, NTR)
    raw = np.array([ops_window(a) for a in Xr])
    for a in Xr * 2:
        push([a], device_chain(rng, Xr[:200]), rng)  # advances the random numbers that the devices are drawn from
    g = np.random.default_rng(22)
    sd = np.mean([a[0].std() for a in Xr])
    D = []
    for d in range(NDEV):
        Xe, ye = excerpts(rng, te, NW)
        c = device_chain(rng, Xr[:200])
        st = float(sd * np.exp(g.uniform(np.log(1e-6), np.log(1e-3)))) if g.random() < 0.5 else 0.0
        T = write(push(Xe, c, rng), st)
        r2 = np.random.default_rng(50000 + d)
        X2, y2 = excerpts(r2, te, NW)
        D.append((ye, c, st, T, np.array([ops_window(a) for a in Xe]), write(push(X2, c, r2), st), y2))
        rng = np.random.default_rng(1000 + d)
    return Xr, yr, raw, D, fold


def ops_window(a):
    return a[:, -(W + TAIL) : -TAIL]


def random_chains(Xr, yr):
    g = np.random.default_rng(77)
    return rocket_fit(np.array([push([a], device_chain(g, Xr[:200]), g)[0] for a in Xr * 8]), np.tile(yr, 8))


def reference(P, raw):
    V, par = pool_peel(P, raw[:300])
    return settle(max(V, key=V.get), par)


def matching_set(Xr):
    return [Xr[i] for i in np.random.default_rng(4).permutation(len(Xr))[:120]]


def names(c):
    return [o for o, _ in c]


def devices(ds, src):
    Xr, yr, raw, D, fold = setup(ds, src)
    P = peeler(fold)
    base = rocket_fit(raw, yr)
    agm = random_chains(Xr, yr)
    ref = reference(P, raw)
    Xc = matching_set(Xr)
    g3 = np.random.default_rng(5)
    out = []
    print(ds, "reference classifiers ready", flush=True)
    F = lambda T: np.array([peel.root_state(a).f for a in alive(T)])
    o = single_pass(*single_pass_sets(fold_data(windows(), fold)[0]), [F(raw[:300])] + [F(d[3]) for d in D])
    V1, p1 = pool_single(raw[:300], *o[0])
    ref1 = settle(max(V1, key=V1.get), p1)
    for d, (ye, c, st, T, *_x) in enumerate(D):
        q = np.random.default_rng(3000 + d)
        C = candidates(*pool_peel(P, T), ref)
        r = dict(
            task=ds, device=d, chain=names(c), step=st, untreated=accuracy(base, T, ye), augmented=accuracy(agm, T, ye)
        )
        e = dict(peel=match(C, T, Xc, q))
        e["one"] = match(candidates(*pool_single(T, *o[1 + d]), ref1), T, Xc, q)
        e["random"] = match({i: device_chain(g3, Xr[:200]) for i in range(max(len(C), 12))}, T, Xc, q)
        e["true"] = c
        for nm, z in e.items():
            r[nm + "_chain"] = names(z)
            r[nm] = accuracy(rocket_fit(push(Xr, z, q), yr), T, ye)
        out.append(r)
        print(
            ds,
            d + 1,
            {
                k: round(np.mean([y[k] for y in out]), 3)
                for k in ("untreated", "augmented", "random", "one", "peel", "true")
            },
            flush=True,
        )
    return out


def align(ds, src):
    Xr, yr, raw, D, fold = setup(ds, src)
    base = rocket_fit(raw, yr)
    out = []
    for d, (ye, c, st, T, clean, *_x) in enumerate(D):
        F = base[0](T)
        out.append(
            dict(
                task=ds,
                device=d,
                aligned=float((base[3].predict((F - F.mean(0)) / (F.std(0) + 1e-3)) == ye).mean()),
                clean=accuracy(base, clean, ye),
            )
        )
    print(ds, {k: np.mean([o[k] for o in out]).round(4) for k in ("aligned", "clean")}, flush=True)
    return out


def further(ds, src):
    Xr, yr, raw, D, fold = setup(ds, src)
    P = peeler(fold)
    agm = random_chains(Xr, yr)
    ref = reference(P, raw)
    Xc = matching_set(Xr)
    out = []
    for d, (ye, c, st, T, _c, T2, y2) in enumerate(D):
        q = np.random.default_rng(3000 + d)
        eP = match(candidates(*pool_peel(P, T), ref), T, Xc, q)
        out.append(
            dict(
                task=ds,
                device=d,
                augmented=accuracy(agm, T2, y2),
                peel=accuracy(rocket_fit(push(Xr, eP, q), yr), T2, y2),
                true=accuracy(rocket_fit(push(Xr, c, q), yr), T2, y2),
            )
        )
    print(ds, {k: np.mean([o[k] for o in out]).round(4) for k in ("augmented", "peel", "true")}, flush=True)
    return out


if __name__ == "__main__":
    f = dict(devices=devices, align=align, further=further)[sys.argv[1]]
    S = sources()
    fn = sys.argv[1] + ".json"
    out = load(fn) if os.path.exists(RES + fn) else []
    for ds in sys.argv[2].split(",") if len(sys.argv) > 2 else S:
        if not any(r["task"] == ds for r in out):
            r = f(ds, S[ds])
            out = (load(fn) if os.path.exists(RES + fn) else []) + r
            store(out, fn)
