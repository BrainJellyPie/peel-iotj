"""The 18 public collections, which are absent from training and design, processed with the pandas library (Table S-XI, Section S-V, Fig. 5(a)),
and interpolation that lies below a later operation, found by PEEL, by the single-pass classifier, and by a direct test for straight lines (Table S-XII, Fig. 5(b)).
usage: python experiments/run_collections.py"""

from common import *
import pandas as pd
from scipy import stats
from exif import public

PL = {}  # signals of the collections, shared with the worker processes
NOT_USED = (
    "T_out",
    "Press_mm_hg",
    "RH_out",
    "Windspeed",
    "Visibility",
    "Tdewpoint",
    "rv1",
    "rv2",
)  # outdoor and random variables of the Appliances data


def signals():
    P = {}
    for ds, (dt, cols) in public.load().items():
        L = [
            (c, s)
            for c, x in cols.items()
            if not (ds == "Appliances" and c in NOT_USED)
            for s in data._segments(np.asarray(x, float), FR)
        ]
        if L:
            P[ds] = dict(
                x=np.concatenate([s for _, s in L]),
                off=np.r_[0, np.cumsum([len(s) for _, s in L])],
                sid=np.array([ds + c for c, _ in L]),
            )
    return P


def usable(draw=None):
    """collections with at least one usable excerpt"""
    PL.update(PL or signals())
    ok = []
    for d in PL:
        try:
            (draw or ops.base_draw)(np.random.default_rng(0), PL[d], FR)
            ok.append(d)
        except (RuntimeError, ValueError) as e:
            print("no usable excerpt", d, e)
    return ok


# ---------------------------------------------------------------- the operations as functions of pandas
def pstep(s, o, th):
    if o == "MA":
        return s.rolling(th["w"]).mean().dropna()
    if o == "EMA":
        return s.ewm(alpha=th["alpha"]).mean()
    if o == "MED":
        return s.rolling(th["w"]).median().dropna()
    if o == "QUANT":
        return (s * th["c"]).round(th["d"]) / th["c"]
    if o in ("LIN", "HOLD"):
        dt = int((s.index[1] - s.index[0]).total_seconds())
        z = s.resample(f"{dt//th['r']}s")
        return z.interpolate("linear") if o == "LIN" else z.ffill()
    if o == "CLIP":
        return s.clip(upper=th["level"]) if th["side"] > 0 else s.clip(lower=th["level"])
    if o == "GAP":
        z = s.copy()
        n = len(z)
        for a, L in th["runs"]:
            z.iloc[max(n - a, 1) : max(n - a, 1) + L] = np.nan
        z.iloc[0] = s.iloc[0]
        z.iloc[-1] = s.iloc[-1]
        return z.interpolate("linear")


def series(x):
    return pd.Series(x, index=pd.date_range("2024-01-01", periods=len(x), freq="3600s"))


def one_step(x, o, th):
    return pstep(series(x), o, th).values


def prun(x, ch, cut):
    s = series(x)
    for o, th in ch:
        s = pstep(s, o, th)
    v = s.values
    v = v[: len(v) - cut] if cut else v
    return v[-(W + TAIL) : -TAIL]


COMMON = [
    "S",
    "CLIP",
    "GAP",
    "U",
    "QUANT",
]  # order that is common in practice: smoothing, clipping, gap filling, resampling, rounding


def types(rng, typical):
    if not typical:
        return [str(o) for o in ops.draw_types(rng)]
    K = int(rng.choice(5, p=(0.10, 0.25, 0.30, 0.20, 0.15)))
    s = sorted(rng.choice(5, size=K, replace=False)) if K else []
    return [
        (
            str(("MA", "EMA", "MED")[rng.integers(3)])
            if COMMON[i] == "S"
            else str(("LIN", "HOLD")[rng.integers(2)]) if COMMON[i] == "U" else COMMON[i]
        )
        for i in s
    ]


def one(rng, pool, typical):
    """one window with its chain and all accepted orders"""
    while True:
        t = types(rng, typical)
        x0, sid = ops.base_draw(rng, pool, FR)
        x = x0
        ch = []
        ups = {i: int(rng.choice(ops.RATIOS)) for i, o in enumerate(t) if o in ops.UP}
        cut = int(rng.integers(next(iter(ups.values())))) if ups else 0
        try:
            for i, o in enumerate(t):
                th = ops.draw_theta(rng, x, o, ups[max(ups)] if ups and max(ups) > i else 1)
                if o in ops.UP:
                    th = dict(r=ups[i])
                if o == "QUANT":
                    d = int(rng.integers(0, 3))
                    th = dict(d=d, c=10.0**-d / th["q"], q=th["q"])
                ch.append((o, th))
                x = one_step(x, o, th)
            out = prun(x0, ch, cut)
            if len(out) < W or not np.isfinite(out).all() or out.std() < 1e-6 or ops.noble(ch):
                continue
            if any(
                (
                    len(y := prun(x0, ch[:i] + ch[i + 1 :], cut)) < W
                    or (np.abs(y - out) > 1e-9).sum() < (3 if o == "CLIP" else 5)
                )
                for i, (o, _) in enumerate(ch)
                if o not in ops.UP
            ):
                continue
            od = [[o for o, _ in ch]]
            k = {o: i for i, (o, _) in enumerate(ch)}
            for p in itertools.permutations(range(len(ch))):
                if p == tuple(range(len(ch))):
                    continue
                c = [ch[i] for i in p]
                alt = [c]
                if "CLIP" in k and "QUANT" in k and p.index(k["QUANT"]) < p.index(k["CLIP"]) and k["CLIP"] < k["QUANT"]:
                    q = ch[k["QUANT"]][1]
                    g = round(ch[k["CLIP"]][1]["level"] * q["c"], q["d"]) / q["c"]
                    alt.append([(o, dict(h, level=g)) if o == "CLIP" else (o, h) for o, h in c])
                for z in alt:
                    y = prun(x0, z, cut)
                    if len(y) == W and np.nanmax(np.abs(y - out)) < 1e-9 and np.isfinite(y).all():
                        od.append([o for o, _ in z])
                        break
        except (ValueError, IndexError):
            continue
        gain = 10 ** rng.uniform(0, 1)
        v = out * gain
        u = rng.integers(3)  # full precision, single precision, or text with five decimals
        if u == 1:
            v = v.astype("f4").astype(float)
        if u == 2:
            v = np.array([float("%.5f" % z) for z in v])
        return dict(x=v, chain=ch, orders=od, sid=sid, store=int(u), gain=gain, cut=cut)


def job(a):
    ds, k, typ, n = a
    rng = np.random.default_rng(9000 + 100 * k + typ)
    return [dict(one(rng, PL[ds], typ), dom=ds, typ=typ) for _ in range(n)]


def draw_windows(n=size(120, 8), first=0, draw=None):
    """n windows for each collection and order (typ 0: random order, 1: common order)"""
    ok = usable(draw)
    with Pool(PROCS) as p:
        return [
            a
            for q in p.map(job, [(d, first + k, typ, n) for k, d in enumerate(ok) for typ in (0, 1)], chunksize=1)
            for a in q
        ]


def truth_pandas(a):
    """parameters in window units after the known delay of the trailing filters"""
    th = a["chain"]
    g, sd, m = a["gain"], a["x"].std(), a["x"].mean()
    o = {}
    up = None
    c = [z for z, _ in th]
    for z, t in th:
        if z in ops.UP:
            o["r"] = t["r"]
            base = W + TAIL + a["cut"] - 1
            up = 0
        elif z in ("MA", "MED"):
            o["w_ma" if z == "MA" else "w_med"] = t["w"]
            if up is not None:
                up += t["w"] // 2
        elif z == "EMA":
            o["alpha"] = t["alpha"]
        elif z == "QUANT":
            o["q"] = t["q"] * g / sd
        elif z == "CLIP":
            o["level"] = (t["level"] * g - m) / sd
    if up is not None:
        o["ph"] = int((base + up) % o["r"])
    if "CLIP" in c and "QUANT" in c and c.index("CLIP") < c.index("QUANT"):
        o["ltol"] = 0.02 + 0.5 * o["q"]
    return o


# ---------------------------------------------------------------- direct test
def line_test(x):
    """share of samples on the line through their two neighbors, between the knots and at the knots, for the ratio and phase that separate the two shares most"""
    u = np.unique(np.round(x[np.isfinite(x)], 9))
    d = np.diff(u)
    d = d[d > 1e-7 * max(1, np.nanstd(x))]
    q = float(np.min(d)) if len(d) else 0.0
    d2 = np.abs(x[2:] - 2 * x[1:-1] + x[:-2])
    ok = np.isfinite(d2) & ~((x[2:] == x[1:-1]) & (x[1:-1] == x[:-2]))
    z = d2 <= 1.01 * q + 1e-7 * np.nanstd(x)
    t = np.arange(1, len(x) - 1)
    best = (-9, 0, 0, 0, 0)
    for r in range(2, 13):
        for p in range(r):
            k = (t % r == p) & ok
            o = (t % r != p) & ok
            if k.sum() < 30 or o.sum() < 30:
                continue
            a, b = z[o].mean(), z[k].mean()
            if a - b > best[0] + 1e-3:
                best = (float(a - b), r, p, float(a), float(b))
    return dict(step=q, gap=best[0], ratio=best[1], phase=best[2], between=best[3], at_knots=best[4])


def covered(ok, n=size(24, 3)):
    """linear interpolation followed by one other operation"""
    rng = np.random.default_rng(77)
    B = []
    for d in ok:
        for late in ("none", "QUANT", "CLIP", "GAP", "MED", "MA", "EMA"):
            c = 0
            while c < n:
                x, sid = ops.base_draw(rng, PL[d], FR)
                r = int(rng.choice([2, 3, 4, 5, 6, 8, 10, 12]))
                u = one_step(x, "LIN", dict(r=r))[-FR:]
                u2 = u
                if late != "none":
                    th = ops.draw_theta(rng, u, late, 1)
                    if late == "QUANT":
                        th = dict(d=1, c=0.1 / th["q"], q=th["q"])
                    u2 = one_step(u, late, th)
                cut = int(rng.integers(r))
                v = u2[: len(u2) - cut] if cut else u2
                v = v[-(W + TAIL) : -TAIL]
                if (
                    len(v) < W
                    or not np.isfinite(v).all()
                    or v.std() < 1e-6
                    or (
                        late != "none"
                        and (np.abs(v - (u[: len(u) - cut] if cut else u)[-(W + TAIL) : -TAIL]) > 1e-9).sum() < 3
                    )
                ):
                    continue
                B.append(dict(x=v * 10 ** rng.uniform(0, 1), r=r, late=late, dom=d))
                c += 1
        for _ in range(size(100, 5)):
            x, sid = ops.base_draw(rng, PL[d], FR)
            B.append(dict(x=ops.window(x), r=0, late="no interpolation", dom=d))
    return B


if __name__ == "__main__":
    note_inversions()
    A = draw_windows()
    ok = list(dict.fromkeys(a["dom"] for a in A))
    B = covered(ok)
    P = peeler_all()
    print(len(A), "windows", flush=True)
    b = peel.best(P.decode([a["x"] for a in A]))
    bb = peel.best(P.decode([a["x"] for a in B]))
    (oa, ca), (ob, cb) = single_pass(*single_pass_all(), [feats(A), feats(B)])
    st = peel.pmap(peel._root, [(i, a["x"]) for i, a in enumerate(A)])
    R = dict(windows=[], covered=[])
    for a, h, c, o, s in zip(A, b, ca, oa, st):
        t = truth_pandas(a)
        e = [h[0] in a["orders"], list(c) in a["orders"]]
        H = [hits(h[0], par_peel(h[0], strip(h)), t), hits(c, par_single(o, c, s.sol, s.y, s.sol[11]), t)]
        R["windows"].append(
            dict(
                dom=a["dom"],
                typ=a["typ"],
                store=a["store"],
                K=len(a["chain"]),
                true=[o for o, _ in a["chain"]],
                peel=h[0],
                conf=float(h[1]),
                one=c,
                peel_ok=e[0],
                one_ok=e[1],
                peel_full=bool(e[0] and all(H[0].values())),
                one_full=bool(e[1] and all(H[1].values())),
            )
        )
    for a, h, c, o in zip(B, bb, cb, ob):
        l = line_test(a["x"])
        R["covered"].append(
            dict(
                dom=a["dom"],
                late=a["late"],
                r=a["r"],
                peel=next((t.get("r") for z, t in zip(h[0], h[2]) if z == "LIN"), None),
                peel_any="LIN" in h[0],
                one="LIN" in c,
                one_r=int(o[bl.SL["r"]].argmax() + 2),
                line=l["gap"],
                line_r=l["ratio"],
            )
        )
    R["summary"] = {}
    for ty, nm in enumerate(("random", "common")):
        v = [w for w in R["windows"] if w["typ"] == ty]
        M = {
            k: np.array([np.mean([w[k] for w in v if w["dom"] == d]) for d in ok])
            for k in ("peel_ok", "one_ok", "peel_full", "one_full")
        }
        s = R["summary"][nm] = {k: float(x.mean()) for k, x in M.items()}
        for k in ("ok", "full"):
            g = M["peel_" + k] - M["one_" + k]
            hw = stats.t.ppf(0.975, len(g) - 1) * g.std(ddof=1) / np.sqrt(len(g))
            s["lead_" + k] = [float(g.mean()), float(g.mean() - hw), float(g.mean() + hw)]
            s["smallest_lead_" + k] = float(g.min())
        print(nm, s)
    store(R, "collections.json")
