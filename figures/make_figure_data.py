"""Collects the results and two example signals for draw_figures.py in <results>/figure_data.json."""

import sys, os, glob

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from common import *
from exif import public

L = lambda a: np.asarray(a, float).tolist()


def example_chain():
    """Fig. 1: rounding, interpolation, and clipping of one simulated signal, and the samples that remain after each removal"""
    rng = np.random.default_rng(12)
    n = FR
    t = np.arange(n)
    u = np.convolve(np.cumsum(rng.normal(size=n + 40)), np.hanning(9) / 4, "valid")[:n]
    u = np.sin(t / 1.02) * 1.15 + 0.7 * np.sin(t / 2.6 + 1) + 0.12 * rng.normal(size=n)
    r = 5
    q = 0.42
    level = 0.98
    c1 = ops.apply_op(u, "QUANT", dict(q=q, b=0.0))
    c2 = ops.apply_op(c1, "LIN", dict(r=r, ph=0))
    c3 = ops.apply_op(c2, "CLIP", dict(side=1, level=level))
    M = r * 15 + 1
    last = len(c2) - 1

    def score(p):
        z = c3[p : p + M]
        m = z >= level - 1e-9
        e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        return (
            (len(e) // 2 >= 3) * 10
            + min(m.sum(), 12) * 0.3
            + (z.min() < -1.5) * 4
            + (m[:4].sum() == 0)
            + (m[-4:].sum() == 0)
        )

    s = max(range(last % r, last - M, r), key=score)
    k = int(np.ceil(n / r)) + 3
    kn = slice(s // r, s // r + len(range(0, M, r)))
    assert np.allclose(c1[-k:][kn], c2[s : s + M][::r])
    return dict(w=L(c3[s : s + M]), ks=L(u[-k:][kn]), kq=L(c1[-k:][kn]), level=level, q=q, r=r)


def example_traces():
    """Fig. 2(a) and (c): one electric-load excerpt after each operation, with the samples that show the trace"""
    x, _ = ops.base_draw(np.random.default_rng(8), data.build_pools()["load"], FR)
    n = 64
    ex = {}
    TH = dict(
        MA=dict(w=7),
        EMA=dict(alpha=0.3),
        MED=dict(w=5),
        QUANT=dict(q=0.42, b=0.0),
        LIN=dict(r=5, ph=0),
        HOLD=dict(r=5, ph=0),
        CLIP=dict(side=1, level=float(np.quantile(x[-200:], 0.84))),
        GAP=dict(runs=[(TAIL + a + n, l) for a, l in ((-14, 11), (-39, 9))]),
    )
    for o in TH:
        y = ops.apply_op(x, o, TH[o])
        s = len(y) - TAIL - n
        z = y[s : s + n]
        m = np.zeros(n, bool)
        d1 = np.abs(np.diff(z)) < 1e-9
        d2 = np.abs(np.diff(z, 2)) < 1e-9
        if o in ("HOLD", "MED", "QUANT", "CLIP"):
            m[1:] |= d1
            m[:-1] |= d1
        if o in ("LIN", "GAP"):
            m[1:-1] |= d2
        if o == "CLIP":
            m &= z > z.max() - 1e-9
        ex[o] = dict(z=L(z), mark=m.astype(int).tolist(), raw=L(x[-TAIL - n : -TAIL]) if len(y) == len(x) else None)
    k = x[-200:-186]
    return ex, L((k - k.mean()) / k.std())


def outdoor_example(q):
    """Fig. 6(a): 14 hours of the outdoor temperature"""
    x = public.load()["Appliances"][1]["T_out"]
    s = 3 * 144
    n = 14 * 6 + 1
    t = np.arange(n)
    return dict(hours=L(t / 6), temp=L(x[s : s + n]), knot=((t + s) % q["ratio"] == q["phase"]).astype(int).tolist())


if __name__ == "__main__":
    T = load("theory.json")
    M = load("main.json")
    P = load("parameters.json")
    ex, knots = example_traces()
    D = dict(
        fig1=example_chain(),
        fig2=dict(
            examples=ex,
            knots=knots,
            ops=T["ops"],
            commute=T["commute"],
            survival=T["survival"],
            curve=T["limit_normal"],
            curve_measured=T["limit_measured"],
        ),
    )
    for k in ("PEEL", "One-step"):
        M["methods"][k]["domain_full"] = P[k]["dom_full"]
    A = [r for f in sorted(glob.glob(RES + "range_f*.json")) for r in json.load(open(f))]
    D.update(main=M, cover=P["PEEL"]["kept"], wide=A)
    D["bylen"] = {
        m: [
            list(range(6)),
            [np.mean([r["by_len"][k] for r in A if r["test"] == "main" and r["method"] == m]) for k in range(5)]
            + [np.mean([r["chain"] for r in A if r["test"] == "depth" and r["method"] == m])],
        ]
        for m in ("PEEL", "one", "MultiRocket")
    }
    C = load("collections.json")
    w = [z for z in C["windows"] if z["typ"] == 0]
    mean = lambda q, f: float(np.mean([f(z) for z in q]))
    D["field"] = dict(
        sets={
            d: dict(
                PEEL=mean([z for z in w if z["dom"] == d], lambda z: z["peel_ok"]),
                one=mean([z for z in w if z["dom"] == d], lambda z: z["one_ok"]),
            )
            for d in dict.fromkeys(z["dom"] for z in w)
        },
        under={},
    )
    for l in ("none", "CLIP", "GAP", "EMA", "QUANT", "MA", "MED"):
        v = [z for z in C["covered"] if z["late"] == l and z["r"] <= 6]
        D["field"]["under"][l] = dict(
            PEEL=mean(v, lambda z: z["peel"] == z["r"]),
            one=mean(v, lambda z: z["one"] and z["one_r"] == z["r"]),
            line=mean(v, lambda z: z["line"] > 0.5 and z["line_r"] == z["r"]),
        )
    Q = load("outdoor.json")["columns"]
    D.update(knots=Q, fig6=outdoor_example(Q["T_out"]), forecast=load("forecast.json"), dev=load("devices.json"))
    store(D, "figure_data.json")
