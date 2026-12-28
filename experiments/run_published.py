"""The 177 columns of the public collections as published, and the complete histories of the six outdoor variables of the Appliances data
(Section V-D, Section S-V, Table S-XIII, Fig. 6(a) and (b)).
usage: python experiments/run_published.py columns | outdoor | further_operation"""

from common import *
from collections import Counter, defaultdict
from exif import public
import run_collections as rc

OUTDOOR = ("T_out", "Tdewpoint", "RH_out", "Press_mm_hg", "Windspeed", "Visibility")


def cut(x, rng, m=size(40, 10)):
    """up to m windows without missing values, spread over the column. Windows with fewer than nine distinct values are left out"""
    ok = np.isfinite(x)
    c = np.r_[0, np.cumsum(~ok)]
    st = np.flatnonzero(c[W:] - c[:-W] == 0)
    out = []
    for i in rng.permutation(st)[:400]:
        v = x[i : i + W]
        if len(np.unique(v)) > 8 and np.abs(np.diff(v)).max() > 0:
            out.append((int(i), v))
        if len(out) == m:
            break
    return out


def grid(P, x, rng, m=size(40, 10)):
    """interpolation ratio and phase of a whole column, weighted over windows, and their share. (None, None) when no interpolation is found"""
    w = cut(x, rng, m)
    V = defaultdict(float)
    for (i, _), l in zip(w, P.decode([v for _, v in w])):
        z = sum(p for _, p, _, _ in l)
        for seq, p, th, _s in l:
            sh = 0
            hit = None
            for op, t in zip(seq, th):
                if op == "LIN" and "r" in t:
                    hit = (int(t["r"]), int((i + t["ph"] + sh) % t["r"]))
                    break
                if op == "EMA" and t:
                    sh += 1
            V[hit] += p / z
    k = max(V, key=V.get)
    return (*(k or (None, None)), V[k] / sum(V.values()))


def columns():
    P = peeler_all()
    rng = np.random.default_rng(11)
    R = []
    for ds, (dt, cols) in public.load().items():
        for c, x in cols.items():
            w = cut(x, rng)
            if len(w) < 3:
                continue
            L = P.decode([v for _, v in w])
            M = peel.marginals(L)
            u = np.unique(x[np.isfinite(x)])
            R.append(
                dict(
                    dataset=ds,
                    column=c,
                    interval=dt,
                    windows=len(w),
                    score={o: float(np.median(M[:, k])) for k, o in enumerate(OPS)},
                    at_min=float((x == u[0]).mean()),
                    at_max=float((x == u[-1]).mean()),
                    min=float(u[0]),
                    max=float(u[-1]),
                )
            )
        print(
            ds, "interpolation", [a["column"] for a in R if a["dataset"] == ds and a["score"]["LIN"] > 0.5], flush=True
        )
    store(R, "published_columns.json")
    for o in OPS:
        print(o, "operation score above 0.5 in", sum(a["score"][o] > 0.5 for a in R), "columns")


def on_step(x, st):
    return np.abs(x / st - np.round(x / st)) < 1e-6 * max(1, np.abs(x / st).max())


def outdoor():
    D = public.load()["Appliances"][1]
    P = peeler_all()
    R = {}
    for c in OUTDOOR:
        x = D[c]
        w = cut(x, np.random.default_rng(5))
        X = [v for _, v in w]
        L = P.decode(X)
        B = peel.best(L)
        V = defaultdict(float)
        for l in L:
            z = sum(p for _, p, _, _ in l)
            for seq, p, _, _ in l:
                V[">".join(seq)] += p / z / len(L)
        q = [t["q"] * np.std(v) for v, b in zip(X, B) for o, t in zip(b[0], b[2]) if o == "QUANT" and t]
        ((o, ch),) = single_pass(*single_pass_all(), [feats([dict(x=v) for v in X])])
        r, ph, share = grid(P, x, np.random.default_rng(3))
        r7 = grid(P, x[: int(0.7 * len(x))], np.random.default_rng(5))
        st = round(float(np.median(q)), 3) if q else None
        t = R[c] = dict(
            ratio=r,
            phase=ph,
            share=share,
            first_70_percent=r7,
            step=st,
            histories=sorted(V.items(), key=lambda t: -t[1])[:4],
            single_pass=Counter(">".join(a) for a in ch).most_common(4),
            direct=rc.line_test(x),
        )
        if r and st:
            at = (np.arange(len(x)) - ph) % r == 0
            k = np.flatnonzero(at)
            off = k[~on_step(x[k], st)]
            i = off[(off > 0) & (off < len(x) - 1)]
            line = np.abs(x[i - 1] - 2 * x[i] + x[i + 1]) < 1e-7 * np.abs(x).max()
            t.update(
                at_hours=float(on_step(x[at], st).mean()),
                between=float(on_step(x[~at], st).mean()),
                hours_off_step=(off // r).tolist(),
                of_these_on_a_line=int(line.sum()),
            )
        print(c, {k: v for k, v in t.items() if k != "hours_off_step"}, flush=True)
    U = sorted(set().union(*[t.get("hours_off_step", []) for t in R.values()]))
    print("hours that appear to lack a report", len(U), "of", len(D["T_out"][::6]))
    store(dict(columns=R, hours_without_report=U), "outdoor.json")


def further_operation():
    """one more operation applied to the outdoor variables: ratio found by PEEL, by the single-pass classifier, and by the direct test. This test is not reported in the article"""
    import pandas as pd

    D = public.load()["Appliances"][1]
    P = peeler_all()
    one = single_pass_all()
    rng = np.random.default_rng(3)
    R = []

    def gap(s):
        y = s.copy()
        g = np.random.default_rng(1)
        [
            y.iloc.__setitem__(slice(i, i + int(g.integers(3, 13))), np.nan)
            for i in g.integers(5, len(y) - 20, len(y) // 80)
        ]
        return y.interpolate("linear")

    F = {
        "none": lambda s: s,
        "round to 1 decimal": lambda s: s.round(1),
        "round to integers": lambda s: s.round(0),
        "mean of 3": lambda s: s.rolling(3, center=True).mean(),
        "mean of 5": lambda s: s.rolling(5, center=True).mean(),
        "exponential 0.3": lambda s: s.ewm(alpha=0.3, adjust=False).mean(),
        "exponential 0.5": lambda s: s.ewm(alpha=0.5, adjust=False).mean(),
        "median of 3": lambda s: s.rolling(3, center=True).median(),
        "clip at 95 %": lambda s: s.clip(upper=float(np.quantile(s, 0.95))),
        "gaps": gap,
        "mean of 3, 2 decimals": lambda s: s.rolling(3, center=True).mean().round(2),
        "exponential 0.3, 2 decimals": lambda s: s.ewm(alpha=0.3, adjust=False).mean().round(2),
    }
    for c in OUTDOOR[: size(6, 1)]:
        for k, f in F.items():
            x = f(pd.Series(D[c])).values
            w = cut(x, rng)
            X = [v for _, v in w]
            L = P.decode(X)
            ((o, ch),) = single_pass(*one, [feats([dict(x=v) for v in X])])
            s = [
                sum(p for q, p, th, _ in l for z, t in zip(q, th) if z == "LIN" and t.get("r") == 6)
                / sum(p for _, p, _, _ in l)
                for l in L
            ]
            l = rc.line_test(x)
            R.append(
                dict(
                    column=c,
                    operation=k,
                    windows=len(w),
                    peel=float(np.mean(s)),
                    single_pass=float(np.mean(["LIN" in q and h[bl.SL["r"]].argmax() + 2 == 6 for q, h in zip(ch, o)])),
                    direct_gap=l["gap"],
                    direct_ratio=l["ratio"],
                )
            )
    store(R, "further_operation.json")
    for k in F:
        v = [r for r in R if r["operation"] == k]
        print(
            k,
            "PEEL",
            np.mean([r["peel"] for r in v]).round(3),
            "single pass",
            np.mean([r["single_pass"] for r in v]).round(3),
            "direct",
            np.mean([r["direct_gap"] > 0.5 and r["direct_ratio"] == 6 for r in v]).round(3),
        )


if __name__ == "__main__":
    dict(columns=columns, outdoor=outdoor, further_operation=further_operation)[sys.argv[1]]()
