"""Coinciding histories, and interpolation that remains visible after rounding (Section III, Fig. 2, Table S-I)."""

from common import *
from collections import Counter

RS = [2, 3, 4, 5, 6, 8, 10, 12]
G = np.exp(np.linspace(np.log(0.1), np.log(12), 13))
NEED = np.log(77 / 0.01)


def commutation(pools, n=size(60, 5)):
    """share of random instances in which the reverse order gives the same window, by the operation applied first (rows). The clipping level may move onto the grid"""
    C = np.full((8, 8), np.nan)
    rng = np.random.default_rng(5)
    for i, a in enumerate(OPS):
        for j, b in enumerate(OPS):
            if i == j or (a in ops.SMOOTH and b in ops.SMOOTH) or (a in ops.UP and b in ops.UP):
                continue
            s = t = 0
            for d in data.DOMAINS:
                for _ in range(n):
                    x, _s = ops.base_draw(rng, pools[d], FR)
                    t1 = ops.draw_theta(rng, x, a, 4 if b in ops.UP else 1)
                    y = ops.apply_op(x, a, t1)
                    t2 = ops.draw_theta(rng, y, b, 1)
                    ch = [(a, t1), (b, t2)]
                    s += len(orders_free(x, ch, ops.window(ops.run(x, ch)))) > 1
                    t += 1
            C[i, j] = s / t
    return [[None if np.isnan(v) else v for v in r] for r in C]


def hold_and_average(pools, n=size(40, 3)):
    """Proposition 2(c): largest gap between HOLD_r then MA_kr and MA_k then LIN_r after aligning the delay"""
    rng = np.random.default_rng(6)
    out = []
    for r, k in ((2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (4, 2)):
        g = []
        for d in data.DOMAINS:
            for _ in range(n):
                x, _s = ops.base_draw(rng, pools[d], FR)
                w = k * r
                a = np.convolve(np.repeat(x, r), np.ones(w) / w, "valid")
                m = np.convolve(x, np.ones(k) / k, "valid")
                b = (m[:-1, None] + np.diff(m)[:, None] * np.arange(r) / r).ravel()
                L = min(len(a), len(b))
                g.append(np.abs(a[:L] - b[:L]).max())
        out.append(dict(r=r, k=k, gap=float(np.max(g))))
    return out


def marked_share(rho, m=size(2_000_000, 100_000), seed=0):
    """share of marked knots when the second difference at the knots is normal with standard deviation rho steps"""
    rng = np.random.default_rng(seed)
    A, s, k = rng.random(m), rng.random(m) * 50, rng.normal(size=m) * rho
    f = np.round
    return float((np.abs(f(A) + f(A + 2 * s + k) - 2 * f(A + s)) > 1.5).mean())


def limit_normal(n=W):
    """largest rounding step in units of the knot curvature that satisfies (2), by ratio"""
    rho = np.exp(np.linspace(np.log(0.02), np.log(30), 120))
    m = np.maximum.accumulate([marked_share(z) for z in rho])
    g = np.flatnonzero(np.diff(m, prepend=-1) > 0)
    return [
        (float(r), float(np.exp(-np.interp(NEED / np.log(r) / (n / r), m[g], np.log(rho[g])))))
        for r in np.arange(2, 12.01, 0.25)
    ]


def limit_measured(pools, m=size(200_000, 20_000)):
    """the same with the slopes and second differences measured in the eight domains"""
    rng = np.random.default_rng(0)
    T = []
    g_ = np.exp(np.linspace(np.log(0.1), np.log(12), 60))
    PI = []
    for d in data.DOMAINS:
        q = []
        for _ in range(60):
            x, _s = ops.base_draw(rng, pools[d], FR)
            a = np.diff(x)
            q.append(np.c_[a[:-1], np.diff(x, 2)] / np.diff(x, 2).std())
        T.append(np.concatenate(q))
    for t in T:
        i = rng.integers(0, len(t), m)
        B, C = t[i, 0], t[i, 1]
        A = rng.random(m)
        PI.append(
            [
                float((np.abs(np.round(A) - 2 * np.round(A + B / g) + np.round(A + 2 * B / g + C / g)) > 1.5).mean())
                for g in g_
            ]
        )
    p = np.minimum.accumulate(np.mean(PI, 0))
    return [
        (float(r), float(np.exp(np.interp(-NEED / np.log(r) / (W / r), -p, np.log(g_)))))
        for r in np.arange(2, 12.01, 0.25)
    ]


def survival(pools, n=size(60, 8)):
    """LIN_r then QUANT_q: share of windows in which PEEL finds the interpolation, by ratio and by rounding step in units of the knot curvature, and false detections without interpolation"""
    rng = np.random.default_rng(7)
    T = []
    key = []
    dom = []
    for r in RS + [0]:
        for gi, g in enumerate(G):
            for d in data.DOMAINS:
                for _ in range(n // 4):
                    x, _s = ops.base_draw(rng, pools[d], FR)
                    if r:
                        y = ops.window(ops.apply_op(x, "LIN", dict(r=r, ph=int(rng.integers(r)))))
                        d2 = np.diff(y, 2)
                        c = np.abs(d2) > 1e-9
                        s = np.sqrt((d2[c] ** 2).mean())
                    else:
                        y = ops.window(x)
                        s = np.diff(y, 2).std()
                    q = g * s
                    T.append(np.round((y - rng.random() * q) / q) * q)
                    key.append((r, gi))
                    dom.append(d)
    ok = [i for i, y in enumerate(T) if len(np.unique(np.round(y, 9))) > 3]
    det = np.zeros(len(T))
    K = np.array(key)
    for f, ds in enumerate(data.FOLDS):
        P = peeler(f)
        for d in ds:
            j = [i for i in ok if dom[i] == d]
            det[j] = peel.marginals(P.decode([T[i] for i in j]))[:, IX["LIN"]]
    H = [[float((det[(K[:, 0] == r) & (K[:, 1] == g)] > 0.5).mean()) for g in range(len(G))] for r in RS + [0]]
    return dict(ratio=RS, step=G.tolist(), detect=H[:-1], false=H[-1])


def merged_chains(n=size(200_000, 20_000)):
    """share of drawn chains in which holding by r is followed by an average over a multiple of r samples"""
    rng = np.random.default_rng(1)
    c = 0
    for _ in range(n):
        p = {o: i for i, o in enumerate(ops.draw_types(rng))}
        if "HOLD" in p and "MA" in p and p["HOLD"] < p["MA"]:
            r = rng.choice(ops.RATIOS)
            c += int(rng.integers(3, 10) % r == 0)
    return c / n


if __name__ == "__main__":
    pools = data.build_pools()
    R = dict(
        ops=OPS,
        commute=commutation(pools),
        hold_and_average=hold_and_average(pools),
        limit_normal=limit_normal(),
        limit_measured=limit_measured(pools),
        merged_chains=merged_chains(),
        survival=survival(pools),
    )
    store(R, "theory.json")
    print("merged chains", R["merged_chains"], "largest gap", max(q["gap"] for q in R["hold_and_average"]))
    print(np.round(np.array(R["commute"], float), 2))
    print(np.round(R["survival"]["detect"], 2))
    print(np.round(R["survival"]["false"], 3))
