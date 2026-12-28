"""Operations that are not on the list, alone and followed by one or two listed operations (Section S-VIII)."""

from common import *
import scipy.signal as sg
from scipy.interpolate import CubicSpline


def block(rng, pool):
    k = int(rng.integers(2, 5))
    x, s = ops.base_draw(rng, pool, FR * k)
    return x.reshape(-1, k).mean(1)


def lowpass(rng, pool):
    x, s = ops.base_draw(rng, pool, FR + 200)
    b, a = sg.butter(3, rng.uniform(0.15, 0.6))
    return sg.lfilter(b, a, x - x.mean())[200:]


def polynomial(rng, pool):
    x, s = ops.base_draw(rng, pool, FR)
    return sg.savgol_filter(x, int(rng.choice([5, 7, 9])), 2)


def spline(rng, pool):
    r = int(rng.integers(2, 7))
    x, s = ops.base_draw(rng, pool, FR)
    u = x[-(FR // r + 4) :]
    t = np.arange((len(u) - 1) * r + 1) / r
    return CubicSpline(np.arange(len(u)), u)(t)[-FR:]


def threshold(rng, pool):
    x, s = ops.base_draw(rng, pool, FR)
    th = rng.uniform(0.1, 0.5)
    y = x.copy()
    l = x[0]
    for i in range(len(x)):
        if abs(x[i] - l) > th:
            l = x[i]
        y[i] = l
    return y


UNLISTED = dict(block=block, lowpass=lowpass, polynomial=polynomial, spline=spline, threshold=threshold)


def chain_after(rng, x0, K):
    """K listed operations applied to x0 with the rules of the main simulation"""
    pK = [0] * 5
    pK[K] = 1.0
    for _ in range(60):
        t = ops.draw_types(rng, pK)
        x = x0
        ch = []
        ups = {i: int(rng.choice(ops.RATIOS)) for i, o in enumerate(t) if o in ops.UP}
        for i, o in enumerate(t):
            rest = int(np.prod([r for j, r in ups.items() if j > i])) if ups else 1
            th = ops.draw_theta(rng, x, o, rest)
            if o in ops.UP:
                th["r"] = ups[i]
                th["ph"] = int(rng.integers(ups[i]))
            ch.append((str(o), th))
            x = ops.apply_op(x, o, th)
        out = ops.window(x)
        if len(out) < W or out.std() < 1e-6 or ops.noble(ch):
            continue
        good = True
        for i, (o, th) in enumerate(ch):
            if o in ops.UP:
                continue
            y = ops.window(ops.run(x0, ch[:i] + ch[i + 1 :]))
            if len(y) < W or (np.abs(y - out) > 1e-9).sum() < (3 if o == "CLIP" else 5):
                good = False
                break
        if good:
            return dict(
                x=out * np.exp(rng.normal()) + rng.normal() * 3,
                chain=ch,
                orders=ops.acceptable_orders(x0, ch, out, 1e-9) if K > 1 else [[o for o, _ in ch]],
            )


if __name__ == "__main__":
    pools = data.build_pools()
    S = windows()
    R = []
    n = size(60, 6)
    for f, doms in enumerate(data.FOLDS):
        rng = np.random.default_rng(7000 + f)
        Q = []
        for u, fn in UNLISTED.items():
            for d in doms:
                for K in (0, 1, 2):
                    c = 0
                    while c < n:
                        x0 = fn(rng, pools[d])
                        x0 = (x0 - x0.mean()) / x0.std()
                        w = ops.window(x0)
                        if w.std() < 1e-6 or len(np.unique(w)) < 9:
                            continue
                        a = (
                            chain_after(rng, x0, K)
                            if K
                            else dict(x=w * np.exp(rng.normal()) + rng.normal() * 3, chain=[], orders=[[]])
                        )
                        if a is None:
                            continue
                        if rng.random() < 0.5:
                            sd = a["x"].std() * float(np.exp(rng.uniform(np.log(1e-6), np.log(1e-3))))
                            a["x"] = np.round(a["x"] / sd) * sd
                        a.update(u=u, K=K)
                        Q.append(a)
                        c += 1
        ((o, one),) = single_pass(*single_pass_sets(fold_data(S, f)[0]), [feats(Q)])
        B = peel.best(peeler(f).decode([a["x"] for a in Q]))
        R += [
            dict(fold=f, u=a["u"], K=a["K"], orders=a["orders"], peel=b[0], conf=float(b[1]), one=list(h))
            for a, b, h in zip(Q, B, one)
        ]
        store(R, "unlisted.json")
        print("fold", f, flush=True)
    last = lambda s, r: len(s) >= r["K"] and any(list(s[-r["K"] :]) == list(o) for o in r["orders"])
    for K in (1, 2):
        v = [r for r in R if r["K"] == K]
        h = [r for r in v if r["conf"] >= 0.9]
        print(
            K,
            "listed operations right: PEEL",
            np.mean([last(r["peel"], r) for r in v]).round(4),
            "single pass",
            np.mean([last(r["one"], r) for r in v]).round(4),
            "PEEL with confidence of at least 0.9",
            np.mean([last(r["peel"], r) for r in h]).round(4) if h else None,
        )
    for u in UNLISTED:
        v = [r for r in R if r["K"] == 0 and r["u"] == u]
        print(
            u,
            "alone: read as unprocessed",
            np.mean([not r["peel"] for r in v]).round(4),
            "an operation named with confidence of at least 0.9",
            np.mean([bool(r["peel"]) and r["conf"] >= 0.9 for r in v]).round(4),
        )
