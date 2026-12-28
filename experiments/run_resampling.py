"""Linear resampling that the list does not contain: ratios that are not integers, and a regular grid filled from irregular time stamps (Section S-VIII)."""

from common import *
import run_collections as rc

if __name__ == "__main__":
    ok = rc.usable()
    rng = np.random.default_rng(31)
    X = []
    K = []
    for d in ok:
        for kind in ("fraction", "irregular", "integer"):
            for _ in range(size(60, 5)):
                x, _s = ops.base_draw(rng, rc.PL[d], FR)
                n = len(x)
                r = float(rng.uniform(1.5, 5.5)) if kind == "fraction" else float(rng.integers(2, 7))
                if kind == "fraction":
                    while abs(r - round(r)) < 0.1:
                        r = float(rng.uniform(1.5, 5.5))
                tm = np.arange(n) + (rng.uniform(-0.3, 0.3, n) if kind == "irregular" else 0.0)
                X.append(np.interp(tm[1] + rng.uniform() * (kind != "integer") + np.arange(W) / r, tm, x))
                K.append(kind)
    R = [dict(kind=k, peel=h[0], conf=float(h[1])) for k, h in zip(K, peel.best(peeler_all().decode(X)))]
    store(R, "resampling.json")
    for k in ("fraction", "irregular", "integer"):
        v = [q for q in R if q["kind"] == k]
        print(
            k,
            len(v),
            "median confidence",
            np.median([q["conf"] for q in v]).round(3),
            "confidence of at least 0.9",
            np.mean([q["conf"] >= 0.9 for q in v]).round(4),
            "names interpolation",
            np.mean(["LIN" in q["peel"] for q in v]).round(3),
        )
