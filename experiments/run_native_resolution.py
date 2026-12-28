"""Signals of the collections that keep the resolution with which they were published, so that a rounding of the chain is a second rounding (Section S-V)."""

from common import *
import run_collections as rc


def base_native(rng, pool, n, color=0.0):
    off = pool["off"]
    L = np.diff(off)
    cand = np.flatnonzero(L >= n)
    for _ in range(200):
        i = rng.choice(cand)
        a = int(rng.integers(0, L[i] - n + 1))
        x = pool["x"][off[i] + a : off[i] + a + n].astype(float)
        sd = x.std()
        if not np.isfinite(sd) or sd < 1e-6 * max(1, abs(x.mean())):
            continue
        d = np.abs(np.diff(x))
        z2 = (np.abs(np.diff(x, 2)) < 1e-9 * sd) & (d[1:] > 0)
        run_ = np.diff(np.flatnonzero(np.r_[1, ~z2, 1]))
        if (d == 0).mean() > 0.30 or run_.max() > 6 or len(np.unique(x)) < 20:
            continue
        return (x - x.mean()) / x.std(), str(pool["sid"][i])
    raise RuntimeError("no usable excerpt")


def score(pred, a):
    """the applied operations are the last ones of the history, in an accepted order. A rounding that is named elsewhere is attributed to the source"""
    K = len(a["chain"])
    t = {q for q, _ in a["chain"]}
    p = list(pred)
    if K == 0:
        return p in ([], ["QUANT"])
    if "QUANT" not in t and "QUANT" in p:
        p.remove("QUANT")
    return len(p) >= K and p[-K:] in a["orders"]


if __name__ == "__main__":
    ops.base_draw = base_native
    A = rc.draw_windows(size(60, 5), 50, base_native)
    b = peel.best(peeler_all().decode([a["x"] for a in A]))
    ((o, c),) = single_pass(*single_pass_all(), [feats(A)])
    R = [
        dict(
            dom=a["dom"],
            typ=a["typ"],
            rounds_again="QUANT" in [z for z, _ in a["chain"]],
            peel_ok=bool(score(h[0], a)),
            one_ok=bool(score(q, a)),
        )
        for a, h, q in zip(A, b, c)
    ]
    store(R, "native_resolution.json")
    for nm, fl in (("all chains", lambda w: True), ("chains that round again", lambda w: w["rounds_again"])):
        for ty in (0, 1):
            v = [w for w in R if fl(w) and w["typ"] == ty]
            print(
                nm,
                ("random order", "common order")[ty],
                len(v),
                "PEEL",
                np.mean([w["peel_ok"] for w in v]).round(4),
                "single pass",
                np.mean([w["one_ok"] for w in v]).round(4),
            )
