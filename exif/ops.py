"""Processing operations, random processing chains, and numerically decided order equivalence.

A chain is a list of (op, theta) applied from first to last. All operations keep samples aligned to the END of the record,
so the observed window is always out[-(W+TAIL):-TAIL]. This makes two orders comparable sample by sample.
"""

import itertools, numpy as np, scipy.signal as sg

OPS = ["MA", "EMA", "MED", "QUANT", "LIN", "HOLD", "CLIP", "GAP"]
IX = {o: i for i, o in enumerate(OPS)}
SMOOTH, UP = ("MA", "EMA", "MED"), ("LIN", "HOLD")
W, TAIL, HEAD = 512, 40, 90
RATIOS = (2, 3, 4, 5, 6)


def apply_op(x, op, th):
    n = len(x)
    if op == "MA":
        w = th["w"]
        h = w // 2
        y = x.copy()
        c = np.convolve(x, np.ones(w) / w, "valid")
        y[n - h - len(c) : n - h] = c
        return y
    if op == "EMA":
        a = th["alpha"]
        return sg.lfilter([a], [1, -(1 - a)], x, zi=[(1 - a) * x[0]])[0]
    if op == "MED":
        w = th["w"]
        h = w // 2
        y = x.copy()
        y[h : n - h] = np.median(np.lib.stride_tricks.sliding_window_view(x, w), axis=1)
        return y
    if op == "QUANT":
        return np.round((x - th["b"]) / th["q"]) * th["q"] + th["b"]
    if op in UP:
        r, ph = th["r"], th["ph"]
        k = int(np.ceil((W + TAIL + HEAD) / r)) + 3
        u = x[-k:]
        m = len(u)
        y = (
            np.repeat(u, r)
            if op == "HOLD"
            else np.append((u[:-1, None] + np.diff(u)[:, None] * np.arange(r) / r).ravel(), u[-1])
        )
        return y[: len(y) - ph] if ph else y
    if op == "CLIP":
        return np.minimum(x, th["level"]) if th["side"] > 0 else np.maximum(x, th["level"])
    if op == "GAP":
        y = x.copy()
        m = np.zeros(n, bool)
        for a, L in th["runs"]:  # a counts back from the end of the record
            m[max(n - a, 1) : max(n - a, 1) + L] = True
        m[-1] = False
        m[0] = False
        i = np.arange(n)
        y[m] = np.interp(i[m], i[~m], x[~m])
        return y
    raise ValueError(op)


def run(x, chain):
    for o, t in chain:
        x = apply_op(x, o, t)
    return x


def window(y):
    return y[-(W + TAIL) : -TAIL]


def draw_theta(rng, x, op, rest_ratio, ratios=RATIOS, qrange=(0.002, 0.2)):
    """parameters are absolute numbers drawn on the part of the current signal that ends up in the observed window"""
    vis = int(np.ceil((W) / rest_ratio))
    off = int(np.ceil(TAIL / rest_ratio))
    s = x[-(vis + off) : -off]
    if op == "MA":
        return dict(w=int(rng.integers(3, 10)))
    if op == "EMA":
        return dict(alpha=float(rng.uniform(0.15, 0.6)))
    if op == "MED":
        return dict(w=int(rng.choice([3, 5, 7])))
    if op == "QUANT":
        q = float(s.std() * np.exp(rng.uniform(*np.log(qrange))))
        return dict(q=q, b=float(rng.uniform(0, q)))
    if op in UP:
        r = int(rng.choice(ratios))
        return dict(r=r, ph=int(rng.integers(r)))
    if op == "CLIP":
        side = int(rng.choice([-1, 1]))
        p = rng.uniform(0.03, 0.12)
        return dict(side=side, level=float(np.quantile(s, 1 - p if side > 0 else p)), p=float(p))
    if op == "GAP":
        frac = rng.uniform(0.05, 0.20)
        runs = []
        tot = 0
        while tot < frac * vis:
            L = int(rng.integers(3, 13))
            runs.append((int(rng.integers(off + L + 1, off + vis)), L))
            tot += L
        return dict(runs=runs)


def draw_types(rng, pK=(0.10, 0.25, 0.30, 0.20, 0.15)):
    K = rng.choice(len(pK), p=pK)
    cat = rng.choice(5, size=K, replace=False, p=[0.26, 0.26, 0.16, 0.16, 0.16]) if K else []
    t = [
        (
            ("MA", "EMA", "MED")[rng.integers(3)]
            if c == 0
            else ("LIN", "HOLD")[rng.integers(2)] if c == 1 else ("QUANT", "CLIP", "GAP")[c - 2]
        )
        for c in cat
    ]
    return list(rng.permutation(t)) if K else []


def noble(chain):
    """HOLD_r followed by MA_w with w a multiple of r equals LIN_r after MA_(w/r): the set itself is not identifiable"""
    r = None
    for o, t in chain:
        if o == "HOLD":
            r = t["r"]
        if o == "MA" and r and t["w"] % r == 0:
            return True
    return False


def acceptable_orders(x, chain, out, tol):
    """all orders of the true operations (same parameters) that give the same observed window"""
    ok = []
    for p in itertools.permutations(range(len(chain))):
        c = [chain[i] for i in p]
        if p == tuple(range(len(chain))):
            ok.append([o for o, _ in c])
            continue
        try:
            y = window(run(x, c))
        except Exception:
            continue
        if len(y) == W and np.abs(y - out).max() < tol:
            ok.append([o for o, _ in c])
    return ok


def recolor(rng, x):
    """random change of the natural spectrum: fractional integration or differencing and one random resonance"""
    n = len(x)
    f = np.fft.rfftfreq(n)
    d = rng.uniform(-0.6, 0.6)
    H = (np.maximum(f, 2 / n) / 0.25) ** (-d)
    r, w0 = rng.uniform(0.2, 0.85), rng.uniform(0, np.pi)
    z = np.exp(-2j * np.pi * f)
    g = rng.uniform(-0.8, 0.8)
    H = H * (1 + g * z) / (1 - 2 * r * np.cos(w0) * z + r * r * z * z)
    y = np.fft.irfft(np.fft.rfft(x - x.mean()) * H, n)
    return y / y.std() * x.std() + x.mean()


def base_draw(rng, pool, n, color=0.0):
    """raw excerpt with its native storage lattice removed by uniform dither. color: share of excerpts with a randomised spectrum"""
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
        if (d == 0).mean() > 0.30:
            continue  # natively flat or held excerpt
        z2 = (np.abs(np.diff(x, 2)) < 1e-9 * sd) & (d[1:] > 0)
        run_ = np.diff(np.flatnonzero(np.r_[1, ~z2, 1]))
        if run_.max() > 6:
            continue  # natively interpolated excerpt
        u = np.diff(np.unique(x))
        u = u[u > 1e-9 * sd]
        g = u.min() if len(u) else 0
        g = max(g, 1e-3 * sd)
        if color and rng.random() < color:
            x = recolor(rng, x)
        x = x + rng.uniform(-0.5, 0.5, n) * g
        return (x - x.mean()) / x.std(), str(pool["sid"][i])
    raise RuntimeError("no usable excerpt")


def sample(rng, pool, types=None, color=0.0, **kw):
    """one observed window with its full history. Rejects chains in which some operation leaves the window unchanged."""
    for _ in range(100):
        t = draw_types(rng) if types is None else list(types)
        x0, sid = base_draw(rng, pool, W + TAIL + HEAD, color)
        x = x0
        chain = []
        ups = {i: int(rng.choice(kw.get("ratios", RATIOS))) for i, o in enumerate(t) if o in UP}
        for i, o in enumerate(t):
            rest = int(np.prod([r for j, r in ups.items() if j > i])) if ups else 1
            th = draw_theta(rng, x, o, rest, **kw)
            if o in UP:
                th["r"] = ups[i]
                th["ph"] = int(rng.integers(ups[i]))
            chain.append((str(o), th))
            x = apply_op(x, o, th)
        out = window(x)
        if len(out) < W or out.std() < 1e-6 or noble(chain):
            continue
        good = True
        for i, (o, th) in enumerate(chain):
            if o in UP:
                continue
            y = window(run(x0, chain[:i] + chain[i + 1 :]))
            need = 3 if o == "CLIP" else max(3, 0.01 * W)
            if len(y) < W or (np.abs(y - out) > 1e-9).sum() < need:
                good = False
                break
        if not good:
            continue
        orders = acceptable_orders(x0, chain, out, 1e-9) if len(chain) > 1 else [[o for o, _ in chain]]
        gain, shift = np.exp(rng.normal()), rng.normal() * 3
        return dict(x=out * gain + shift, chain=chain, orders=orders, sid=sid, gain=gain, shift=shift)
    raise RuntimeError("chain rejected")


def stored(a, step):
    """the window as written to memory with a finite step, given in units of its standard deviation (0 keeps double precision)"""
    b = dict(a, store=step)
    s = a["x"].std() * step
    b["x"] = np.round(a["x"] / s) * s if step else a["x"]
    return b


def make_windows(pool, n, seed, store=0.0, steps=(1e-6, 1e-3), **kw):
    """store: share of windows that are written with a finite step, log-uniform between the two limits"""
    rng = np.random.default_rng(seed)
    S = [sample(rng, pool, **kw) for _ in range(n)]
    if store:
        g = np.random.default_rng(seed + 10**6)
        S = [stored(a, float(np.exp(g.uniform(*np.log(steps)))) if g.random() < store else 0.0) for a in S]
    return S
