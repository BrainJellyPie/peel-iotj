"""Trace measurements and removal of operations.

state = (y, bad, q, d, e): values in units of the window standard deviation, samples that carry no information about earlier
operations (saturated or filled), the rounding step that covers the values (0 when they are exact), the step at which the
window was stored, and a bound on the error that inverse filters have added. Every test of equality allows for these errors.
"""

import os, numpy as np, numba as nb

WIDE = (
    os.environ.get("EXIF_WIDE_TOLERANCES", "0") == "1"
)  # wider tolerances after storage and inversions (experiments/run_tolerance_variant.py)
TOL = 1e-6
RMAX = 12
STORE = 1.5e-3
EMAX = 3e-3  # steps finer than STORE are storage, coarser ones are an operation


@nb.njit(cache=True)
def periodic(nz, ok, t0):
    """nz[i]: difference i is nonzero, ok[i]: usable, difference i sits at time i+t0. Returns best (score, r, phase, V, N) and the runner-up score"""
    n = len(nz)
    best = np.array([-9.0, 0, 0, 1, 0])
    second = -9.0
    for r in range(2, RMAX + 1):
        if n < 6 * r:
            break
        c = np.zeros(r)
        m = np.zeros(r)
        for i in range(n):
            if ok[i]:
                j = (i + t0) % r
                m[j] += 1
                c[j] += nz[i]
        C = c.sum()
        M = m.sum()
        top = -9.0
        for p in range(r):
            if m[p] < 3 or M - m[p] < 3:
                continue
            V = (C - c[p]) / (M - m[p])
            N = c[p] / m[p]
            s = N - 10 * V
            if s > top:
                top = s
            if s > best[0] + 1e-9:
                best[0] = s
                best[1] = r
                best[2] = p
                best[3] = V
                best[4] = N
        if top > second and top < best[0] - 1e-9:
            second = top
    return best, second


@nb.njit(cache=True)
def phase_rates(z, ok, out):
    k = 0
    n = len(z)
    for r in range(2, 7):
        c = np.zeros(r)
        m = np.zeros(r) + 1e-9
        for i in range(n):
            if ok[i]:
                m[i % r] += 1
                c[i % r] += z[i]
        p = c / m
        out[k] = p.max()
        out[k + 1] = p.min()
        k += 2
    return k


@nb.njit(cache=True)
def runs(z, ok, need):
    """longest run, share of samples in runs >= need, number of such runs"""
    L = 0
    best = 0
    tot = 0
    cnt = 0
    n = len(z)
    for i in range(n + 1):
        if i < n and ok[i] and z[i]:
            L += 1
        else:
            if L > best:
                best = L
            if L >= need:
                tot += L
                cnt += 1
            L = 0
    return best, tot / max(n, 1), cnt


@nb.njit(cache=True)
def tie_mode(v, rel, tol=0.0):
    """largest cluster of (nearly) equal values in sorted v: value, count"""
    n = len(v)
    bc = 0
    bv = 0.0
    i = 0
    for j in range(n):
        while v[j] - v[i] > rel * max(abs(v[j]), 1e-9) + tol:
            i += 1
        if j - i + 1 > bc:
            bc = j - i + 1
            bv = v[(i + j) // 2]
    return bv, bc


@nb.njit(cache=True)
def on_lattice(v, q, ref, tol=0.02):
    c = 0
    for x in v:
        a = (x - ref) / q
        if abs(a - np.round(a)) < tol:
            c += 1
    return c / len(v)


@nb.njit(cache=True)
def refine(u, q, ref):
    """least-squares step of a lattice through ref, fitted over a growing neighbourhood"""
    for K in (4, 12, 40, 130, 100000):
        a = 0.0
        b = 0.0
        for x in u:
            z = x - ref
            if abs(z) <= K * q:
                k = np.round(z / q)
                a += k * z
                b += k * k
        if b > 0:
            q = a / b
    return q


@nb.njit(cache=True)
def store_step(y):
    """step at which the values were stored: tolerant greatest common divisor of their gaps. 0 for values without a common step"""
    v = np.sort(y)
    n = len(v)
    a = 0.0
    gaps = np.sort(np.diff(v))
    for g in gaps:
        if g < 1e-9:
            continue
        if a == 0.0:
            a = g
            continue
        m = np.round(g / a)
        r = abs(g - m * a)
        if r <= 1e-9:
            a = g / m
            continue  # larger gaps sharpen the estimate
        while r > 1e-9:
            t = abs(a - np.round(a / r) * r)
            a = r
            r = t
            if a < 5e-7:
                return 0.0
    if a == 0.0:
        return 0.0
    a = refine(v, a, v[n // 2])
    return a if on_lattice(v, a, v[n // 2], 0.05) > 0.998 else 0.0


@nb.njit(cache=True)
def lattice(v, err=0.0):
    """v sorted usable samples, known up to err. Returns share on the best lattice, step, reference value, number of distinct levels"""
    n = len(v)
    u = np.empty(n)
    u[0] = v[0]
    k = 1
    s = v[0]
    m = 1
    last = v[0]
    for i in range(1, n):
        if v[i] - (last if err > 0 else u[k - 1]) > TOL + err:
            u[k] = v[i]
            k += 1
            s = 0.0
            m = 0
        s += v[i]
        m += 1
        last = v[i]
        if err > 0:
            u[k - 1] = s / m
    u = u[:k]
    if k < 4:
        return 1.0 if k > 1 else 0.0, (u[-1] - u[0]) / max(k - 1, 1), u[0], k
    g = np.sort(np.diff(u))
    mv, mc = tie_mode(g, 1e-4, 2 * err)
    best = 0.0
    bq = 0.0
    br = u[0]
    for q0 in (mv, g[0], mv / 2, mv / 3):
        if q0 < max(4e-4, 6 * err):
            continue
        for ref in (u[k // 2], u[k // 3], u[(2 * k) // 3], u[k // 2 - 1]):
            z = refine(u, q0, ref) if err > 0 else q0
            if z <= 0:
                continue
            s = on_lattice(v, z, ref, 0.02 + err / z)
            if s > best + 1e-3 or (abs(s - best) <= 1e-3 and z > bq * 1.5):
                best = s
                bq = z
                br = ref
    return best, bq, br, k


@nb.njit(cache=True)
def ratio_mode(d, ok, err=0.0):
    """an exponential filter maps flat (or straight) input to differences that decay by a constant ratio: find that ratio.
    The count is reduced by what chance would give at the tolerance that the errors impose"""
    n = len(d)
    s = np.empty(n)
    k = 0
    a = 0.0
    for i in range(1, n):
        if ok[i] and ok[i - 1] and abs(d[i - 1]) > max(1e-4, 15 * err):
            x = d[i] / d[i - 1]
            if 0.3 < x < 0.92:
                s[k] = x
                k += 1
                a += abs(d[i - 1])
    if k < 3:
        return 0.0, 0.0
    t = 1.5 * err / (a / k)
    v, c = tie_mode(np.sort(s[:k]), 2e-5, t)
    return v, max(c - 1.5 * k * t / 0.62, 0.0) / n


@nb.njit(cache=True)
def med_change(y, h, tol):
    n = len(y)
    c = 0
    for i in range(h, n - h):
        m = np.sort(y[i - h : i + h + 1])[h]
        if abs(m - y[i]) > tol:
            c += 1
    return c / max(n - 2 * h, 1)


def line_tol(q, d, e):
    """largest second difference of three samples that count as lying on a line, equation (4)"""
    return q * 1.001 + 2 * TOL + (2 * e + (2 * d if q > 1.01 * d else 0.0) if WIDE else e)


@nb.njit(cache=True)
def core(y, bad, q, d, e, tol2, f):
    """fills the exact-trace part of the feature vector, returns solver values"""
    n = len(y)
    k = 0
    sol = np.zeros(16)
    T1 = TOL + e
    err = max(d, e)
    d1 = np.empty(n - 1)
    ok1 = np.empty(n - 1, nb.boolean)
    z1 = np.empty(n - 1)
    nz1 = np.empty(n - 1)
    for i in range(n - 1):
        d1[i] = y[i + 1] - y[i]
        ok1[i] = not (bad[i] or bad[i + 1])
        z1[i] = abs(d1[i]) < T1
        nz1[i] = 1 - z1[i]
    d2 = np.empty(n - 2)
    ok2 = np.empty(n - 2, nb.boolean)
    z2 = np.empty(n - 2)
    nz2 = np.empty(n - 2)
    z2n = np.empty(n - 2)
    for i in range(n - 2):
        d2[i] = y[i + 2] - 2 * y[i + 1] + y[i]
        ok2[i] = not (bad[i] or bad[i + 1] or bad[i + 2])
        z2[i] = abs(d2[i]) <= tol2
        nz2[i] = 1 - z2[i]
        z2n[i] = z2[i] and not (z1[i] and z1[i + 1])
    m1 = max(ok1.sum(), 1)
    m2 = max(ok2.sum(), 1)
    b, s2 = periodic(nz1, ok1, 1)
    sol[0:5] = b
    f[k : k + 6] = np.array([b[0], b[1], b[3], b[4], b[0] - s2, (z1 * ok1).sum() / m1])
    k += 6
    b, s2 = periodic(nz2, ok2, 1)
    sol[5:10] = b
    f[k : k + 6] = np.array([b[0], b[1], b[3], b[4], b[0] - s2, (z2 * ok2).sum() / m2])
    k += 6
    r = int(b[1])
    a = 0.0
    g = 0.0
    ca = 1e-9
    ce = 1e-9  # curvature at the candidate knots against curvature elsewhere
    if r >= 2:
        for i in range(n - 2):
            if ok2[i]:
                if (i + 1) % r == int(b[2]):
                    a += abs(d2[i])
                    ca += 1
                else:
                    g += abs(d2[i])
                    ce += 1
    f[k] = np.log((a / ca + 1e-7) / (g / ce + 1e-7))
    f[k + 1] = (z2n * ok2).sum() / m2
    k += 2
    k += phase_rates(z1, ok1, f[k:])
    k += phase_rates(z2, ok2, f[k:])
    x1, x2, x3 = runs(z1, ok1, 3)
    f[k : k + 3] = np.array([x1, x2, x3])
    k += 3
    for need in (2, 3, 5):
        x1, x2, x3 = runs(z2n, ok2, need)
        f[k] = x2
        f[k + 1] = x3
        k += 2
    f[k] = x1
    k += 1
    for L in range(1, 11):
        c = 0
        m = 1
        for i in range(n - L):
            if not (bad[i] or bad[i + L]):
                m += 1
                c += abs(y[i + L] - y[i]) < T1
        f[k] = c / m
        k += 1
    v = np.sort(y[~bad])
    fr, ql, ref, lev = lattice(v, err)
    sol[10] = fr
    sol[11] = ql
    sol[12] = ref
    hi = v[-1]
    lo = v[0]
    c1 = 0
    c0 = 0
    nh = -1e9
    nl = 1e9
    for x in v:
        if hi - x < T1:
            c1 += 1
        elif x > nh:
            nh = x
        if x - lo < T1:
            c0 += 1
        elif x < nl:
            nl = x
    e1 = 0
    e0 = 0
    for x in v:
        e1 += abs(x - nh) < T1
        e0 += abs(x - nl) < T1
    rh = abs((hi - ref) / ql - np.round((hi - ref) / ql)) if ql > 0 else 0.0
    rl = abs((lo - ref) / ql - np.round((lo - ref) / ql)) if ql > 0 else 0.0
    m = len(v)
    f[k : k + 13] = np.array(
        [
            fr,
            np.log(ql + 1e-5),
            lev / m,
            c1 / m,
            c0 / m,
            np.log((c1 + 1) / (e1 + 1)),
            np.log((c0 + 1) / (e0 + 1)),
            rh,
            rl,
            max(c1, c0) / m,
            max(np.log((c1 + 1) / (e1 + 1)), np.log((c0 + 1) / (e0 + 1))),
            rh if c1 >= c0 else rl,
            (hi - nh) / (q + ql + 1e-3),
        ]
    )
    k += 13
    sol[13] = 1.0 if c1 >= c0 else -1.0
    b1, c1_ = ratio_mode(d1, ok1, err)
    b2, c2_ = ratio_mode(d2, ok2, 2 * err)
    f[k : k + 4] = np.array([c1_, b1, c2_, b2])
    k += 4
    sol[14] = b1 if c1_ >= c2_ else b2
    sol[15] = max(c1_, c2_)
    for h in (1, 2, 3):
        f[k] = med_change(y, h, T1)
        k += 1
    c = 0
    for i in range(1, n - 1):
        c += min(y[i - 1], y[i + 1]) <= y[i] <= max(y[i - 1], y[i + 1])
    f[k] = c / (n - 2)
    k += 1
    s0 = np.var(y) + 1e-12
    s1 = np.var(d1) + 1e-12
    s2_ = np.var(d2) + 1e-12
    s3 = np.var(np.diff(d2)) + 1e-12
    f[k : k + 5] = np.array(
        [
            np.log(s1 / s0),
            np.log(s2_ / s1),
            np.log(s3 / s2_),
            ((d1 - d1.mean()) ** 4).mean() / s1**2,
            ((d2 - d2.mean()) ** 4).mean() / s2_**2,
        ]
    )
    k += 5
    return k, sol


_E = {}


def _basis(L):
    if L not in _E:
        fr = []
        ix = {}
        for w in range(3, 10):
            ix[w] = [(len(fr) + 3 * j) for j in range(w // 2)]
            fr += [g for j in range(1, w // 2 + 1) for g in (j / w, j / w - 3.2 / L, min(j / w + 3.2 / L, 0.5))]
        t = np.arange(L)
        band = np.linspace(0.02, 0.5, 13)
        allf = np.r_[fr, band]
        h = np.hanning(L + 2)[1:-1]
        B = h[:, None] * np.exp(-2j * np.pi * t[:, None] * allf[None])
        _E[L] = (np.concatenate([B.real, B.imag], 1), ix, len(fr))
    return _E[L]


def spectral(y):
    """band shape of the first difference and depth of the moving-average nulls at k/w, evaluated at the exact frequencies"""
    d = np.diff(y)
    n = len(d)
    L = 128 if n >= 256 else 64 if n >= 96 else 32
    if n < L:
        d = np.pad(d, (0, L - n))
        n = L
    st = L // 2
    S = np.lib.stride_tricks.sliding_window_view(d, L)[::st]
    E, ix, nf = _basis(L)
    Z = (S.copy() @ E) ** 2
    Z = Z[:, : Z.shape[1] // 2] + Z[:, Z.shape[1] // 2 :]
    P = np.log(Z.mean(0) + 1e-12)
    out = []
    for w in range(3, 10):
        dep = [P[i] - 0.5 * (P[i + 1] + P[i + 2]) for i in ix[w]]
        out += [np.mean(dep), np.max(dep)]
    B = P[nf:]
    return np.r_[out, B - B.mean()]


@nb.njit(cache=True)
def ar5(y):
    n = len(y)
    p = 5
    A = np.empty((n - p, p))
    b = y[p:].copy()
    for k in range(p):
        A[:, k] = y[p - 1 - k : n - 1 - k]
    G = A.T @ A + 1e-8 * n * np.eye(p)
    c = np.linalg.solve(G, A.T @ b)
    r = b - A @ c
    v = r.var() + 1e-14
    out = np.empty(p + 3)
    out[:p] = c
    out[p] = np.log(v)
    out[p + 1] = ((r - r.mean()) ** 4).mean() / v**2
    out[p + 2] = (r[1:] * r[:-1]).mean() / v
    return out


@nb.njit(cache=True)
def line_meets_level(y, bad, q, e_, lv, side):
    """straight runs that touch the saturated level: ends exactly on it (saturated first, filled later) or overshoots it (filled first, saturated later)"""
    n = len(y)
    t = q * 1.001 + 2 * TOL + e_
    T1 = TOL + e_
    hit = 0
    over = 0
    i = 1
    while i < n - 1:
        if abs(y[i + 1] - 2 * y[i] + y[i - 1]) <= t and abs(y[i] - y[i - 1]) > T1:
            a = i - 1
            j = i
            while j < n - 1 and abs(y[j + 1] - 2 * y[j] + y[j - 1]) <= t:
                j += 1
            b = j
            L = b - a  # samples a..b lie on one line
            if L >= 2:
                sl = (y[b] - y[a]) / L
                for e, nx, s in ((b, b + 1, sl), (a, a - 1, -sl)):
                    if abs(y[e] - lv) <= T1 and L >= 3:
                        hit += 1
                    elif 0 <= nx < n and abs(y[nx] - lv) <= T1 and (y[e] + s - lv) * side > t + T1:
                        over += 1
            i = b
        i += 1
    return hit, over


_N = {}
_UF = sorted({j / w for w in range(3, 10) for j in range(1, w // 2 + 1)})
_WK = {w: [int(np.argmin([abs(u - j / w) for u in _UF])) for j in range(1, w // 2 + 1)] for w in range(3, 10)}
_OFF = np.array([0, 3, 4.5, 6, 8, 10, -3, -4.5, -6, -8, -10])


def _null_basis(m):
    if m not in _N:
        f = np.array(_UF)[:, None] + _OFF[None] / m
        f = np.where(f > 0.5, 1 - f, f)
        t = np.arange(m)
        h = np.hanning(m + 2)[1:-1] ** 2
        h /= np.sqrt((h**2).sum())
        B = h[:, None] * np.exp(-2j * np.pi * t[:, None] * f.ravel()[None])
        _N[m] = np.concatenate([B.real, B.imag], 1).astype("f4").T.copy()
    return _N[m]


def nulls(y, bad):
    """moving-average nulls at the full resolution of the clean segments: log power at k/w against its close neighbourhood"""
    d = np.diff(y)
    ok = ~(bad[1:] | bad[:-1])
    e = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    L = e[1::2] - e[::2]
    P = np.zeros((len(_UF), len(_OFF)))
    for k in np.argsort(-L)[:4]:
        m = int(L[k]) // 8 * 8
        if m < 24:
            break
        z = (_null_basis(m) @ d[e[2 * k] : e[2 * k] + m].astype("f4")) ** 2
        P += (z[: len(z) // 2] + z[len(z) // 2 :]).reshape(P.shape)
    if P.sum() == 0:
        return np.zeros(17)
    D = np.log(P[:, 0] + 1e-14) - np.log(np.median(P[:, 1:], 1) + 1e-14)
    D = np.maximum(D, -14.0)
    out = []
    for w in range(3, 10):
        v = D[_WK[w]]
        out += [v.sum(), v.max()]
    s = np.array([out[2 * i] for i in range(7)])
    return np.r_[out, s.min(), 3 + s.argmin(), np.sort(s)[1] - s.min()]


NCORE = 6 + 6 + 2 + 20 + 3 + 7 + 10 + 13 + 4 + 3 + 1 + 5
NSPEC = 14 + 13
NF = NCORE + NSPEC + 8 + 17 + 3


def features(y, bad, q, d=0.0, e=0.0):
    f = np.zeros(NF)
    k, sol = core(y, bad, float(q), float(d), float(e), line_tol(float(q), float(d), float(e)), f)
    assert k == NCORE, (k, NCORE)
    f[k : k + NSPEC] = spectral(y)
    f[k + NSPEC : k + NSPEC + 8] = ar5(y)
    f[k + NSPEC + 8 : k + NSPEC + 25] = nulls(y, bad)
    v = y[~bad]
    h, o = line_meets_level(
        y,
        bad,
        float(q) + (float(e) + (2 * float(d) if q > 1.01 * d else 0.0) if WIDE else 0.0),
        float(e),
        v.max() if sol[13] > 0 else v.min(),
        sol[13],
    )
    f[k + NSPEC + 25 :] = (h, o, (o - h) / (o + h + 1))
    return np.nan_to_num(f, nan=0, posinf=50, neginf=-50), sol


NAMES = (
    [
        "hold_score",
        "hold_r",
        "hold_viol",
        "hold_knot",
        "hold_margin",
        "d1_zero",
        "lin_score",
        "lin_r",
        "lin_viol",
        "lin_knot",
        "lin_margin",
        "d2_zero",
        "lin_curv_ratio",
        "d2_zero_sloped",
    ]
    + [f"z{d}_r{r}_{s}" for d in (1, 2) for r in range(2, 7) for s in ("max", "min")]
    + ["flat_max", "flat_share", "flat_runs"]
    + [f"line{a}_{b}" for a in (2, 3, 5) for b in ("share", "runs")]
    + ["line_max"]
    + [f"match_lag{i}" for i in range(1, 11)]
    + [
        "lat_share",
        "lat_step",
        "levels",
        "n_max",
        "n_min",
        "max_ratio",
        "min_ratio",
        "max_off",
        "min_off",
        "ext_n",
        "ext_ratio",
        "ext_off",
        "top_gap",
    ]
    + [
        "decay1_share",
        "decay1",
        "decay2_share",
        "decay2",
        "med3_chg",
        "med5_chg",
        "med7_chg",
        "between",
        "vr1",
        "vr2",
        "vr3",
        "kurt1",
        "kurt2",
    ]
    + [f"null{w}_{s}" for w in range(3, 10) for s in ("mean", "max")]
    + [f"band{i}" for i in range(13)]
    + [f"ar{i}" for i in range(1, 6)]
    + ["ar_var", "ar_kurt", "ar_ac1"]
    + [f"deep{w}_{s}" for w in range(3, 10) for s in ("sum", "max")]
    + ["deep_best", "deep_w", "deep_margin", "line_hits", "line_over", "line_balance"]
)
assert len(NAMES) == NF


# ---------------------------------------------------------------- inverse operators
@nb.njit(cache=True)
def _inv_ma(y, w, e=0.0):
    """moving-average inverse: the w-1 free constants are fixed per phase from repeated (exact) or median differences"""
    n = len(y)
    u = np.empty(n + w - 1)
    u[:w] = y[0]
    for i in range(n - 1):
        u[i + w] = u[i] + w * (y[i + 1] - y[i])
    m = len(u)
    best = -1.0
    out = u.copy()
    for mode in (0, 1, 2):
        a = np.zeros(w)
        if mode < 2:
            b = np.zeros(w)
            d = np.diff(u)
            for j in range(w):
                v = np.sort(d[j::w])
                med = v[len(v) // 2]
                x, c = tie_mode(v + 10.0, 1e-8, 2 * e)
                b[j] = -(x - 10.0) if (mode == 1 and c >= 3) else -med
            b -= b.mean()
            for j in range(1, w):
                a[j] = a[j - 1] + b[j - 1]
        else:
            d = np.diff(u)
            d = np.diff(d)
            c2 = np.zeros(w)
            for j in range(w):
                v = np.sort(d[j::w])
                x, c = tie_mode(v + 10.0, 1e-8, 2 * e)
                c2[(j + 1) % w] = -(x - 10.0) if c >= 3 else -v[len(v) // 2]
            c2 -= c2.mean()
            A = np.zeros((w + 1, w))
            r = np.zeros(w + 1)
            r[:w] = c2
            A[w, :] = 1
            for j in range(w):
                A[j, j] -= 2
                A[j, (j + 1) % w] += 1
                A[j, (j - 1) % w] += 1
            a = np.linalg.solve(A.T @ A, A.T @ r)
        a -= a.mean()
        x = u.copy()
        for i in range(m):
            x[i] += a[i % w]
        z = 0.0
        for i in range(m - 2):
            z += (abs(x[i + 1] - x[i]) < TOL + e) + (abs(x[i + 2] - 2 * x[i + 1] + x[i]) < 2 * TOL + 2 * e)
        if z > best + (0.01 * m if mode else 0):
            best = z
            out = x
    return out


def undo(op, y, bad, q, d, e, sol, par, off=()):
    """peel one operation. Returns the new (y, bad, q, d, e) and the parameters used. off: parts that are left out"""
    fine = q <= max(d, 0.0) and e == 0  # no operation has rounded this series so far
    if op in ("HOLD", "LIN"):
        s = sol[0:5] if op == "HOLD" else sol[5:10]
        r, p = max(int(s[1]), 2), int(s[2])
        return y[p::r], bad[p::r], q, d, e, dict(r=r, ph=p)
    if op == "QUANT":
        return y, bad, q if "step" in off else max(sol[11], d, 1e-9), d, e, dict(q=sol[11])
    if op == "CLIP":
        v = y[~bad]
        lv = v.max() if sol[13] > 0 else v.min()
        m = np.abs(y - lv) < TOL + e
        return y, bad if "mask" in off else bad | m, q, d, e, dict(level=lv, side=int(sol[13]))
    if op == "GAP":
        t = line_tol(q, d, e)
        d2 = np.abs(np.diff(y, 2)) <= t
        g = np.flatnonzero(np.diff(np.r_[0, d2.astype(int), 0]))
        m = bad.copy()
        need = 2 if q == 0 else 3
        if sol[5] > 0.2:
            need = max(
                need, int(sol[6])
            )  # below the fill lies an interpolated series: only lines that run across one of its knots were filled
        for a, b in zip(g[::2], g[1::2]):
            if b - a >= need and not (np.abs(np.diff(y[a : b + 2])) < TOL + e).all():
                m[a + 1 : b + 1] = True
        return y, bad if "mask" in off else m, q, d, e, dict(share=float((m & ~bad).mean()), mask=m & ~bad)
    if op == "MA":
        w = int(par)
        en = 0.6 * w * d * np.sqrt(len(y) / w)  # stored steps accumulate along each phase of the inverse
        if not fine or bad.any() or "filter" in off or en > EMAX:
            return y, bad, q, d, e, dict(w=w)
        x = _inv_ma(y, w, en)
        return x, np.zeros(len(x), bool), en, en, en, dict(w=w)
    if op == "EMA":
        b = (
            sol[14] if sol[15] >= 0.012 and fine else 1 - float(par)
        )  # ratios of rounded differences are rational by themselves
        b = min(max(b, 0.05), 0.95)
        if "filter" in off:
            return y, bad, q, d, e, dict(alpha=1 - b)
        x = (y[1:] - b * y[:-1]) / (1 - b)
        g = (1 + b) / (1 - b)
        return x, bad[1:] | bad[:-1], q * g, d * g, max(e, q) * g if q else 0.0, dict(alpha=1 - b)
    if op == "MED":
        return y, bad, q, d, e, dict(w=int(par))
    raise ValueError(op)
