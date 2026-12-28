"""Archives with small errors that do not follow a common step: the size of the errors is estimated and enters all tests of equality (Section S-II).
patch() switches this search on; draw_wide() draws the training chains of the operating range (Section S-IV)."""

from common import *
import numba as nb
from exif.traces import EMAX, _inv_ma, store_step, STORE


@nb.njit(cache=True)
def error_level(y):
    """largest value of the cluster of tiny first and second differences, if a clear gap separates it from the ordinary differences. 0 when equalities are met"""
    n = len(y)
    v = np.empty(2 * n - 3)
    k = 0
    for i in range(n - 1):
        v[k] = abs(y[i + 1] - y[i])
        k += 1
    for i in range(n - 2):
        v[k] = abs(y[i + 2] - 2 * y[i + 1] + y[i])
        k += 1
    v = np.sort(v)
    z = 0
    for x in v:
        z += x < 1e-10
    if z >= 10:
        return 0.0
    best = 3.0
    lev = 0.0
    for i in range(9, len(v) - 1):
        if v[i] > 8e-3:
            break
        if v[i + 1] / v[i] > best:
            best = v[i + 1] / v[i]
            lev = v[i]
    return lev if lev > 3e-7 else 0.0


def root_state(x, i=-1, off=()):
    y = (x - x.mean()) / (x.std() + 1e-300)
    d = 0.0 if "store" in off else store_step(y)
    d = d if d < STORE else 0.0
    e = 0.0 if d > 0 else 1.25 * error_level(y)
    return peel.State(y, np.zeros(len(y), bool), d, d, e, root=i).feat()


_undo0 = traces.undo


def undo(op, y, bad, q, d, e, sol, par, off=()):
    fine = q <= max(d, 0.0)
    if op == "MA" and e > 0:
        w = int(par)
        en = 0.6 * w * max(d, e / 3) * np.sqrt(len(y) / w)
        if not fine or bad.any() or "filter" in off or en > EMAX:
            return y, bad, q, d, e, dict(w=w)
        x = _inv_ma(y, w, en)
        return x, np.zeros(len(x), bool), en, en, en, dict(w=w)
    if op == "EMA" and e > 0:
        b = sol[14] if sol[15] >= 0.012 and fine else 1 - float(par)
        b = min(max(b, 0.05), 0.95)
        if "filter" in off:
            return y, bad, q, d, e, dict(alpha=1 - b)
        x = (y[1:] - b * y[:-1]) / (1 - b)
        g = (1 + b) / (1 - b)
        return x, bad[1:] | bad[:-1], q * g, d * g, max(e, q) * g, dict(alpha=1 - b)
    return _undo0(op, y, bad, q, d, e, sol, par, off)


def patch():
    peel.root_state = root_state
    peel.undo = undo
    traces.undo = undo


PK = (0.08, 0.20, 0.25, 0.20, 0.15, 0.12)


def draw_wide(pool, dom, n, seed, color=0.0):
    """chains of up to five operations. A third of the windows is stored with a finite step, and a third carries small errors added after the last operation"""
    rng = np.random.default_rng(seed)
    ops.acceptable_orders = lambda x, c, o, t: orders_free(x, c, o)
    S = []
    for _ in range(n):
        a = ops.sample(rng, pool, types=ops.draw_types(rng, PK), color=color)
        u = rng.random()
        if u < 1 / 3:
            a = ops.stored(a, float(np.exp(rng.uniform(np.log(1e-6), np.log(1e-3)))))
        else:
            a["store"] = 0.0
            if u < 2 / 3:
                z = float(np.exp(rng.uniform(np.log(1e-7), np.log(3e-3))))
                a["x"] = a["x"] + rng.normal(size=len(a["x"])) * a["x"].std() * z
        a["dom"] = dom
        S.append(a)
    ops.acceptable_orders = _AO
    return S


from common import _AO
