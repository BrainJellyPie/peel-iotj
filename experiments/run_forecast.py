"""Forecasts of the six outdoor variables with inputs as published and with inputs restricted to measured values
(Section VI-E, Section S-VI, Table S-XIV, Fig. 6(c) and (d)). Needs outdoor.json from run_published.py.
usage: python experiments/run_forecast.py errors | known"""

from common import *
import torch, torch.nn as nn, lightgbm as lgb

torch.set_num_threads(THREADS)
from exif import public
from run_published import grid

LB, H = 48, 12
MD = ["Persistence", "Linear", "LightGBM", "MLP", "PatchTST"]


def lagged(x, r=None, ph=0):
    """inputs that end at t and targets t+1 to t+H. With r, the values after the last knot are not yet known at t and are replaced by the value of this knot"""
    T = np.arange(LB - 1, len(x) - H)
    I = T[:, None] + np.arange(-LB + 1, 1)[None]
    if r:
        I = np.minimum(I, (T - ((T - ph) % r))[:, None])
    return x[I], x[T[:, None] + np.arange(1, H + 1)[None]]


class MLP(nn.Module):
    def __init__(s):
        super().__init__()
        s.n = nn.Sequential(nn.Linear(LB, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, H))

    def forward(s, x):
        return s.n(x)


class PatchF(nn.Module):
    def __init__(s, d=48, p=8):
        super().__init__()
        s.p = p
        s.e = nn.Linear(p, d)
        s.pos = nn.Parameter(torch.randn(LB // 4 - 1, d) * 0.02)
        s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 96, 0.05, batch_first=True, norm_first=True), 2)
        s.o = nn.Linear(d * (LB // 4 - 1), H)

    def forward(s, x):
        return s.o(s.t(s.e(x.unfold(1, s.p, 4)) + s.pos).flatten(1))


def forecasters(X, Y, Xt, seeds=size((0, 1, 2), (0,))):
    """lists of predictions. All models predict the change from the last input value"""
    l, lt = X[:, -1:], Xt[:, -1:]
    sd = X.std() + 1e-9
    A, B, C = (X - l) / sd, (Y - l) / sd, (Xt - lt) / sd
    out = {"Persistence": [np.repeat(lt, H, 1)]}
    G = A.T @ A + 1e-3 * len(A) * np.eye(LB) * np.trace(A.T @ A) / len(A) / LB
    out["Linear"] = [lt + C @ np.linalg.solve(G, A.T @ B) * sd]
    k = dict(n_estimators=120, learning_rate=0.08, num_leaves=31, verbose=-1, n_jobs=THREADS, random_state=0)
    out["LightGBM"] = [lt + sd * np.stack([lgb.LGBMRegressor(**k).fit(A, B[:, h]).predict(C) for h in range(H)], 1)]
    a, b = torch.as_tensor(A.astype("f4")), torch.as_tensor(B.astype("f4"))
    for nm, f in (("MLP", MLP), ("PatchTST", PatchF)):
        out[nm] = []
        for q in seeds:
            torch.manual_seed(q)
            n = f()
            o = torch.optim.AdamW(n.parameters(), 1e-3)
            ep = size(6, 1)
            sch = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, total_steps=ep * (len(a) // 128 + 1))
            for e in range(ep):
                for j in torch.randperm(len(a)).split(128):
                    v = nn.functional.smooth_l1_loss(n(a[j]), b[j], beta=0.1)
                    o.zero_grad()
                    v.backward()
                    o.step()
                    sch.step()
            n.eval()
            with torch.inference_mode():
                out[nm].append(lt + sd * torch.cat([n(z) for z in torch.as_tensor(C.astype("f4")).split(2048)]).numpy())
    return out


def errors():
    D = public.load()["Appliances"][1]
    Q = load("outdoor.json")
    lack = np.array(Q["hours_without_report"], int)
    out = []
    rng = np.random.default_rng(0)
    for c, q in Q["columns"].items():
        x = D[c]
        n = len(x)
        cut_ = int(0.7 * n)
        s = cut_ - LB
        r, ph = q["ratio"], q["phase"]
        tt = np.arange(LB - 1, n - H)[s:]
        tg = tt[:, None] + np.arange(1, H + 1)[None]
        meas = (tg - ph) % r == 0
        last = tt - ((tt - ph) % r)
        kept = meas & ~np.isin(tg // r, lack) & ~np.isin(last // r, lack)[:, None]
        E = {}
        for g, v in (("published", (None, 0)), ("measured", (r, ph))):
            X, Y = lagged(x, *v)
            for m, p in forecasters(X[: s - H], Y[: s - H], X[s:]).items():
                E[g, m] = np.mean([np.abs(z - Y[s:]) for z in p], 0)
        X, Y = lagged(x)
        line = X[s:][:, -1:] + (X[s:][:, -1:] - X[s:][:, -2:-1]) * np.arange(1, H + 1)[None]
        E["published", "Line"] = np.abs(line - Y[s:])
        wk = (tt - tt[0]) // 288
        U = np.unique(wk)
        w = rng.multinomial(len(U), np.ones(len(U)) / len(U), size=2000).T.astype(float)  # blocks of two days
        R = dict(
            column=c,
            sd=float(x[cut_:].std()),
            horizons={},
            early={g: {m: float(E[g, m][:, :3][meas[:, :3]].mean()) for m in MD} for g in ("published", "measured")},
        )

        def mean(e, h, k, w=None):
            k = k[:, h]
            z = e[k, h]
            b = wk[k]
            S = np.array([z[b == i].sum() for i in U])
            M = np.array([(b == i).sum() for i in U])
            return (S @ w) / (M @ w) if w is not None else S.sum() / M.sum()

        for h in range(H):
            a = {k: mean(e, h, meas) for k, e in E.items()}
            bp, bm = [min(MD, key=lambda m: a[g, m]) for g in ("published", "measured")]
            b = mean(E["measured", bm], h, meas, w) / mean(E["published", bp], h, meas, w)
            a2 = {k: mean(e, h, kept) for k, e in E.items()}
            R["horizons"][str((h + 1) * 10)] = dict(
                best_published=float(a["published", bp]),
                best_measured=float(a["measured", bm]),
                line=float(a["published", "Line"]),
                factor=float(a["measured", bm] / a["published", bp]),
                ci=np.quantile(b, [0.025, 0.975]).tolist(),
                each=[float(a["measured", m] / a["published", m]) for m in MD[1:]],
                factor_without_missing_hours=float(
                    min(a2["measured", m] for m in MD) / min(a2["published", m] for m in MD)
                ),
            )
        out.append(R)
        store(out, "forecast.json")
        print(c, {h: round(v["factor"], 2) for h, v in R["horizons"].items()}, flush=True)


def known():
    """five variables of the Weather data that are measured every 10 min, thinned by r and interpolated back, so that ratio and phase are known"""
    P = peeler_all()
    D = public.load()["Weather"][1]
    rng = np.random.default_rng(3)
    out = []
    for c in [next(k for k in D if k.startswith(p)) for p in ("T (", "rh", "p (", "VPdef", "wv")]:
        z = D[c]
        z = np.clip(z[np.isfinite(z)][:24000], 0 if c.startswith("wv") else None, None)
        for r in (2, 3, 6, 12):
            k = z[int(rng.integers(r)) :: r]
            x = np.round(np.interp(np.arange(len(k) * r - r + 1) / r, np.arange(len(k)), k)[:12000], 2)
            g = grid(P, x, rng)
            out.append(dict(column=c, ratio=r, found=g[0], phase=g[1], share=g[2]))
            print(out[-1], flush=True)
    store(out, "known_ratio.json")
    print("ratio and phase right in", sum(o["found"] == o["ratio"] and o["phase"] == 0 for o in out), "of", len(out))


if __name__ == "__main__":
    dict(errors=errors, known=known)[sys.argv[1]]()
