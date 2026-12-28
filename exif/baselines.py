"""Compared methods. Each of them predicts the 8 operations, the 28 pairwise orders, and the parameters of a window at once.
The code of the kernel methods and of ConvTran is that of their authors (scripts/get_external.sh, THIRD_PARTY.md)."""

import os, sys, itertools, time, types, numba, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, lightgbm as lgb
from .ops import OPS, IX
from .config import EXT, THREADS

PAIRS = list(itertools.combinations(range(8), 2))
NH = 8 + 28 + 5 + 7 + 3 + 1 + 1
SL = dict(
    set=slice(0, 8),
    order=slice(8, 36),
    r=slice(36, 41),
    ma=slice(41, 48),
    med=slice(48, 51),
    alpha=slice(51, 52),
    q=slice(52, 53),
)


def targets(S):
    """set labels, order labels with a mask for pairs that are present and identifiable, parameter labels (-1 or nan when absent)"""
    n = len(S)
    Y = np.zeros((n, 8), "f4")
    O = np.zeros((n, 28), "f4")
    Om = np.zeros((n, 28), "f4")
    R = -np.ones((n, 3), int)
    C = np.full((n, 2), np.nan, "f4")
    for i, a in enumerate(S):
        th = dict(a["chain"])
        od = a["orders"]
        sd = a["x"].std()
        for o in th:
            Y[i, IX[o]] = 1
        for k, (u, v) in enumerate(PAIRS):
            if OPS[u] in th and OPS[v] in th:
                e = {o.index(OPS[u]) < o.index(OPS[v]) for o in od}
                if len(e) == 1:
                    Om[i, k] = 1
                    O[i, k] = e.pop()
        for u in ("LIN", "HOLD"):
            if u in th:
                R[i, 0] = th[u]["r"] - 2
        if "MA" in th:
            R[i, 1] = th["MA"]["w"] - 3
        if "MED" in th:
            R[i, 2] = (th["MED"]["w"] - 3) // 2
        if "EMA" in th:
            C[i, 0] = th["EMA"]["alpha"]
        if "QUANT" in th:
            C[i, 1] = np.log(th["QUANT"]["q"] * a["gain"] / sd)
    return dict(Y=Y, O=O, Om=Om, R=R, C=C)


def loss_fn(o, T, j):
    b = F.binary_cross_entropy_with_logits
    l = b(o[:, SL["set"]], T["Y"][j])
    m = T["Om"][j]
    l = l + (b(o[:, SL["order"]], T["O"][j], reduction="none") * m).sum() / (m.sum() + 1)
    for k, s in enumerate(("r", "ma", "med")):
        u = T["R"][j, k] >= 0
        if u.any():
            l = l + 0.3 * F.cross_entropy(o[:, SL[s]][u], T["R"][j, k][u])
    for k, s in enumerate(("alpha", "q")):
        u = ~torch.isnan(T["C"][j, k])
        if u.any():
            l = l + 0.3 * F.smooth_l1_loss(o[:, SL[s]][u, 0], T["C"][j, k][u])
    return l


def tens(T):
    return {k: torch.as_tensor(v) for k, v in T.items()}


def norm(X):
    return ((X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)).astype("f4")


def train_net(net, A, T, Bs, ep=8, bs=64, lr=2e-3, wd=1e-2, seed=0):
    """A: training input, Bs: list of inputs to score"""
    torch.manual_seed(seed)
    T = tens(T)
    A = torch.as_tensor(A)
    o = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    n = len(A)
    sp = int(np.ceil(n / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=ep * sp, pct_start=0.15)
    for e in range(ep):
        net.train()
        for j in torch.randperm(n).split(bs):
            l = loss_fn(net(A[j]), T, j)
            o.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            o.step()
            sch.step()
    return [score_net(net, B) for B in Bs]


def score_net(net, B, bs=256):
    net.eval()
    with torch.inference_mode():
        return torch.cat([net(b) for b in torch.as_tensor(B).split(bs)]).numpy()


# ---------------------------------------------------------------- networks
class ResNet1D(nn.Module):
    """Wang et al. 2017, kernel 8/5/3 blocks"""

    def __init__(s, c=24, ci=1):
        super().__init__()
        s.b = nn.ModuleList()
        s.k = nn.ModuleList()
        i = ci
        for w in (c, 2 * c, 2 * c):
            s.b.append(
                nn.Sequential(
                    nn.Conv1d(i, w, 7, padding=3),
                    nn.BatchNorm1d(w),
                    nn.ReLU(),
                    nn.Conv1d(w, w, 5, padding=2),
                    nn.BatchNorm1d(w),
                    nn.ReLU(),
                    nn.Conv1d(w, w, 3, padding=1),
                    nn.BatchNorm1d(w),
                )
            )
            s.k.append(nn.Sequential(nn.Conv1d(i, w, 1), nn.BatchNorm1d(w)))
            i = w
        s.o = nn.Linear(2 * i, NH)

    def forward(s, x):
        h = x if x.dim() == 3 else x[:, None]
        for b, k in zip(s.b, s.k):
            h = F.relu(b(h) + k(h))
        return s.o(torch.cat([h.mean(-1), h.amax(-1)], 1))


class InceptionTime(nn.Module):
    """Fawaz et al. 2020: six inception modules, residual every third, bottleneck, kernels 40/20/10"""

    def __init__(s, c=8, bn=8):
        super().__init__()
        s.m = nn.ModuleList()
        s.res = nn.ModuleList()
        i = 1
        r = 1
        for d in range(6):
            s.m.append(
                nn.ModuleDict(
                    dict(
                        b=nn.Conv1d(i, bn, 1, bias=False) if i > 1 else nn.Identity(),
                        k=nn.ModuleList(
                            [nn.Conv1d(bn if i > 1 else 1, c, k, padding=k // 2, bias=False) for k in (39, 19, 9)]
                        ),
                        p=nn.Conv1d(i, c, 1, bias=False),
                        n=nn.BatchNorm1d(4 * c),
                    )
                )
            )
            i = 4 * c
            if d % 3 == 2:
                s.res.append(nn.Sequential(nn.Conv1d(r, i, 1, bias=False), nn.BatchNorm1d(i)))
                r = i
        s.o = nn.Linear(i, NH)

    def forward(s, x):
        h = x[:, None]
        r = h
        for d, m in enumerate(s.m):
            z = m["b"](h)
            h = F.relu(m["n"](torch.cat([k(z) for k in m["k"]] + [m["p"](F.max_pool1d(h, 3, 1, 1))], 1)))
            if d % 3 == 2:
                h = F.relu(h + s.res[d // 3](r))
                r = h
        return s.o(h.mean(-1))


class PatchTST(nn.Module):
    """Nie et al. 2023: patch 16, stride 8, batch-normalised transformer encoder, flattened head"""

    def __init__(s, d=64, p=16, L=3):
        super().__init__()
        s.p = p
        n = (512 - p) // (p // 2) + 2
        s.e = nn.Linear(p, d)
        s.pos = nn.Parameter(torch.randn(n, d) * 0.02)
        s.l = nn.ModuleList()
        for _ in range(L):
            s.l.append(
                nn.ModuleDict(
                    dict(
                        a=nn.MultiheadAttention(d, 8, batch_first=True),
                        n1=nn.BatchNorm1d(d),
                        f=nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d)),
                        n2=nn.BatchNorm1d(d),
                    )
                )
            )
        s.dr = nn.Dropout(0.1)
        s.o = nn.Linear(n * d, NH)

    def forward(s, x):
        h = s.e(F.pad(x, (0, s.p // 2), "replicate").unfold(1, s.p, s.p // 2)) + s.pos
        B = lambda n, z: n(z.transpose(1, 2)).transpose(1, 2)
        for m in s.l:
            h = B(m["n1"], h + s.dr(m["a"](h, h, h, need_weights=False)[0]))
            h = B(m["n2"], h + s.dr(m["f"](h)))
        return s.o(s.dr(h.flatten(1)))


class ConstrainedCNN(nn.Module):
    """Bayar and Stamm 2018, the operation detector of image forensics, in one dimension: the first layer learns prediction-error filters
    (centre weight -1, the others sum to 1)"""

    def __init__(s, k=3, c=48):
        super().__init__()
        s.w = nn.Parameter(torch.rand(8, 1, 2 * k + 1))
        s.k = k
        L = []
        i = 8
        for w, z in ((c, 7), (c, 5), (c, 5)):
            L += [nn.Conv1d(i, w, z, padding=z // 2), nn.BatchNorm1d(w), nn.Tanh(), nn.MaxPool1d(3, 2, 1)]
            i = w
        L += [
            nn.Conv1d(i, 2 * c, 1),
            nn.BatchNorm1d(2 * c),
            nn.Tanh(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(16 * c, 128),
            nn.Tanh(),
            nn.Linear(128, NH),
        ]
        s.n = nn.Sequential(*L)

    def forward(s, x):
        w = s.w.clone()
        w[:, :, s.k] = 0
        w = w / (w.sum(-1, keepdim=True) + 1e-6)
        w = w - F.one_hot(torch.tensor(s.k), 2 * s.k + 1).to(w)
        return s.n(F.conv1d(x[:, None], w, padding=s.k))


def convtran():
    """Foumani et al. 2024, authors' module with their hyper-parameters (emb 16, 8 heads, ff 256, tAPE + eRPE). The input is embedded with stride 4."""
    sys.path.insert(0, EXT + "ConvTran/ConvTran-main")
    from Models.model import ConvTran

    cfg = dict(
        Data_shape=(0, 1, 128),
        emb_size=16,
        num_heads=8,
        dim_ff=256,
        Fix_pos_encode="tAPE",
        Rel_pos_encode="eRPE",
        dropout=0.01,
    )
    m = ConvTran(cfg, NH)
    m.embed_layer[0] = nn.Conv2d(1, 64, kernel_size=(1, 8), stride=(1, 4), padding=(0, 2))
    f = m.forward

    class W(nn.Module):
        def __init__(s):
            super().__init__()
            s.m = m

        def forward(s, x):
            return s.m(F.pad(x, (0, 0))[:, None])

    return W()


class _ASB(nn.Module):
    """adaptive spectral block of TSLANet (Eldele et al. 2024), following the authors' code"""

    def __init__(s, d):
        super().__init__()
        s.h = nn.Parameter(torch.randn(d, 2) * 0.02)
        s.w = nn.Parameter(torch.randn(d, 2) * 0.02)
        s.t = nn.Parameter(torch.rand(1))

    def forward(s, x):
        f = torch.fft.rfft(x, dim=1, norm="ortho")
        e = f.abs().pow(2).sum(-1)
        e = e / (e.median(1, keepdim=True)[0] + 1e-6)
        m = (((e > s.t).float() - s.t).detach() + s.t)[..., None]
        return torch.fft.irfft(
            f * torch.view_as_complex(s.w) + f * m * torch.view_as_complex(s.h), n=x.shape[1], dim=1, norm="ortho"
        )


class TSLANet(nn.Module):
    def __init__(s, d=64, p=16, L=2):
        super().__init__()
        n = (512 - p) // (p // 2) + 1
        s.e = nn.Conv1d(1, d, p, p // 2)
        s.pos = nn.Parameter(torch.randn(1, n, d) * 0.02)
        s.dr = nn.Dropout(0.15)
        s.l = nn.ModuleList(
            [
                nn.ModuleDict(
                    dict(
                        n1=nn.LayerNorm(d),
                        a=_ASB(d),
                        n2=nn.LayerNorm(d),
                        c1=nn.Conv1d(d, 3 * d, 1),
                        c2=nn.Conv1d(d, 3 * d, 3, padding=1),
                        c3=nn.Conv1d(3 * d, d, 1),
                    )
                )
                for _ in range(L)
            ]
        )
        s.o = nn.Linear(d, NH)

    def forward(s, x):
        h = s.dr(s.e(x[:, None]).transpose(1, 2) + s.pos)
        for m in s.l:
            z = m["n2"](m["a"](m["n1"](h))).transpose(1, 2)
            a, b = m["c1"](z), m["c2"](z)
            h = h + m["c3"](a * s.dr(F.gelu(b)) + b * s.dr(F.gelu(a))).transpose(1, 2)
        return s.o(h.mean(1))


NETS = {
    "InceptionTime": InceptionTime,
    "ResNet-1D": ResNet1D,
    "PatchTST": PatchTST,
    "TSLANet": TSLANet,
    "ConvTran": convtran,
    "Constrained CNN": ConstrainedCNN,
}


# ---------------------------------------------------------------- feature extractors
@numba.njit
def seed_numba(seed):
    """compiled functions draw from a generator of their own, which np.random.seed does not reach"""
    np.random.seed(seed)


def rocket_features(name, A, Bs, seed=0):
    """authors' numba / torch code. Fitted on A only"""
    A = A.astype("f4")
    np.random.seed(seed)
    seed_numba(seed)
    if name == "MiniRocket":
        sys.path.insert(0, EXT + "minirocket/minirocket-main/code")
        import minirocket as mr

        P = mr.fit(A[np.random.permutation(len(A))[:4000]], 10_000)
        return [mr.transform(z.astype("f4"), P) for z in [A] + Bs]
    if name == "MultiRocket":
        p = EXT + "MultiRocket/MultiRocket-main"
        sys.path.insert(0, p)
        from multirocket import multirocket as mm

        A = A.astype("f8")
        sub = A[np.random.permutation(len(A))[:4000]]
        P = mm.fit(sub, 10_000 // 4 // 2)
        P1 = mm.fit(np.diff(sub, 1), 10_000 // 4 // 2)
        return [
            np.nan_to_num(mm.transform(z.astype("f8"), np.diff(z.astype("f8"), 1), P, P1, 4)).astype("f4")
            for z in [A] + Bs
        ]
    if name == "Hydra":
        sys.path.insert(0, EXT + "hydra/hydra-main/code")
        from hydra import Hydra

        h = Hydra(512, k=8, g=64, seed=seed)
        with torch.inference_mode():
            return [h.batch(torch.as_tensor(z.astype("f4"))[:, None]).clamp(0).sqrt().numpy() for z in [A] + Bs]
    if name == "QUANT":
        sys.path.insert(0, EXT + "quant/quant-main/code")
        from quant import Quant

        q = Quant()
        a = q.fit_transform(torch.as_tensor(A)[:, None], None).numpy()
        return [a] + [
            torch.cat([q.transform(b) for b in torch.as_tensor(z.astype("f4"))[:, None].split(2000)]).numpy()
            for z in Bs
        ]
    raise ValueError(name)


class Linear(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.n = nn.BatchNorm1d(d, affine=False)
        s.dr = nn.Dropout(0.1)
        s.o = nn.Linear(d, NH)
        nn.init.zeros_(s.o.weight)
        nn.init.zeros_(s.o.bias)

    def forward(s, x):
        return s.o(s.dr(s.n(x)))


def linear_heads(Fa, T, Fb, seed=0, ep=12):
    return train_net(Linear(Fa.shape[1]), Fa, T, Fb, ep=ep, bs=256, lr=1e-3, wd=0.1, seed=seed)


def tree_heads(Fa, T, Fb, seed=0, kind="gbm", rounds=150):
    """one tree ensemble per head. rounds: boosting rounds, 260 for the single-pass classifier as for PEEL"""
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    k = dict(
        n_estimators=rounds,
        learning_rate=0.06,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        verbose=-1,
        n_jobs=THREADS,
        random_state=seed,
    )
    clf = (
        (lambda: lgb.LGBMClassifier(**k))
        if kind == "gbm"
        else (
            lambda: ExtraTreesClassifier(
                200, max_features=0.1, criterion="entropy", min_samples_leaf=2, n_jobs=THREADS, random_state=seed
            )
        )
    )
    reg = (
        (lambda: lgb.LGBMRegressor(**k))
        if kind == "gbm"
        else (lambda: ExtraTreesRegressor(100, max_features=0.1, min_samples_leaf=2, n_jobs=THREADS, random_state=seed))
    )
    out = [np.zeros((len(f), NH), "f4") for f in Fb]
    lg = lambda p: np.log(p + 1e-4) - np.log(1 - p + 1e-4)

    def put(col, m, y, prob=True):
        for o, f in zip(out, Fb):
            o[:, col] = lg(m.predict_proba(f)[:, 1]) if prob else m.predict(f)

    if kind == "gbm":
        for i in range(8):
            put(i, clf().fit(Fa, T["Y"][:, i]), 0)
    else:  # one forest with eight outputs, as the authors use one forest per data set
        m = clf().fit(Fa, T["Y"].astype(int))
        for o, f in zip(out, Fb):
            o[:, :8] = np.stack([lg(p[:, 1]) for p in m.predict_proba(f)], 1)
    for i in range(28):
        u = T["Om"][:, i] > 0
        if u.sum() > 40 and 0 < T["O"][u, i].mean() < 1:
            put(8 + i, clf().fit(Fa[u], T["O"][u, i]), 0)
    for i, s in enumerate(("r", "ma", "med")):
        u = T["R"][:, i] >= 0
        m = clf().fit(Fa[u], T["R"][u, i])
        for o, f in zip(out, Fb):
            o[:, SL[s]] = np.log(m.predict_proba(f) + 1e-4)
    for i, s in enumerate(("alpha", "q")):
        u = ~np.isnan(T["C"][:, i])
        put(SL[s].start, reg().fit(Fa[u], T["C"][u, i]), 0, False)
    return out


# ---------------------------------------------------------------- decoding of the shared heads
def fit_thresholds(o, Y):
    """per-operation cut on validation signals of the training domains"""
    t = np.zeros(8)
    for k in range(8):
        c = np.quantile(o[:, k], np.linspace(0.3, 0.99, 70))
        a = [((o[:, k] > z) == Y[:, k]).mean() for z in c]
        t[k] = c[int(np.argmax(a))]
    return t


def decode_heads(o, thr):
    s = o[:, :8] - thr
    out = []
    for i in range(len(o)):
        sel = []
        for g in ((0, 1, 2), (4, 5), (3,), (6,), (7,)):
            k = max(g, key=lambda z: s[i, z])
            if s[i, k] > 0:
                sel.append(k)
        if len(sel) > 1:
            L = {}
            for n, (u, v) in enumerate(PAIRS):
                if u in sel and v in sel:
                    z = o[i, 8 + n]
                    L[u, v] = -np.logaddexp(0, -z)
                    L[v, u] = -np.logaddexp(0, z)
            sel = max(
                itertools.permutations(sel),
                key=lambda p: sum(L[p[a], p[b]] for a in range(len(p)) for b in range(a + 1, len(p))),
            )
        out.append([OPS[k] for k in sel])
    return out
