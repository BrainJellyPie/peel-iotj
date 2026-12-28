"""Full recovery with all parameters, reliability of the confidence, unprocessed windows, and chains that end in rounding
(Table III, Tables S-IV, S-VII, and S-VIII, Figs. 3(d) and 4(f), Section S-IV)."""

from common import *

note_inversions()
S = eval_windows()
EV = [fold_data(S, f)[1] for f in range(4)]
TR = [[truth(a) for a in E] for E in EV]


def run_peel(s):
    fn = WORK + f"full_peel_s{s}.pkl"
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    S0 = windows()
    out = []
    for f in range(4):
        P = peeler(f) if s == 0 else peel.Peeler(s).fit(fold_data(S0, f)[0])
        B = peel.best(P.decode([a["x"] for a in EV[f]]))
        out.append([(b[0], float(b[1]), strip(b)) for b in B])
        print(
            "seed",
            s,
            "fold",
            f,
            "same histories as in run_main.py",
            np.mean([list(b[0]) == c for b, c in zip(B, split(np.load(PRED + f"PEEL_f{f}_s{s}.npz")))]),
            flush=True,
        )
    pickle.dump(out, open(fn, "wb"))
    return out


def sig(x):
    return 1 / (1 + np.exp(-x))


def single_confidence(h, c):
    """product of the probabilities behind the chain c"""
    pr = sig(h[:8])
    q = 1.0
    for g in ((0, 1, 2), (4, 5), (3,), (6,), (7,)):
        q *= max([pr[k] for k in g if OPS[k] in c] or [np.prod([1 - pr[k] for k in g])])
    for n, (u, v) in enumerate(bl.PAIRS):
        if OPS[u] in c and OPS[v] in c:
            q *= sig(h[8 + n]) if c.index(OPS[u]) < c.index(OPS[v]) else 1 - sig(h[8 + n])
    return q


rows = {"PEEL": [], "One-step": []}
inv = []


def add(m, s, f, ch, pa, conf):
    E = EV[f]
    ex = metrics.chain_scores(E, ch)["chain"]
    for i, (a, c, p, t) in enumerate(zip(E, ch, pa, TR[f])):
        h = hits(c, p, t)
        rows[m].append(
            (
                s,
                f,
                i // N,
                len(a["chain"]),
                float(ex[i]),
                float(ex[i]) * all(h.values()),
                h,
                float(conf[i]),
                a["chain"][-1][0] if a["chain"] else "",
                a["sid"],
            )
        )


for s in range(3):
    Q = run_peel(s)
    for f in range(4):
        add("PEEL", s, f, [q[0] for q in Q[f]], [par_peel(q[0], q[2]) for q in Q[f]], [q[1] for q in Q[f]])
        if s == 0:
            inv += [(k, t["inv"]) for q in Q[f] for k, t in zip(q[0], q[2]) if k in ("MA", "EMA") and t]
ST = [[(x.sol.copy(), x.y) for x in peel.pmap(peel._root, [(i, a["x"]) for i, a in enumerate(E)])] for E in EV]
for s in range(3):
    for f in range(4):
        z = np.load(single_pass_fold(f, s))
        ch = split(z)
        h = z["heads"]
        lat = z["lat"]
        add(
            "One-step",
            s,
            f,
            ch,
            [par_single(h[i], c, *ST[f][i], lat[i]) for i, c in enumerate(ch)],
            [single_confidence(h[i], c) for i, c in enumerate(ch)],
        )
pickle.dump(rows, open(WORK + "parameters.pkl", "wb"))
rng = np.random.default_rng(0)
O = {}


def arr(m, j):
    return np.array([r[j] for r in rows[m]], float).reshape(3, 4, 2, N)


for m in rows:
    e, g, K, cf = arr(m, 4), arr(m, 5), arr(m, 3), arr(m, 7)
    by = lambda x: [
        float(np.mean([[x[:, f, d][K[:, f, d] == k].mean() for d in range(2)] for f in range(4)])) for k in range(5)
    ]
    H = {k: [] for k in KEY}
    for r in rows[m]:
        [H[k].append(v) for k, v in r[6].items()]
    c0, e0 = cf[0].ravel(), e[0].ravel()
    b = np.clip((c0 * 10).astype(int), 0, 9)
    q = np.argsort(-c0, kind="stable")
    a = np.cumsum(e0[q]) / np.arange(1, len(q) + 1)
    u = K[0].ravel() == 0
    L = np.array([r[8] for r in rows[m]]).reshape(3, -1)[0]
    O[m] = dict(
        rate=e.mean(),
        full=g.mean(),
        dom_full=g.mean((0, 3)).ravel().tolist(),
        len_full=by(g),
        param={k: float(np.mean(v)) for k, v in H.items()},
        bins=[
            (float(c0[b == i].mean()), float(e0[b == i].mean()), int((b == i).sum()))
            for i in range(10)
            if (b == i).any()
        ],
        ece=float(
            sum(abs(c0[b == i].mean() - e0[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any())
        ),
        kept=[(np.arange(1, len(q) + 1) / len(q))[::50].tolist(), a[::50].tolist()],
        half=float(a[len(q) // 2 - 1]),
        unprocessed=float(e0[u].mean()),
        unprocessed_conf={t: [float((c0[u] >= t).mean()), float(e0[u & (c0 >= t)].mean())] for t in (0.7, 0.8, 0.9)},
        last_rounding=float(e0[L == "QUANT"].mean()),
    )
sid = np.array([r[9] for r in rows["PEEL"]]).reshape(3, 4, 2, N)[0]
WB = []
for f in range(4):
    for d in range(2):
        u, iv = np.unique(sid[f, d], return_inverse=True)
        w = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=2000)[:, iv].astype(float)
        WB.append(w / w.sum(1, keepdims=True))


def bs(X):
    return np.quantile(
        np.mean([WB[f * 2 + d] @ X[f, d] for f in range(4) for d in range(2)], 0), [0.025, 0.975]
    ).tolist()


for j, n in ((4, "rate"), (5, "full")):
    A, B = arr("PEEL", j).mean(0), arr("One-step", j).mean(0)
    O["PEEL"][n + "_ci"] = bs(A)
    O["One-step"][n + "_ci"] = bs(B)
    O["gap_" + n] = [float((A - B).mean()), *bs(A - B)]
    O["gap_dom_" + n] = (A - B).mean(-1).ravel().tolist()
O["inverted"] = {k: float(np.mean([v for z, v in inv if z == k])) for k in ("MA", "EMA")}
# which operations are missed, and what is named in unprocessed windows
for m in rows:
    miss = {o: 0 for o in OPS}
    un = {o: 0 for o in OPS}
    nu = 0
    for f in range(4):
        ch = [q[0] for q in run_peel(0)[f]] if m == "PEEL" else split(np.load(single_pass_fold(f)))
        for a, c in zip(EV[f], ch):
            for o, _ in a["chain"]:
                miss[o] += o not in c
            if not a["chain"]:
                nu += 1
                [un.__setitem__(o, un[o] + 1) for o in c]
    O[m]["missed"] = {o: v / sum(miss.values()) for o, v in miss.items()}
    O[m]["named_in_unprocessed"] = {o: v / nu for o, v in un.items()}
store(O, "parameters.json", indent=1)
for m in rows:
    print(m, {k: v for k, v in O[m].items() if k != "kept"})
print({k: v for k, v in O.items() if k not in rows})
