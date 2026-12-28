"""Operating range: PEEL, the single-pass classifier, and MultiRocket trained with chains of up to five operations and scored by chain length, added error,
storage step, upsampling ratio, and window length (Fig. 4(b) to (e), Table S-X).
usage: python experiments/run_range.py 0,1,2,3"""

from error_level import *
import common

patch()


def conditions(pools, doms, f, n=size(500, 40)):
    """{(condition, value): windows}"""
    C = {}
    ops.acceptable_orders = lambda x, c, o, t: orders_free(x, c, o)

    def gen(d, seed, m=n, store=0.5, **kw):
        S = ops.make_windows(pools[d], m, seed, store=store, **kw)
        for a in S:
            a["dom"] = d
        return S

    for L in (128, 256, 512, 1024):
        old = ops.W
        ops.W = common.W = L
        C["length", L] = [a for k, d in enumerate(doms) for a in gen(d, 5000 + 10 * f + k)]
        ops.W = common.W = old
    for r in (4, 6, 8, 10, 12):
        C["ratio", r] = [
            a
            for k, d in enumerate(doms)
            for a in gen(d, 5100 + 10 * f + k, m=2 * n, ratios=(r,))
            if any(o in ops.UP for o, _ in a["chain"])
        ]
    rng = np.random.default_rng(5200 + f)
    deep = []
    for d in doms:
        for _ in range(n):
            t = [("MA", "EMA", "MED")[rng.integers(3)], ("LIN", "HOLD")[rng.integers(2)], "QUANT", "CLIP", "GAP"]
            a = ops.sample(rng, pools[d], types=[str(z) for z in rng.permutation(t)])
            a["dom"] = d
            deep.append(
                ops.stored(a, float(np.exp(rng.uniform(np.log(1e-6), np.log(1e-3)))) if rng.random() < 0.5 else 0.0)
            )
    C["depth", 5] = deep
    base = [a for k, d in enumerate(doms) for a in gen(d, 5300 + 10 * f + k, store=0.0)]
    for q in (0, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3):
        C["storage", q] = [ops.stored(a, q) for a in base]
    for z in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        C["noise", z] = [dict(a, x=a["x"] + rng.normal(size=len(a["x"])) * a["x"].std() * z) for a in base]
    return C


if __name__ == "__main__":
    pools = data.build_pools()
    S = eval_windows()
    for f in [int(z) for z in sys.argv[1].split(",")]:
        if os.path.exists(RES + f"range_f{f}.json"):
            continue
        doms = data.FOLDS[f]
        A = [
            a
            for k, d in enumerate(data.DOMAINS)
            if d not in doms
            for a in draw_wide(pools[d], d, N, 8000 + k, color=0.5)
        ]
        fn = WORK + f"peel_wide_f{f}.pkl"
        if os.path.exists(fn):
            P = pickle.load(open(fn, "rb"))
        else:
            P = peel.Peeler(0).fit(A)
            P.slim(fn)
        C = conditions(pools, doms, f)
        C["main", 0] = fold_data(S, f)[1]
        keys = list(C)
        M = {"one": dict(zip(keys, single_pass(*single_pass_sets(A), [feats(C[k]) for k in keys])))}
        print(f, "single pass ready", flush=True)
        va = split_val(A)
        Sva = [a for a, v in zip(A, va) if v]
        Sfi = [a for a, v in zip(A, va) if not v]
        k5 = [k for k in keys if k[0] != "length" or k[1] == 512]
        F = bl.rocket_features("MultiRocket", rocket_input(Sfi), [rocket_input(Sva)] + [rocket_input(C[k]) for k in k5])
        o = bl.linear_heads(F[0], bl.targets(Sfi), F[1:])
        th = bl.fit_thresholds(o[0], metrics.label_matrix(Sva))
        M["MultiRocket"] = {k: (v, bl.decode_heads(v, th)) for k, v in zip(k5, o[1:])}
        R = []
        M["PEEL"] = {}
        for k in keys:
            L = P.decode([a["x"] for a in C[k]])
            M["PEEL"][k] = (peel.marginals(L), [b[0] for b in peel.best(L)])
            Y = metrics.label_matrix(C[k])
            K = np.array([len(a["chain"]) for a in C[k]])
            for m in M:
                if k in M[m]:
                    c = metrics.chain_scores(C[k], M[m][k][1])["chain"]
                    R.append(
                        dict(
                            fold=f,
                            test=k[0],
                            value=k[1],
                            method=m,
                            n=len(C[k]),
                            chain=float(c.mean()),
                            by_len=[float(c[K == j].mean()) if (K == j).any() else None for j in range(6)],
                            auroc=float(np.nanmean(metrics.auroc(Y, M[m][k][0][:, :8]))),
                        )
                    )
            print(f, k, {r["method"]: round(r["chain"], 3) for r in R if (r["test"], r["value"]) == k}, flush=True)
        store(R, f"range_f{f}.json")
