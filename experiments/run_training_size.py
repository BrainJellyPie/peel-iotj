"""Four and sixteen times as many training windows on the first fold (Section S-VIII).
usage: python experiments/run_training_size.py peel | single | sequence | single16"""

from common import *

F0 = 0
TE = data.FOLDS[F0]
TR = [(k, d) for k, d in enumerate(data.DOMAINS) if d not in TE]


def draw(a):
    d, k, n = a
    S = ops.make_windows(PL[d], n, k, store=0.5, color=0.5)
    return [dict(a, dom=d) for a in S]


def draw_measured(a):
    S = draw(a)
    return (
        np.array([peel._root((i, z["x"])).f for i, z in enumerate(S)], "f4"),
        bl.targets(S),
        metrics.label_matrix(S),
        np.array([z["dom"] + z["sid"] for z in S]),
    )


def write(which, E, ch, n):
    e = metrics.chain_scores(E, ch)["chain"]
    K = np.array([len(a["chain"]) for a in E])
    R = load("training_size.json") if os.path.exists(RES + "training_size.json") else {}
    R[which] = dict(rate=float(e.mean()), by_length=[float(e[K == k].mean()) for k in range(5)], windows=n)
    store(R, "training_size.json", indent=1)
    print(which, R[which])


if __name__ == "__main__":
    which = sys.argv[1]
    PL = data.build_pools()
    E = fold_data(eval_windows(), F0)[1]
    if which == "single16":
        with Pool(PROCS, initializer=peel._one_thread) as p:
            Q = p.map(draw_measured, [(d, 60000 + 100 * k + j, N) for k, d in TR for j in range(16)], chunksize=1)
        X, Y, sid = [np.concatenate([q[i] for q in Q]) for i in (0, 2, 3)]
        T = {k: np.concatenate([q[1][k] for q in Q]) for k in Q[0][1]}
        u = np.unique(sid)
        v = set(np.random.default_rng(0).permutation(u)[: int(0.12 * len(u))])
        va = np.array([z in v for z in sid])
        ((o, ch),) = single_pass(X[~va], {k: x[~va] for k, x in T.items()}, X[va], Y[va], [feats(E).astype("f4")])
        write(which, E, ch, len(X))
        sys.exit()
    with Pool(PROCS) as p:
        A = [
            a
            for q in p.map(draw, [(d, 20000 + 100 * k + j, N) for k, d in TR for j in range(4)], chunksize=1)
            for a in q
        ]
    if which == "peel":
        ch = [q[0] for q in peel.best(peel.Peeler(0).fit(A).decode([a["x"] for a in E]))]
    if which == "single":
        ((o, ch),) = single_pass(*single_pass_sets(A), [feats(E)])
    if which == "sequence":
        import run_seqnet as sn

        ch, _ = sn.decode(sn.train(sn.inp(A), sn.target(A), size(6, 1)), E)
    write(which, E, ch, len(A))
