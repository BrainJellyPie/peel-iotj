"""Main comparison: recovery of processing histories on signal domains that are absent from training (Table III, Tables S-III and S-IV).
usage: python experiments/run_main.py peel[:variant,...] | feat:name,... | net:name,...   seeds   folds
Each run writes window-level predictions to <work>/pred/<method>_f<fold>_s<seed>.npz, which collect_main.py summarises.
"""

from common import *
import torch

torch.set_num_threads(THREADS)


def pack(leaves):
    """compact record of the history tree: operation scores, best history, its weight, parameters"""
    M = peel.marginals(leaves)
    B = peel.best(leaves)
    par = [
        json.dumps(
            [
                {k: (float(v) if not isinstance(v, np.ndarray) else np.flatnonzero(v).tolist()) for k, v in t.items()}
                for t in b[2]
            ]
        )
        for b in B
    ]
    return dict(
        M=M.astype("f4"),
        chain=np.array([">".join(b[0]) for b in B]),
        conf=np.array([b[1] for b in B], "f4"),
        par=np.array(par),
        n=np.array([len(l) for l in leaves]),
    )


def save(name, f, s, **k):
    np.savez_compressed(PRED + f"{name}_f{f}_s{s}.npz", **k)


def done(name, f, s):
    return os.path.exists(PRED + f"{name}_f{f}_s{s}.npz")


# parts left out in Fig. 4(a): 'off' disables a part of the procedure, 'drop' removes measurements from the input of the classifier
ABL = {
    "PEEL": {},
    "no undoing": dict(off=("undo",)),
    "no filter inversion": dict(off=("filter",)),
    "no masking": dict(off=("mask",)),
    "no step tolerance": dict(off=("step",)),
    "no storage step": dict(off=("store",)),
    "no repeats or lines": dict(drop=("hold_", "d1_", "lin_", "d2_", "z1_", "z2_", "flat_", "line", "match_", "med")),
    "no lattice": dict(drop=("lat_", "levels", "max_off", "min_off", "ext_off", "prev_lat")),
    "no extremes": dict(
        drop=("n_max", "n_min", "max_", "min_", "ext_", "top_gap", "line_hits", "line_over", "line_bal")
    ),
    "no spectral nulls": dict(drop=("null", "deep")),
    "no decay ratio": dict(drop=("decay", "prev_decay")),
}


def report(nm, f, s, M, ch, E, t):
    c = metrics.chain_scores(E, ch)
    print(
        nm,
        f,
        s,
        round(time.time() - t),
        "AUROC %.4f recovery %.4f order %.4f"
        % (np.nanmean(metrics.auroc(metrics.label_matrix(E), M)), c["chain"].mean(), c["order"].mean()),
        flush=True,
    )


def run_peel(S, folds, seeds, names):
    for f in folds:
        A, E = fold_data(S, f)
        X = [a["x"] for a in E]
        shared = {}
        for nm in names:
            cache = (
                shared if nm == "PEEL" or "drop" in ABL[nm] else {}
            )  # leaving out measurements changes the input of the classifier only
            for s in seeds:
                if done(nm, f, s):
                    continue
                P = peel.Peeler(s, **ABL[nm]).fit(A, cache)
                for v, k in [(nm, {})] if nm != "PEEL" else [("PEEL", {}), ("greedy", dict(greedy=True))]:
                    t = time.time()
                    r = pack(P.decode(X, **k))
                    save(v, f, s, **r)
                    report(v, f, s, r["M"], split(r), E, t)
                if s == 0 and nm == "PEEL":
                    P.slim(WORK + f"peeler_f{f}.pkl")


def finish(nm, f, s, ov, ot, V, E, t):
    ch = bl.decode_heads(ot, bl.fit_thresholds(ov, metrics.label_matrix(V)))
    save(nm, f, s, M=ot[:, :8], heads=ot, chain=np.array([">".join(c) for c in ch]))
    report(nm, f, s, ot[:, :8], ch, E, t)


def parts(S, f):
    A, E = fold_data(S, f)
    va = split_val(A)
    V = [a for a, v in zip(A, va) if v]
    I = [a for a, v in zip(A, va) if not v]
    return I, V, E, va, bl.targets(I), [rocket_input(z) for z in (I, V, E)]


def run_feat(S, folds, seeds, names):
    from exif.catch22 import catch22

    for f in folds:
        I, V, E, va, T, (A, B, C) = parts(S, f)
        for nm in names:
            for s in seeds:
                if done(nm, f, s):
                    continue
                t = time.time()
                if nm in ("MiniRocket", "MultiRocket", "Hydra"):
                    F = bl.rocket_features(nm, A, [B, C], s)
                    ov, ot = bl.linear_heads(F[0], T, F[1:], s)
                elif nm == "QUANT":
                    F = bl.rocket_features(nm, A, [B, C], s)
                    ov, ot = bl.tree_heads(F[0], T, F[1:], s, "et")
                elif nm == "Catch22":
                    ov, ot = bl.tree_heads(catch22(A), T, [catch22(B), catch22(C)], s)
                elif nm == "Mantis":
                    Z = np.load(WORK + "mantis.npz")
                    te = data.FOLDS[f]
                    Et = np.concatenate([Z["train_" + d] for d in data.DOMAINS if d not in te])
                    ov, ot = bl.linear_heads(Et[~va], T, [Et[va], np.concatenate([Z["eval_" + d] for d in te])], s, 25)
                else:
                    raise ValueError(nm)
                finish(nm, f, s, ov, ot, V, E, t)


def run_net(S, folds, seeds, names, ep=size(12, 1)):
    for s in seeds:
        for f in folds:
            I, V, E, va, T, (A, B, C) = parts(S, f)
            for nm in names:
                if done(nm, f, s):
                    continue
                t = time.time()
                torch.manual_seed(s)
                ov, ot = bl.train_net(bl.NETS[nm](), A, T, [B, C], ep=ep, seed=s)
                finish(nm, f, s, ov, ot, V, E, t)


if __name__ == "__main__":
    mode, _, names = sys.argv[1].partition(":")
    seeds = [int(z) for z in sys.argv[2].split(",")]
    folds = [int(z) for z in sys.argv[3].split(",")]
    names = names.split(",") if names else ["PEEL"]
    dict(peel=run_peel, feat=run_feat, net=run_net)[mode](eval_windows(), folds, seeds, names)
