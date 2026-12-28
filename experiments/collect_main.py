"""Summary of the main comparison over the eight domains: recovery rate with intervals, order, AUROC, results by chain length and storage step,
parts left out, and the share of operations found by the number of later operations (Table III, Tables S-III to S-V and S-IX, Figs. 3 and 4(a)).
Trains the single-pass classifier if its predictions are missing."""

from common import *
import glob, re

D = [d for f in data.FOLDS for d in f]
S = eval_windows()
EV = [fold_data(S, f)[1] for f in range(4)]
runs = {}
for fn in sorted(glob.glob(PRED + "*.npz")):
    m, f, s = re.match(r"(.*)_f(\d)_s(\d)\.npz", os.path.basename(fn)).groups()
    runs.setdefault(m, {}).setdefault(int(s), {})[int(f)] = fn
runs["One-step"] = {s: {f: single_pass_fold(f, s) for f in range(4)} for s in range(3)}
if os.path.exists(WORK + "seqnet_f3.npz"):
    runs["Sequence network"] = {0: {f: WORK + f"seqnet_f{f}.npz" for f in range(4)}}
R = {}
V = {}
V0 = {}
for m, sd in runs.items():
    if any(len(v) < 4 for v in sd.values()):
        print("incomplete, left out:", m)
        continue
    r = {k: [] for k in ("auroc", "chain", "order", "depth", "storage")}
    V[m] = 0
    for s, v in sd.items():
        ex, A, Od, dep, stg = [], [], [], [], []
        for f in range(4):
            z = np.load(v[f])
            E = EV[f]
            ch = split(z)
            Y = metrics.label_matrix(E)
            for i, d in enumerate(data.FOLDS[f]):
                j = slice(i * N, (i + 1) * N)
                c = metrics.chain_scores(E[j], ch[j])
                A.append(metrics.auroc(Y[j], z["M"][j][:, :8]))
                Od.append(c["order"].mean())
                x = c["chain"]
                ex.append(x)
                K = np.array([len(a["chain"]) for a in E[j]])
                u = np.array([a["store"] for a in E[j]])
                dep.append([x[K == k].mean() for k in range(5)])
                stg.append([x[u == 0].mean(), x[(u > 0) & (u < 3e-5)].mean(), x[u >= 3e-5].mean()])
        V[m] = V[m] + np.array(ex) / len(sd)
        if s == 0:
            V0[m] = np.array(ex)
        for k, x in (
            ("auroc", np.mean(A, 0)),
            ("chain", np.mean(ex)),
            ("order", np.mean(Od)),
            ("depth", np.mean(dep, 0)),
            ("storage", np.mean(stg, 0)),
        ):
            r[k].append(x)
    R[m] = {k: np.mean(x, 0).tolist() for k, x in r.items()}
    R[m].update(seeds=len(sd), mean_auroc=float(np.mean(R[m]["auroc"])), domain_chain=V[m].mean(1).tolist())
    print(m, round(R[m]["chain"], 4), flush=True)
rng = np.random.default_rng(0)
WB = []
for f in range(4):  # bootstrap over source signals within each domain
    for i, d in enumerate(data.FOLDS[f]):
        u, inv = np.unique([a["sid"] for a in EV[f][i * N : (i + 1) * N]], return_inverse=True)
        w = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=2000)[:, inv].astype(float)
        WB.append(w / w.sum(1, keepdims=True))


def bs(x):
    return np.quantile(np.mean([w @ x[q] for q, w in enumerate(WB)], 0), [0.025, 0.975]).tolist()


for m in R:
    R[m]["chain_ci"] = bs(V[m])
    if m.startswith("no "):
        R[m]["gap0"] = float((V0[m] - V0["PEEL"]).mean())
        R[m]["gap0_ci"] = bs(V0[m] - V0["PEEL"])  # same training seed as the complete method
rec = {}
for m in ("PEEL", "One-step"):
    A = {}
    for s, v in runs[m].items():
        for f in range(4):
            for a, c in zip(EV[f], split(np.load(v[f]))):
                t = [o for o, _ in a["chain"]]
                for i, o in enumerate(t):
                    A.setdefault(str(len(t) - 1 - i), []).append(o in c)
                    A.setdefault(o + str(len(t) - 1 - i), []).append(o in c)
    rec[m] = {k: [float(np.mean(v)), len(v)] for k, v in A.items()}
multi = float(np.mean([len(a["orders"]) > 1 for E in EV for a in E]))
store(dict(ops=OPS, domains=D, methods=R, recall=rec, multi=multi), "main.json", indent=1)
print("windows with several accepted orders", multi)
