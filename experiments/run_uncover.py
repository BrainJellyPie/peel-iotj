"""Is an earlier operation recognized once the later ones are removed with their true order, lengths, and smoothing factors? (Table S-VI)"""

from common import *
from collections import defaultdict

S = eval_windows()
out = defaultdict(list)
B = defaultdict(list)
FAM = {o: c for c, g in enumerate((ops.SMOOTH, ops.UP, ("QUANT",), ("CLIP",), ("GAP",))) for o in g}
Q = pickle.load(open(WORK + "full_peel_s0.pkl", "rb"))
for f in range(4):
    P = peeler(f)
    E = fold_data(S, f)[1]
    pp = [q[0] for q in Q[f]]
    on = split(np.load(single_pass_fold(f)))
    items = []
    for i, a in enumerate(E):
        h = dict(a["chain"])
        par = next((h[o].get("w", h[o].get("alpha")) for o in ("MA", "MED", "EMA") if o in h), 1.0)
        items.append((a["x"], a["orders"], par, i, ()))
    A = peel.pmap(peel._walk, items)
    pr = P.policy.predict_proba(np.array([r[0] for w in A for r in w])[:, P.cols])
    j = 0
    for a, w, p, o in zip(E, A, pp, on):
        od = a["orders"]
        done = []
        for r in w:
            q = pr[j].copy()
            j += 1
            for k in range(8):
                if any(FAM[OPS[k]] == FAM[z] for z in done):
                    q[k] = 0
            last = {z[-1] for z in od if z}
            nm = "none" if int(q.argmax()) == 8 else OPS[int(q.argmax())]
            if last:
                lab, od = peel.last_op(od)
                d = len(done)
                row = (nm in last, lab in p, lab in o, lab)
                out[d].append(row)
                if d:
                    B[done[-1], d].append(row)
                done.append(lab)
    print("fold", f, flush=True)
R = {}
last = defaultdict(list)
[last[x[3]].append(x[0]) for x in out[0]]
for d in range(4):
    v = np.array([x[:3] for x in out[d]], float)
    R[str(d)] = dict(cases=len(v), true_removal=v[:, 0].mean(), peel=v[:, 1].mean(), single=v[:, 2].mean())
for o in OPS:
    v = np.array([x[:3] for x in B[o, 1]], float)
    R[o] = dict(
        cases=len(v),
        when_last=np.mean([np.mean(last[x[3]]) for x in B[o, 1]]),
        true_removal=v[:, 0].mean(),
        peel=v[:, 1].mean(),
        single=v[:, 2].mean(),
    )
R = {k: {a: float(b) for a, b in v.items()} for k, v in R.items()}
store(R, "uncover.json", indent=1)
[print(k, v) for k, v in R.items()]
