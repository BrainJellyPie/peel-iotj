"""Main comparison with wider tolerances after storage and after the inversion of an average (Section S-II)."""

import os

os.environ["EXIF_WIDE_TOLERANCES"] = "1"
from common import *

assert traces.WIDE
S = eval_windows()
r = []
r0 = []
for f in range(4):
    A, E = fold_data(S, f)
    b = peel.best(peel.Peeler(0).fit(A).decode([a["x"] for a in E]))
    r.append(metrics.chain_scores(E, [q[0] for q in b])["chain"].mean())
    r0.append(metrics.chain_scores(E, split(np.load(PRED + f"PEEL_f{f}_s0.npz")))["chain"].mean())
    print("fold", f, "wider tolerances", round(r[-1], 4), "main comparison", round(r0[-1], 4), flush=True)
store(dict(wider=float(np.mean(r)), main=float(np.mean(r0))), "tolerance_variant.json")
