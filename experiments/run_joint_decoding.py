"""The single-pass classifier decoded by the product of its probabilities over all 1533 valid histories instead of thresholds, and leads over the eight domains (Section S-IV)."""

from common import *
from scipy import stats

FA = ((0, 1, 2), (4, 5), (3,), (6,), (7,))
S = eval_windows()
ls = lambda x: -np.logaddexp(0, -x)
H = [
    p
    for m in range(32)
    for sel in itertools.product(*[FA[i] for i in range(5) if m >> i & 1])
    for p in itertools.permutations(sel)
]
print(len(H), "valid histories")
PI = {}
for n, (u, v) in enumerate(bl.PAIRS):
    PI[u, v] = (n, 1)
    PI[v, u] = (n, -1)
pres = np.array([[k in h for k in range(8)] for h in H], float)
pair = np.zeros((len(H), 56))
R = dict(joint=[], thresholds=[])
for a, h in enumerate(H):
    for i in range(len(h)):
        for j in range(i + 1, len(h)):
            c, s = PI[h[i], h[j]]
            pair[a, c + (0 if s > 0 else 28)] = 1
for f in range(4):
    E = fold_data(S, f)[1]
    z = np.load(single_pass_fold(f))
    h = z["heads"].astype(float)
    sc = ls(h[:, :8]) @ pres.T + ls(-h[:, :8]) @ (1 - pres).T + np.c_[ls(h[:, 8:36]), ls(-h[:, 8:36])] @ pair.T
    R["joint"].append(metrics.chain_scores(E, [[OPS[k] for k in H[i]] for i in sc.argmax(1)])["chain"].mean())
    R["thresholds"].append(metrics.chain_scores(E, split(z))["chain"].mean())
R = {k: float(np.mean(v)) for k, v in R.items()}
rows = pickle.load(open(WORK + "parameters.pkl", "rb"))
dom = {}
for m in rows:
    dom[m] = [np.array([r[j] for r in rows[m]]).reshape(3, 8, N).mean((0, 2)) for j in (4, 5)]
for i, n in enumerate(("rate", "full")):
    g = dom["PEEL"][i] - dom["One-step"][i]
    hw = stats.t.ppf(0.975, 7) * g.std(ddof=1) / np.sqrt(8)
    R["lead_over_domains_" + n] = [float(g.mean()), float(g.mean() - hw), float(g.mean() + hw)]
store(R, "joint_decoding.json")
print(R)
