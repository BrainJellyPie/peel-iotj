"""Series examined per window, time relative to the single-pass classifier, and size of the trees (Section S-III)."""

from common import *
import lightgbm as lgb

P = peeler(0)
X = [a["x"] for a in fold_data(eval_windows(), 0)[1]][:1500]
cnt = [0]


def pmap1(f, items, procs=1, chunk=64):
    items = list(items)
    cnt[0] += len(items)
    return [f(a) for a in items]


peel.pmap = pmap1
P.decode(X[:50])
cnt[0] = 0
t = time.time()
P.decode(X)
tp = time.time() - t
states = cnt[0] / len(X)
F = np.array([peel._root((i, x)).f for i, x in enumerate(X)])
rng = np.random.default_rng(0)
mods = [
    lgb.LGBMClassifier(
        n_estimators=260, num_leaves=31, learning_rate=0.06, colsample_bytree=0.5, verbose=-1, n_jobs=THREADS
    ).fit(F, rng.integers(0, 2, len(F)))
    for _ in range(6)
]
t = time.time()
G = np.array([peel._root((i, x)).f for i, x in enumerate(X)])
tf = time.time() - t
t = time.time()
[m.predict_proba(G) for m in mods]
to = tf + (time.time() - t) / 6 * (8 + 28 + 3 + 2)
r = dict(series_per_window=states, relative_time=tp / to, megabytes=len(pickle.dumps(P)) / 1e6)
store(r, "cost.json")
print(r)
