"""Scores for recovered histories. An order counts as right when it is one of the orders that give the observed window."""

import numpy as np
from sklearn.metrics import roc_auc_score
from .ops import OPS, IX


def label_matrix(S):
    Y = np.zeros((len(S), 8), int)
    for i, a in enumerate(S):
        for o, _ in a["chain"]:
            Y[i, IX[o]] = 1
    return Y


def auroc(Y, P):
    return np.array([roc_auc_score(Y[:, k], P[:, k]) if 0 < Y[:, k].sum() < len(Y) else np.nan for k in range(8)])


def edit(a, b):
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        p = d.copy()
        d[0] = i
        for j, y in enumerate(b, 1):
            d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (x != y))
    return d[-1]


def chain_scores(S, pred):
    """pred: list of operation lists, first operation first"""
    ex, st, ed, pr = [], [], [], []
    for a, p in zip(S, pred):
        od = a["orders"]
        t = [o for o, _ in a["chain"]]
        ex.append(list(p) in od)
        st.append(set(p) == set(t))
        ed.append(min(edit(list(p), o) for o in od) / max(len(t), len(p), 1))
        for i in range(len(t)):  # pairs whose order is the same in every acceptable order
            for j in range(i + 1, len(t)):
                if all(o.index(t[i]) < o.index(t[j]) for o in od):
                    pr.append(t[i] in p and t[j] in p and list(p).index(t[i]) < list(p).index(t[j]))
    return dict(chain=np.array(ex, float), set=np.array(st, float), edit=np.array(ed, float), order=np.array(pr, float))
