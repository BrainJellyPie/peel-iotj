"""Sequence network: receives the differences on a logarithmic scale and names the operations one after another, from the last to the first (Section S-III).
usage: python experiments/run_seqnet.py folds epochs"""

from common import *
import torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(THREADS)
CAT = peel.CAT


def inp(S):
    X = np.zeros((len(S), 5, W), "f4")
    for i, a in enumerate(S):
        y = a["x"]
        y = (y - y.mean()) / (y.std() + 1e-300)
        d1 = np.diff(y, prepend=y[0])
        d2 = np.r_[0, np.diff(y, 2), 0]
        X[i, 0] = np.clip(y, -5, 5)
        X[i, 1] = np.log10(np.abs(d1) + 1e-8) / 4 + 1
        X[i, 2] = np.log10(np.abs(d2) + 1e-8) / 4 + 1
        X[i, 3] = np.log10(np.minimum(y.max() - y, y - y.min()) + 1e-8) / 4 + 1
        X[i, 4] = np.clip(d1, -3, 3)
    return X


class Blk(nn.Module):
    def __init__(s, c, k, d):
        super().__init__()
        s.a = nn.Conv1d(c, c, k, padding=d * (k // 2), dilation=d, groups=c // 8, bias=False)
        s.n = nn.BatchNorm1d(c)
        s.b = nn.Conv1d(c, 2 * c, 1)
        s.c = nn.Conv1d(2 * c, c, 1)

    def forward(s, x):
        return x + s.c(F.gelu(s.b(s.n(s.a(x)))))


class Net(nn.Module):
    def __init__(s, c=48, h=96):
        super().__init__()
        s.i = nn.Sequential(
            nn.Conv1d(5, c, 7, padding=3, bias=False),
            nn.BatchNorm1d(c),
            nn.GELU(),
            nn.Conv1d(c, c, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(c),
            nn.GELU(),
        )
        s.b = nn.ModuleList([Blk(c, 7, 1), Blk(c, 7, 2), nn.MaxPool1d(2), Blk(c, 7, 1), Blk(c, 7, 4)])
        s.e = nn.Embedding(10, 32)
        s.h0 = nn.Linear(2 * c, h)
        s.g = nn.GRUCell(32 + c, h)
        s.q = nn.Linear(h, c)
        s.o = nn.Linear(h + c + 2 * c, 9)

    def enc(s, x):
        z = s.i(x)
        for b in s.b:
            z = b(z)
        return z, torch.cat([z.mean(-1), z.amax(-1)], 1)

    def step(s, z, p, h, tok):
        a = torch.softmax(torch.einsum("bct,bc->bt", z, s.q(h)) / 7, 1)
        c = torch.einsum("bct,bt->bc", z, a)
        h = s.g(torch.cat([s.e(tok), c], 1), h)
        return s.o(torch.cat([h, c, p], 1)), h

    def forward(s, x, Y):
        z, p = s.enc(x)
        h = torch.tanh(s.h0(p))
        tok = torch.full((len(x),), 9)
        out = []
        for k in range(Y.shape[1]):
            o, h = s.step(z, p, h, tok)
            out.append(o)
            tok = Y[:, k].clamp(min=0)
        return torch.stack(out, 1)

    def decode(s, x):
        z, p = s.enc(x)
        h = torch.tanh(s.h0(p))
        n = len(x)
        tok = torch.full((n,), 9)
        ban = torch.zeros(n, 9, dtype=bool)
        seq = [[] for _ in range(n)]
        live = torch.ones(n, dtype=bool)
        P = torch.zeros(n, 8)
        for k in range(5):
            o, h = s.step(z, p, h, tok)
            q = torch.softmax(o.masked_fill(ban, -1e9), 1)
            P = torch.maximum(P, q[:, :8] * live[:, None])
            tok = q.argmax(1)
            for i in range(n):
                if live[i]:
                    t = int(tok[i])
                    if t == 8:
                        live[i] = False
                    else:
                        seq[i].append(OPS[t])
                        ban[i, torch.as_tensor([j for j in range(8) if CAT[j] == CAT[t]])] = True
            if not live.any():
                break
        return [q[::-1] for q in seq], P


def target(S):
    Y = -np.ones((len(S), 5), int)
    for i, a in enumerate(S):
        od = a["orders"]
        k = 0
        while True:
            op, od = peel.last_op(od)
            if op is None:
                Y[i, k] = 8
                break
            Y[i, k] = IX[op]
            k += 1
    return Y


def train(A, Y, ep, bs=64):
    A, Y = torch.as_tensor(A), torch.as_tensor(Y)
    torch.manual_seed(0)
    net = Net()
    n = len(A)
    sp = int(np.ceil(n / bs))
    o = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    h = torch.optim.lr_scheduler.OneCycleLR(o, 2.5e-3, total_steps=ep * sp, pct_start=0.15)
    for e in range(ep):
        net.train()
        tot = 0
        for j in torch.randperm(n).split(bs):
            l = F.cross_entropy(net(A[j], Y[j]).reshape(-1, 9), Y[j].reshape(-1), ignore_index=-1, label_smoothing=0.02)
            o.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            o.step()
            h.step()
            tot += float(l)
        print("epoch", e + 1, "loss", round(tot / sp, 3), flush=True)
    return net.eval()


def decode(net, S):
    ch = []
    P = []
    with torch.inference_mode():
        for b in torch.as_tensor(inp(S)).split(500):
            q, p = net.decode(b)
            ch += q
            P.append(p)
    return ch, torch.cat(P).numpy()


if __name__ == "__main__":
    S = eval_windows()
    ep = int(sys.argv[2])
    for f in [int(z) for z in sys.argv[1].split(",")]:
        fn = WORK + f"seqnet{'' if ep == 8 else ep}_f{f}.npz"
        if os.path.exists(fn):
            continue
        A, E = fold_data(S, f)
        ch, P = decode(train(inp(A), target(A), size(ep, 1)), E)
        np.savez_compressed(fn, M=P, chain=np.array([">".join(q) for q in ch]))
        print("fold", f, "recovery", metrics.chain_scores(E, ch)["chain"].mean().round(4), flush=True)
