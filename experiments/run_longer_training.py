"""Three networks trained for 20 epochs instead of 12 on the first fold (Section S-III)."""

from run_main import *

I, V, E, va, T, (A, B, C) = parts(eval_windows(), 0)
R = []
for nm in ("Constrained CNN", "ResNet-1D", "TSLANet"):
    torch.manual_seed(0)
    ov, ot = bl.train_net(bl.NETS[nm](), A, T, [B, C], ep=size(20, 1), seed=0)
    ch = bl.decode_heads(ot, bl.fit_thresholds(ov, metrics.label_matrix(V)))
    short = np.load(PRED + f"{nm}_f0_s0.npz")
    R.append(
        dict(
            method=nm,
            epochs_20=float(metrics.chain_scores(E, ch)["chain"].mean()),
            epochs_12=float(metrics.chain_scores(E, split(short))["chain"].mean()),
        )
    )
    print(R[-1], flush=True)
    store(R, "longer_training.json")
