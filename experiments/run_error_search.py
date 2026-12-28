"""The search for small errors (error_level.py) switched on for the main comparison and for the 18 collections (Sections S-II and S-V).
usage: python experiments/run_error_search.py main | collections"""

from error_level import *

if __name__ == "__main__":
    patch()
    if sys.argv[1] == "main":
        S = eval_windows()
        r = []
        ch = []
        for f in range(4):
            E = fold_data(S, f)[1]
            b = peel.best(peeler(f).decode([a["x"] for a in E]))
            r.append(metrics.chain_scores(E, [q[0] for q in b])["chain"].mean())
            ch.append(np.mean([list(q[0]) != o for q, o in zip(b, split(np.load(PRED + f"PEEL_f{f}_s0.npz")))]))
        out = dict(rate=float(np.mean(r)), changed=float(np.mean(ch)))
    else:
        import run_collections as rc

        A = rc.draw_windows()
        R = load("collections.json")["windows"]
        b = peel.best(peeler_all().decode([a["x"] for a in A]))
        o = np.array([h[0] in a["orders"] for a, h in zip(A, b)])
        z = np.array([r["peel_ok"] for r in R])
        ty = np.array([r["typ"] for r in R])
        out = dict(
            changed=float(np.mean([list(h[0]) != list(r["peel"]) for h, r in zip(b, R)])),
            **{
                f"{n}_{t}": float(v[ty == i].mean())
                for i, t in enumerate(("random", "common"))
                for n, v in (("without", z), ("with", o))
            },
        )
    store(out, f"error_search_{sys.argv[1]}.json")
    print(out)
