"""Writes the values of the data tables of the article and of the supplementary material to <results>/tables as CSV files. Tables whose experiments have not been run are skipped."""

from common import *
import csv, glob
from collections import Counter

OUT = RES + "tables/"
os.makedirs(OUT, exist_ok=True)
NAN = "n/a"
NM = {"One-step": "Single-pass classifier", "QUANT": "Quant", "Catch22": "Catch22+GBM", "Mantis": "Mantis-8M"}
OPN = dict(
    MA="Moving average",
    EMA="Exponential average",
    MED="Median",
    QUANT="Rounding",
    LIN="Linear interpolation",
    HOLD="Sample and hold",
    CLIP="Clipping",
    GAP="Gap filling",
)


def pc(v):
    return NAN if v is None or v != v else f"{100*v+1e-9:.1f}"


def f3(v):
    return NAN if v is None or v != v else f"{v:.3f}"


def ci(m, c):
    return f"{pc(m)} [{pc(c[0])}, {pc(c[1])}]"


def write(name, head, rows):
    csv.writer(open(OUT + name + ".csv", "w", newline="")).writerows([head] + rows)
    print(name, len(rows), "rows")


def order(M):
    return ["PEEL", "One-step"] + sorted(
        [k for k in M if k not in ("PEEL", "One-step", "greedy") and not k.startswith("no ")],
        key=lambda k: -M[k]["chain"],
    )


def main():
    R = load("main.json")
    M = R["methods"]
    P = load("parameters.json")
    ms = order(M)
    full = lambda k: P[k]["full"] if k in P else None
    write(
        "table_III_main",
        ["Method", "Recovery [95% CI]", "Full", "Order", "AUROC", "Trainings"],
        [
            [
                NM.get(k, k),
                ci(M[k]["chain"], M[k]["chain_ci"]),
                pc(full(k)),
                pc(M[k]["order"]),
                f3(M[k]["mean_auroc"]),
                M[k]["seeds"],
            ]
            for k in ms
        ],
    )
    write(
        "table_S3_domains",
        ["Method"] + R["domains"] + ["Mean [95% CI]", "AUROC"],
        [
            [NM.get(k, k)]
            + [pc(v) for v in M[k]["domain_chain"]]
            + [ci(M[k]["chain"], M[k]["chain_ci"]), f3(M[k]["mean_auroc"])]
            for k in ms
        ],
    )
    write(
        "table_S4_length_and_storage",
        ["Method"]
        + [f"{k} operations" for k in range(5)]
        + ["full precision", "step 1e-6 to 3e-5", "step 3e-5 to 1e-3"],
        [
            [NM.get(k, k) + ", all parameters"] + [pc(v) for v in P[k]["len_full"]] + [NAN] * 3
            for k in ("PEEL", "One-step")
        ]
        + [[NM.get(k, k)] + [pc(v) for v in M[k]["depth"] + M[k]["storage"]] for k in ms],
    )
    write(
        "table_S5_later_operations",
        ["Operation"] + [f"{m}, {i} later" for m in ("PEEL", "single pass") for i in range(4)],
        [
            [n] + [pc(R["recall"][m][o + str(i)][0]) for m in ("PEEL", "One-step") for i in range(4)]
            for o, n in list(OPN.items()) + [("", "All")]
        ],
    )
    write(
        "table_S7_parameters",
        ["Method", "r", "phase", "w (MA)", "w (Med)", "alpha", "q", "level"],
        [[NM.get(k, k)] + [pc(P[k]["param"][q]) for q in KEY] for k in ("PEEL", "One-step")],
    )
    write(
        "table_S8_confidence",
        ["Confidence from", "Windows", "Mean confidence", "Share right"],
        [[f"{int(b[0]*10)/10:.1f}", b[2], f3(b[0]), f3(b[1])] for b in P["PEEL"]["bins"]],
    )
    LB = {
        "no repeats or lines": "Repeats and lines",
        "no undoing": "Removal",
        "no storage step": "Storage step",
        "no extremes": "Extreme level",
        "no filter inversion": "Filter inversion",
        "no lattice": "Common step",
        "no decay ratio": "Decay ratio",
        "no masking": "Exclusion",
        "no spectral nulls": "Spectral nulls",
        "no step tolerance": "Rounding tolerance",
    }
    write(
        "table_S9_parts_left_out",
        ["Part left out", "Recovery", "Change [95% CI]"],
        [
            [LB[k], pc(M[k]["chain"]), ci(M[k]["gap0"], M[k]["gap0_ci"])]
            for k in sorted([k for k in LB if k in M], key=lambda k: M[k]["gap0"])
        ],
    )


def limits():
    T = load("theory.json")
    rr = (2, 3, 4, 5, 6, 8, 10, 12)
    a, b = [{round(r, 2): v for r, v in T[k]} for k in ("limit_normal", "limit_measured")]
    write(
        "table_S1_visible_interpolation",
        ["Ratio"] + list(rr),
        [
            ["(2), normal"] + [f"{a[r]:.2f}" for r in rr],
            ["(3)"] + [f"{.5*np.sqrt(W*np.log(r)/(r*np.log(7700))):.2f}" for r in rr],
            ["(2), measured"] + [f"{b[r]:.2f}" for r in rr],
        ],
    )


def uncover():
    U = load("uncover.json")
    write(
        "table_S6_below_the_last_operation",
        [
            "Last operation",
            "Cases",
            "Single pass",
            "After removal by PEEL",
            "After true removal",
            "Same operations when last",
        ],
        [
            [OPN[o], int(U[o]["cases"])] + [pc(U[o][k]) for k in ("single", "peel", "true_removal", "when_last")]
            for o in ("HOLD", "EMA", "LIN", "QUANT", "MA", "GAP", "CLIP", "MED")
        ],
    )


def rng_():
    A = [r for f in sorted(glob.glob(RES + "range_f*.json")) for r in json.load(open(f))]
    MM = ("PEEL", "one", "MultiRocket")
    rows = []
    if len({r["fold"] for r in A}) < 4:
        raise FileNotFoundError("range_f*.json")

    def g(t, v, m, k="chain"):
        x = [r[k] for r in A if r["test"] == t and r["value"] == v and r["method"] == m]
        return np.mean(x) if x else None

    for k in range(5):
        rows.append(
            ["Chain length", k]
            + [pc(np.mean([r["by_len"][k] for r in A if r["test"] == "main" and r["method"] == m])) for m in MM]
            + [NAN] * 3
        )
    for t, n in (
        ("depth", "Chain length"),
        ("noise", "Added error (s.d.)"),
        ("storage", "Storage step (s.d.)"),
        ("ratio", "Upsampling ratio"),
        ("length", "Window length"),
    ):
        rows += [
            [n, v] + [pc(g(t, v, m)) for m in MM] + [f3(g(t, v, m, "auroc")) for m in MM]
            for v in sorted({r["value"] for r in A if r["test"] == t})
        ]
    write(
        "table_S10_operating_range",
        ["Condition", "Value"]
        + [f"{k}, {m}" for k in ("Recovery", "AUROC") for m in ("PEEL", "single pass", "MultiRocket")],
        rows,
    )


def collections():
    C = load("collections.json")
    w = C["windows"]
    ds = list(dict.fromkeys(z["dom"] for z in w))
    g = lambda d, ty, k: np.mean([z[k] for z in w if z["dom"] == d and z["typ"] == ty])
    T = {d: [g(d, ty, k) for ty in (0, 1) for k in ("peel_ok", "one_ok")] for d in ds}
    write(
        "table_S11_collections",
        [
            "Collection",
            "PEEL, random order",
            "Single pass, random order",
            "PEEL, common order",
            "Single pass, common order",
        ],
        [[d] + [pc(v) for v in T[d]] for d in ds] + [["Mean"] + [pc(v) for v in np.mean(list(T.values()), 0)]],
    )
    rows = []
    for l, n in [("none", "None")] + [(o, OPN[o]) for o in ("CLIP", "GAP", "EMA", "QUANT", "MA", "MED")]:
        v = [z for z in C["covered"] if z["late"] == l]
        s = [z for z in v if z["r"] <= 6]
        li = lambda q: np.mean([z["line"] > 0.5 and z["line_r"] == z["r"] for z in q])
        pe = lambda q: np.mean([z["peel"] == z["r"] for z in q])
        rows.append(
            [n, pc(pe(v)), pc(li(v)), pc(pe(s)), pc(li(s)), pc(np.mean([z["one"] and z["one_r"] == z["r"] for z in s]))]
        )
    write(
        "table_S12_covered_interpolation",
        [
            "Later operation",
            "PEEL, r = 2 to 12",
            "Direct, r = 2 to 12",
            "PEEL, r = 2 to 6",
            "Direct, r = 2 to 6",
            "Single pass, r = 2 to 6",
        ],
        rows,
    )


def outdoor():
    Q = load("outdoor.json")["columns"]
    write(
        "table_S13_outdoor_variables",
        ["Variable", "History", "Ratio", "Step", "Multiples at the full hours", "Multiples between"],
        [
            [c, q["histories"][0][0], q["ratio"], q["step"], pc(q.get("at_hours")), pc(q.get("between"))]
            for c, q in Q.items()
        ],
    )


def forecast():
    MD = ("Linear", "LightGBM", "MLP", "PatchTST")
    rows = []
    for x in load("forecast.json"):
        q = x["horizons"]["30"]
        rows.append(
            [
                x["column"],
                f"{q['best_published']:.4g}",
                f"{q['best_measured']:.4g}",
                f"{q['factor']:.1f} [{q['ci'][0]:.1f}, {q['ci'][1]:.1f}]",
            ]
            + [f"{x['early'][g][m]/x['early'][g]['Persistence']:.2f}" for g in ("published", "measured") for m in MD]
        )
    write(
        "table_S14_forecast",
        ["Variable", "Error at 30 min, published", "Error at 30 min, measured", "Factor [95% CI]"]
        + [f"{m}, {g}" for g in ("published", "measured") for m in MD],
        rows,
    )


def devices():
    D = load("devices.json")
    A = load("align.json")
    tk = list(dict.fromkeys(x["task"] for x in D))
    rng = np.random.default_rng(0)
    v = {
        k: [np.array([x[k] for x in D if x["task"] == q]) for q in tk]
        for k in ("untreated", "augmented", "random", "one", "peel", "true")
    }
    for k in ("aligned", "clean"):
        v[k] = [np.array([x[k] for x in A if x["task"] == q]) for q in tk]

    def c(a):
        b = a[rng.integers(0, len(a), (10000, len(a)))].mean(1)
        return ci(a.mean(), (np.quantile(b, 0.025), np.quantile(b, 0.975)))

    rows = [
        [n] + [c(a) for a in v[k]]
        for k, n in (
            ("untreated", "None"),
            ("aligned", "None, features aligned with the device"),
            ("augmented", "Random chains, eight copies"),
            ("random", "Best of random candidates"),
            ("one", "History from the single-pass classifier"),
            ("peel", "History from PEEL"),
            ("true", "True chain"),
        )
    ]
    rows += [
        [n] + [c(v["peel"][i] - v[k][i]) for i in range(len(tk))]
        for k, n in (("augmented", "PEEL minus random chains"), ("one", "PEEL minus single pass"))
    ] + [["No device processing, unprocessed reference signals"] + [pc(a.mean()) for a in v["clean"]]]
    rows += [
        [f"Right histories from {n}"] + [sum(x["chain"] == x[k + "_chain"] for x in D if x["task"] == q) for q in tk]
        for k, n in (("peel", "PEEL"), ("one", "the single-pass classifier"))
    ]
    write("table_S15_devices", ["Processing of the reference signals"] + tk, rows)


def training_size():
    T = load("training_size.json")
    M = load("main.json")["methods"]
    short = lambda k, f: float(metrics.chain_scores(fold_data(eval_windows(), 0)[1], split(np.load(f)))["chain"].mean())
    one = {
        "PEEL": short("", PRED + "PEEL_f0_s0.npz"),
        "Single-pass classifier": short("", single_pass_fold(0)),
        "Sequence network": short("", WORK + "seqnet_f0.npz"),
    }
    g = lambda k: pc(T[k]["rate"]) if k in T else NAN
    write(
        "table_S16_training_size",
        ["Method", "1x", "4x", "16x"],
        [
            ["PEEL", pc(one["PEEL"]), g("peel"), NAN],
            ["Single-pass classifier", pc(one["Single-pass classifier"]), g("single"), g("single16")],
            ["Sequence network", pc(one["Sequence network"]), g("sequence"), NAN],
        ],
    )


if __name__ == "__main__":
    for f in (main, limits, uncover, rng_, collections, outdoor, forecast, devices, training_size):
        try:
            f()
        except FileNotFoundError as e:
            print(f.__name__, "skipped, missing", os.path.basename(str(e.filename or e)))
