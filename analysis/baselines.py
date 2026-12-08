#!/usr/bin/env python3
"""Score 5 published stability fixes on this pack's test, and check whether log Z drifts in longer runs.

    python3 analysis/baselines.py [pack]     # writes runs/baselines.json and figs/fig3_logz.png

Test: for each fix, compare learning-rate sweeps with and without it on the learning rates both ran.
Score = best loss with the fix minus best loss without it (negative = the fix helps), and
edge lr ratio = largest lr within 0.10 of best, with the fix / without it (above 1 = a wider stable range).
Rows: runs/reused.jsonl (200-step sweeps: z-loss, QK-norm) and runs/reused_fixes.jsonl
(100-step sweeps with 64-token windows: warmup; 200-step sweeps: output-head and embedding learning rates;
400/800/2000-step sweeps for log Z).
"""
import json, os, sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zloss_analysis import best_of, edge_of  # noqa: E402

P = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, ".."))


def fam_of(r):
    return r.get("family") or r["tag"].split("_")[0]


def load():
    S = defaultdict(dict)
    for f in ("runs/reused.jsonl", "runs/reused_fixes.jsonl"):
        for l in open(os.path.join(P, f)):
            r = json.loads(l); c = r["config"]
            S[(fam_of(r), c["d"], c["qk_norm"], c["steps"], float(c["zloss"]))][c["lr"]] = r
    return S


def cmp(a, b):
    com = sorted(set(a) & set(b))
    if len(com) < 4:
        return None
    pa = [(lr, a[lr]["val_loss"]) for lr in com]; pb = [(lr, b[lr]["val_loss"]) for lr in com]
    ba, bb = best_of(pa), best_of(pb)
    ea, eb = edge_of(pa, ba[1]), edge_of(pb, bb[1])
    return {"best_loss_change": ba[1] - bb[1], "best_lr_ratio": ba[0] / bb[0],
            "edge_lr_ratio": ea / eb if ea and eb else None, "n_lrs": len(com)}


def main():
    S = load()
    fixes = [
        ("z-loss 1e-4", "Chowdhery et al. 2022", "2204.02311", lambda k: k[0] == "msl" and k[3] == 200 and k[4] == 1e-4,
         lambda k: ("msl", k[1], k[2], 200, 0.0), "200 steps, widths 32-512, QK-norm on and off"),
        ("QK-norm", "Henry et al. 2020; Dehghani et al. 2023", "2010.04245; 2302.05442",
         lambda k: k[0] == "msl" and k[3] == 200 and k[4] == 0.0 and k[2] == 1, lambda k: ("msl", k[1], 0, 200, 0.0),
         "200 steps, widths 32-512"),
        ("warmup 20% instead of 5%", "Wortsman et al. 2023", "2309.14322", lambda k: k[0] == "msls10w20",
         lambda k: ("msls10", k[1], k[2], 100, 0.0), "100 steps, 64-token windows, widths 16-128, QK-norm on and off"),
        ("output-head lr fixed at 0.01", "Everett et al. 2024", "2407.05872", lambda k: k[0] == "mslfh",
         lambda k: ("msl", k[1], k[2], 200, 0.0), "200 steps, widths 64-128, QK-norm on and off"),
        ("embedding and head lr fixed at 0.01", "Yang et al. 2022", "2203.03466", lambda k: k[0] == "mslfa",
         lambda k: ("msl", k[1], k[2], 200, 0.0), "200 steps, widths 32-256, QK-norm on and off"),
    ]
    out = {"fixes": [], "logz_vs_steps": []}
    for name, cite, arxiv, sel, base, where in fixes:
        res = []
        for k, v in sorted(S.items()):
            if not sel(k) or base(k) not in S:
                continue
            c = cmp(v, S[base(k)])
            if c:
                c.update({"d": k[1], "qk_norm": k[2], "steps": k[3]}); res.append(c)
        bl = [r["best_loss_change"] for r in res]; er = [r["edge_lr_ratio"] for r in res if r["edge_lr_ratio"]]
        out["fixes"].append({"name": name, "cite": cite, "arxiv": arxiv, "where": where, "settings": len(res),
                             "best_loss_change_range": [min(bl), max(bl)], "best_loss_change_mean": float(np.mean(bl)),
                             "edge_lr_ratio_range": [min(er), max(er)], "rows": res})
        print(f"{name:38s} {len(res):2d} settings  best loss change {min(bl):+.3f}..{max(bl):+.3f} (mean {np.mean(bl):+.3f})"
              f"  edge lr x{min(er):.2f}-{max(er):.2f}")
    for k, v in sorted(S.items()):
        if k[0] != "msl" or k[4] != 0.0 or k[1] not in (32, 64, 128):
            continue
        pts = sorted((lr, r["val_loss"]) for lr, r in v.items())
        blr, bl, _ = best_of(pts)
        r = min(v.items(), key=lambda kv: abs(np.log(kv[0] / blr)))[1]
        out["logz_vs_steps"].append({"d": k[1], "qk_norm": k[2], "steps": k[3], "best_loss": bl,
                                     "logz_mean": r["diag"]["logz_mean"], "logz_absmax": r["diag"]["logz_absmax"]})
    lz = [x["logz_mean"] for x in out["logz_vs_steps"]]
    out["logz_mean_range"] = [min(lz), max(lz)]
    print("mean logZ at the best lr, 200-2000 steps, widths 32-128:", round(min(lz), 2), "-", round(max(lz), 2))
    json.dump(out, open(os.path.join(P, "runs/baselines.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4))
    cols = {32: "#2a9d8f", 64: "#1f4e9c", 128: "#d1495b"}
    for ax, key, lab in ((axs[0], "logz_mean", "(a) mean log Z at the best lr"), (axs[1], "logz_absmax", "(b) largest log Z at the best lr")):
        for d in (32, 64, 128):
            for qk, ls_ in ((1, "-"), (0, ":")):
                pts = sorted((x["steps"], x[key]) for x in out["logz_vs_steps"] if x["d"] == d and x["qk_norm"] == qk)
                ax.plot(*zip(*pts), ls_, marker="o", ms=3, color=cols[d], label=f"width {d}" if qk else None)
        ax.axhline(np.log(1024), color="0.5", lw=0.6)
        ax.set_xscale("log"); ax.set_xlabel("training steps"); ax.set_title(lab, fontsize=8)
    axs[0].text(210, np.log(1024) + 0.05, "log 1024 (uniform guess)", fontsize=6.5, color="0.4")
    axs[0].set_ylim(6.5, 8.6); axs[1].set_ylim(6, 18.5); axs[1].text(210, np.log(1024) + 0.25, "log 1024", fontsize=6.5, color="0.4")
    axs[0].set_ylabel("log Z")
    axs[1].legend(frameon=False, fontsize=6.5, title="solid: QK-norm on, dotted: off", title_fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(P, "figs/fig3_logz.png"), dpi=200)


if __name__ == "__main__":
    main()
