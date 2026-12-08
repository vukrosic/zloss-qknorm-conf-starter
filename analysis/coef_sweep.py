#!/usr/bin/env python3
"""z-loss strength sweep: does a 10-1000x stronger z-loss change the loss?

    python3 analysis/coef_sweep.py [pack]     # reads runs/new.jsonl + runs/reused.jsonl, writes runs/coef.json, figs/fig4_coef.png

For widths 32 and 64 (QK-norm on, and off at width 64), z-loss c in {0, 1e-4, 1e-3, 1e-2, 1e-1} at 5 learning rates
(0.0054-0.218). c = 0 and 1e-4 rows come from runs/reused.jsonl. Reported per (width, QK-norm, c):
best loss minus the c = 0 best on the rates both ran (width 32: 3 rates, best at the grid edge), loss change at the two largest rates, and mean log Z.
"""
import json, os, sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zloss_analysis import best_of  # noqa: E402

P = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, ".."))
LRS = [0.00537824, 0.01054135, 0.02892547, 0.11112007, 0.21779533]


def key_lr(lr):
    return min(LRS, key=lambda x: abs(np.log(x / lr)))


def main():
    S = defaultdict(dict)
    for f in ("runs/reused.jsonl", "runs/new.jsonl"):
        for l in open(os.path.join(P, f)):
            r = json.loads(l); c = r.get("config") or r.get("args")
            if c["d"] not in (32, 64) or c.get("steps") != 200 or not r["tag"].startswith(("msl_", "zq_")):
                continue
            S[(c["d"], c["qk_norm"], float(c["zloss"]))][c["lr"]] = r
    out = []
    for (d, qk, z), v in sorted(S.items()):
        base = S.get((d, qk, 0.0))
        if not base or (d, qk) == (32, 0):
            continue
        v = {lr: r for lr, r in v.items() if any(abs(np.log(lr / x)) < 1e-3 for x in LRS)}   # the 5 sweep rates
        if len(v) < 5:
            continue
        com = sorted(set(v) & set(base))   # compare on the rates both ran (width 32: 3 of the 5)
        bz = best_of([(lr, v[lr]["val_loss"]) for lr in com]); b0 = best_of([(lr, base[lr]["val_loss"]) for lr in com])
        lz = [v[lr]["diag"]["logz_mean"] for lr in com if v[lr].get("diag")]
        out.append({"d": d, "qk_norm": qk, "zloss": z, "best_loss": bz[1], "best_loss_change": bz[1] - b0[1],
                    "best_lr": bz[0], "best_lr_ratio": bz[0] / b0[0], "best_at_grid_edge": bz[2] or b0[2], "n_lrs": len(com),
                    "loss_change_by_lr": {f"{lr:.4g}": v[lr]["val_loss"] - base[lr]["val_loss"] for lr in com},
                    "logz_mean": float(np.mean(lz)) if lz else None})
        print(f"d{d} qk{qk} c={z:g}: best loss {bz[1]:.4f} ({bz[1]-b0[1]:+.4f}), best lr x{bz[0]/b0[0]:.2f}, "
              f"mean logZ {np.mean(lz) if lz else float('nan'):.2f}, by lr "
              + " ".join(f"{v[lr]['val_loss']-base[lr]['val_loss']:+.3f}" for lr in com))
    json.dump(out, open(os.path.join(P, "runs/coef.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4))
    sty = {(32, 1): ("#2a9d8f", "-", "width 32, QK-norm on"), (64, 1): ("#1f4e9c", "-", "width 64, QK-norm on"),
           (64, 0): ("#d1495b", "--", "width 64, QK-norm off")}
    for (d, qk), (col, ls_, lab) in sty.items():
        rows = sorted((x for x in out if x["d"] == d and x["qk_norm"] == qk and x["zloss"] > 0), key=lambda x: x["zloss"])
        if not rows:
            continue
        zs = [x["zloss"] for x in rows]
        axs[0].plot(zs, [x["best_loss_change"] for x in rows], ls_, marker="o", ms=3, color=col, label=lab)
        axs[1].plot(zs, [x["logz_mean"] for x in rows], ls_, marker="o", ms=3, color=col, label=lab)
    axs[0].axhspan(-0.02, 0.02, color="0.9", zorder=0)
    axs[0].axhline(0, color="0.5", lw=0.6)
    for a in axs:
        a.set_xscale("log"); a.set_xlabel("z-loss coefficient c")
    axs[0].set_ylabel("best loss change vs c = 0"); axs[0].set_title("(a) best loss over 5 learning rates", fontsize=8)
    axs[1].set_ylabel("mean log Z"); axs[1].set_title("(b) mean log Z over the same runs", fontsize=8)
    axs[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(P, "figs/fig4_coef.png"), dpi=200)


if __name__ == "__main__":
    main()
