#!/usr/bin/env python3
"""z-loss on and off, QK-norm on and off: learning-rate sweeps at 5 widths, 200 steps.

    python3 analysis/zloss_analysis.py [pack]        # writes runs/summary.json, figs/fig1_main.png, figs/fig2_edge.png
    python3 analysis/zloss_analysis.py . --write-grid 12   # also writes grid.jsonl (reproduce protocol)

Reads runs/reused.jsonl (rows copied from the max-stable-lr study) and runs/new.jsonl (new runs, if any).
For each arm (width d, qk_norm, zloss) it finds:
  best loss and best lr: lowest loss, refined by a parabola in log lr through it and its neighbours;
  edge lr: largest lr whose loss is within 0.10 of the arm's best (linear in log lr between points);
  mean logZ at the best lr (logZ = log sum exp of the output logits, what z-loss pushes to 0).
Arms are compared only on the learning rates both ran.
"""
import json, math, os, sys
from collections import defaultdict

import numpy as np

P = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EDGE = 0.10


def load():
    rows = []
    for f in ("runs/reused.jsonl", "runs/new.jsonl"):
        p = os.path.join(P, f)
        if os.path.exists(p):
            for l in open(p):
                if l.strip():
                    r = json.loads(l); r["_file"] = f; rows.append(r)
    return rows


def arms_of(rows):
    arms = defaultdict(dict)
    for r in rows:
        c = r["config"]
        if c["steps"] != 200 or c["layers"] != 2 or c.get("muon_scale") not in (None, "max"):
            continue
        arms[(c["d"], c["qk_norm"], float(c["zloss"]))][c["lr"]] = r
    return arms


def best_of(pts):
    """pts: sorted list of (lr, loss). Parabola in log lr through the minimum and its neighbours."""
    lrs = np.array([p[0] for p in pts]); ls = np.array([p[1] for p in pts])
    i = int(np.argmin(ls))
    if 0 < i < len(pts) - 1:
        x = np.log(lrs[i - 1:i + 2]); y = ls[i - 1:i + 2]
        a, b, c = np.polyfit(x, y, 2)
        if a > 0:
            xv = -b / (2 * a)
            if x[0] <= xv <= x[2]:
                return float(np.exp(xv)), float(c - b * b / (4 * a)), False
    return float(lrs[i]), float(ls[i]), i in (0, len(pts) - 1)


def edge_of(pts, best):
    """Largest lr with loss <= best + EDGE, interpolated in log lr past the last such point."""
    last = None
    for j, (lr, l) in enumerate(pts):
        if l <= best + EDGE:
            last = j
    if last is None or last == len(pts) - 1:
        return None if last is None else pts[last][0]
    (l0, y0), (l1, y1) = pts[last], pts[last + 1]
    t = (best + EDGE - y0) / (y1 - y0)
    return float(math.exp(math.log(l0) + t * (math.log(l1) - math.log(l0))))


def main():
    rows = load()
    arms = arms_of(rows)
    out = {"edge_margin": EDGE, "arms": [], "pairs": []}
    for (d, qk, z), m in sorted(arms.items()):
        pts = sorted((lr, r["val_loss"]) for lr, r in m.items())
        blr, bl, at_edge = best_of(pts)
        near = min(m.items(), key=lambda kv: abs(math.log(kv[0] / blr)))[1]
        out["arms"].append({"d": d, "qk_norm": qk, "zloss": z, "n": len(pts), "params": near["params"],
                            "best_lr": blr, "best_loss": bl, "best_at_grid_edge": at_edge,
                            "edge_lr": edge_of(pts, bl),
                            "logz_at_best": near.get("diag", {}).get("logz_mean"),
                            "points": pts})
    A = {(a["d"], a["qk_norm"], a["zloss"]): a for a in out["arms"]}
    for (d, qk, z), a in sorted(A.items()):
        if z == 0.0:
            continue
        b = A.get((d, qk, 0.0))
        if not b:
            continue
        common = sorted(set(arms[(d, qk, z)]) & set(arms[(d, qk, 0.0)]))
        diffs = [arms[(d, qk, z)][lr]["val_loss"] - arms[(d, qk, 0.0)][lr]["val_loss"] for lr in common]
        # restrict both arms to the shared learning rates for a like-for-like best
        pz = [(lr, arms[(d, qk, z)][lr]["val_loss"]) for lr in common]
        p0 = [(lr, arms[(d, qk, 0.0)][lr]["val_loss"]) for lr in common]
        bz, b0 = best_of(pz), best_of(p0)
        good = [abs(x) for lr, x in zip(common, diffs) if arms[(d, qk, 0.0)][lr]["val_loss"] <= b0[1] + EDGE]
        lz = [arms[(d, qk, z)][lr].get("diag", {}).get("logz_mean", 0) - arms[(d, qk, 0.0)][lr].get("diag", {}).get("logz_mean", 0)
              for lr in common]
        out["pairs"].append({"d": d, "qk_norm": qk, "zloss": z, "params": a["params"], "n_common": len(common),
                             "best_loss_gap": bz[1] - b0[1], "best_lr_ratio": bz[0] / b0[0],
                             "best_lr_z": bz[0], "best_lr_0": b0[0], "best_loss_z": bz[1], "best_loss_0": b0[1],
                             "edge_lr_ratio": (edge_of(pz, bz[1]) or float("nan")) / (edge_of(p0, b0[1]) or float("nan")),
                             "max_abs_gap_near_best": max(good) if good else None,
                             "max_abs_gap_any_lr": max(abs(x) for x in diffs),
                             "mean_logz_change": float(np.mean(lz))})
    pr = out["pairs"]
    p4 = [p for p in pr if p["zloss"] == 1e-4]
    out["headline"] = {
        "n_rows": sum(a["n"] for a in out["arms"]),
        "max_abs_best_loss_gap_1e-4": max(abs(p["best_loss_gap"]) for p in p4),
        "best_lr_ratio_range_1e-4": [min(p["best_lr_ratio"] for p in p4), max(p["best_lr_ratio"] for p in p4)],
        "edge_lr_ratio_range_1e-4": [min(p["edge_lr_ratio"] for p in p4), max(p["edge_lr_ratio"] for p in p4)],
        "max_abs_gap_near_best_1e-4": max(p["max_abs_gap_near_best"] for p in p4),
    }
    qk = {}
    for d in sorted({a["d"] for a in out["arms"]}):
        if (d, 0, 0.0) in arms and (d, 1, 0.0) in arms:
            com = sorted(set(arms[(d, 0, 0.0)]) & set(arms[(d, 1, 0.0)]))
            b1 = best_of([(lr, arms[(d, 1, 0.0)][lr]["val_loss"]) for lr in com])
            b0 = best_of([(lr, arms[(d, 0, 0.0)][lr]["val_loss"]) for lr in com])
            qk[d] = {"params": A[(d, 1, 0.0)]["params"], "off_minus_on": b0[1] - b1[1]}
    out["headline"]["qk_effect_best_loss"] = qk
    json.dump(out, open(os.path.join(P, "runs/summary.json"), "w"), indent=1)
    for p in pr:
        print(f"d={p['d']:4d} qk={p['qk_norm']} z={p['zloss']:g}: best gap {p['best_loss_gap']:+.4f}  best lr x{p['best_lr_ratio']:.2f}"
              f"  edge lr x{p['edge_lr_ratio']:.2f}  |gap| near best <= {p['max_abs_gap_near_best']:.4f}  any lr {p['max_abs_gap_any_lr']:.3f}"
              f"  dlogZ {p['mean_logz_change']:+.3f}  ({p['n_common']} lrs)")
    print(json.dumps(out["headline"], indent=1))
    figures(out, A)
    if "--write-grid" in sys.argv:
        write_grid(rows, int(sys.argv[sys.argv.index("--write-grid") + 1]))


def figures(out, A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    widths = sorted({a["d"] for a in out["arms"]})
    zs = sorted({a["zloss"] for a in out["arms"] if a["zloss"] > 0})
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6))
    # (a) sweeps at width 128, QK-norm on
    d0 = 128
    for z, col, ls_, lab in [(0.0, "#1f4e9c", "-", "no z-loss"), (1e-4, "#d1495b", "--", "z-loss $10^{-4}$")] + \
            [(z, c, ":", f"z-loss {z:g}") for z, c in zip([z for z in zs if z != 1e-4], ["#2a9d8f", "#e9a03b", "#6a4c93"])]:
        a = A.get((d0, 1, z))
        if not a:
            continue
        x, y = zip(*a["points"])
        ax[0].plot(x, y, ls_, marker="o", ms=3, color=col, label=lab, lw=1.3)
    ax[0].set_xscale("log"); ax[0].set_ylim(4.55, 5.3)
    ax[0].set_xlabel("learning rate"); ax[0].set_ylabel("final validation loss")
    ax[0].set_title(f"(a) width {d0}, QK-norm on", fontsize=8); ax[0].legend(frameon=False, fontsize=7)
    # (b) best-loss gap vs parameters
    for qk, mk, col in [(1, "o", "#1f4e9c"), (0, "s", "#d1495b")]:
        ps = sorted([p for p in out["pairs"] if p["qk_norm"] == qk and p["zloss"] == 1e-4], key=lambda p: p["params"])
        ax[1].plot([p["params"] for p in ps], [p["best_loss_gap"] for p in ps], mk + "-", color=col, ms=4,
                   label="QK-norm " + ("on" if qk else "off"))
    q = sorted((v["params"], v["off_minus_on"]) for v in out["headline"]["qk_effect_best_loss"].values())
    ax[1].plot(*zip(*q), "^:", color="0.35", ms=4, label="yardstick: QK-norm off minus on")
    ax[1].axhspan(-0.02, 0.02, color="0.92", zorder=0, label="run-to-run noise (0.02)")
    ax[1].axhline(0, color="0.5", lw=0.6)
    ax[1].set_xscale("log"); ax[1].set_ylim(-0.03, 0.085)
    ax[1].set_xlabel("parameters"); ax[1].set_ylabel("change in best loss")
    ax[1].set_title("(b) z-loss $10^{-4}$ on minus off", fontsize=8); ax[1].legend(frameon=False, fontsize=6, loc="upper left")
    # (c) best lr per arm vs parameters
    for qk, col in [(1, "#1f4e9c"), (0, "#d1495b")]:
        ps = sorted([p for p in out["pairs"] if p["qk_norm"] == qk and p["zloss"] == 1e-4], key=lambda p: p["params"])
        for z, mk, fill in [(0.0, "o", True), (1e-4, "x", False)]:
            ax[2].plot([p["params"] for p in ps], [p["best_lr_0" if z == 0 else "best_lr_z"] for p in ps], ("-" if z == 0 else "--"), marker=mk, color=col,
                       ms=4 if fill else 6, mfc=col if fill else "none",
                       label=f"QK-norm {'on' if qk else 'off'}, " + ("no z-loss" if z == 0 else "z-loss $10^{-4}$"))
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xlabel("parameters"); ax[2].set_ylabel("best learning rate")
    ax[2].set_title("(c) best learning rate", fontsize=8); ax[2].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(P, "figs/fig1_main.png"), dpi=200)
    # Figure 2: edge lr ratio and logZ change
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for qk, mk, col in [(1, "o", "#1f4e9c"), (0, "s", "#d1495b")]:
        ps = sorted([p for p in out["pairs"] if p["qk_norm"] == qk and p["zloss"] == 1e-4], key=lambda p: p["params"])
        ax[0].plot([p["params"] for p in ps], [p["edge_lr_ratio"] for p in ps], mk + "-", color=col, ms=4,
                   label="QK-norm " + ("on" if qk else "off"))
        ax[1].plot([p["params"] for p in ps], [p["mean_logz_change"] for p in ps], mk + "-", color=col, ms=4,
                   label="QK-norm " + ("on" if qk else "off"))
    ax[0].axhline(1, color="0.5", lw=0.6); ax[0].set_xscale("log"); ax[0].set_ylim(0.5, 1.5)
    ax[0].set_xlabel("parameters"); ax[0].set_ylabel("edge learning rate,\nwith / without z-loss")
    ax[0].set_title("(a) largest learning rate within 0.10 of best", fontsize=8); ax[0].legend(frameon=False, fontsize=7)
    ax[1].axhline(0, color="0.5", lw=0.6); ax[1].set_xscale("log")
    ax[1].set_xlabel("parameters"); ax[1].set_ylabel("change in mean logZ")
    ax[1].set_title("(b) z-loss lowers logZ by under 0.1 (logZ is about 7.7)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(P, "figs/fig2_edge.png"), dpi=200)


def write_grid(rows, n):
    """Pick n runs of the main sweeps that took 10 s or less, spread over arms, for reproduce.sh."""
    keep = [r for r in rows if r.get("seconds", 99) <= 10 and r["config"]["steps"] == 200 and r["config"]["layers"] == 2
            and r["config"]["d"] in (32, 64) and 0.003 <= r["config"]["lr"] <= 0.06 and r["_file"] == "runs/reused.jsonl"]
    keep.sort(key=lambda r: (r["config"]["d"], r["config"]["qk_norm"], r["config"]["zloss"], r["config"]["lr"]))
    step = max(1, len(keep) // n)
    pick = keep[::step][:n]
    with open(os.path.join(P, "grid.jsonl"), "w") as f:
        for r in pick:
            c = r["config"]
            args = {k: c[k] for k in ("d", "layers", "heads", "ff_mult", "qk_norm", "zloss", "seq", "batch", "steps", "lr",
                                      "wd", "sched", "warmup", "decay", "eval_tokens")}
            args["data"] = "fineweb_v1024"
            f.write(json.dumps({"tag": r["tag"], "args": args, "expected_val_loss": r["val_loss"]}) + "\n")
    print("grid.jsonl:", len(pick), "rows")


if __name__ == "__main__":
    main()
