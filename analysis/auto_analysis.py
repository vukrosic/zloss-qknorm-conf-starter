#!/usr/bin/env python3
"""Standard analysis of one knob from run rows: best value per sweep, its trend with size and training length,
gain over the baseline setting, summary.json, three figures and the auto-filled parts of PAPER.md.

    python3 _tools/auto_analysis.py <pack>                 # reads <pack>/runs/spec.json
    python3 analysis/auto_analysis.py .                     # the same script, copied into a pack
    python3 analysis/auto_analysis.py . --write-grid 12     # also writes grid.jsonl (reproduce protocol)

runs/spec.json (written by make_starter.py, edit it):
  knob        flag the sweeps vary, e.g. "head_lr"
  value       python expression over the run's knobs giving the plotted value, e.g. "head_lr if head_lr else lr"
  label       axis words, e.g. "output-head learning rate"
  relative_to optional knob; best value is also reported divided by it (e.g. "lr")
  x_relative  true: plot value / relative_to on the x axis of Figure 1
  baseline    python expression over knobs plus `value`, true for the baseline arm, e.g. "abs(value - lr) < 1e-12"
  baseline_label  words for the baseline arm
  rows        run files relative to the pack (index rows or raw train.py rows)
  fix         {knob: [values]} keep only rows that match
  family_free knobs besides d/layers/heads allowed to differ inside the Figure 1 family (e.g. ["lr"])
  controls    knobs added to the trend fit as log regressors
  min_values  values per sweep (default 4)
  axis        optional setting the best value is studied against (e.g. "d", "batch"); default: parameters
  rules       optional {"group_free": [knobs that may differ inside a group besides axis, e.g. "lr", "steps"],
                        "group_invariant": "batch*steps" (expression equal inside a group, e.g. fixed tokens),
                        "anchor": {"batch": 16} (the sweep each rule starts from; nearest axis value if missing),
                        "holdout": {"batch": [128, 256]} (sweeps left out of the fitted rule),
                        "list": [{"name", "cite", "arxiv", "ref", "about", "predict"}]}
              predict is a python expression for the knob value: sweep settings (d, batch, lr, ...), A = best value of the
              anchor sweep, a_<knob> = anchor sweep settings, x / x0 = axis value of the sweep / of the anchor.
              Score = loss at the predicted value (linear in log value between swept points) minus the sweep's lowest loss;
              a prediction outside the swept range is scored at the edge and marked outside (a lower bound).
              A fitted power law in the axis (on non-held-out sweeps) is added as an extra row. Writes runs/rules.json,
              figs/fig2_rules.png and the PAPER.md block AUTO:rules.
  figure1     {"layout": "sweeps+best-vs-axis" (default when axis is set) | "sweeps+best-vs-params" | "custom",
               "group": index of the group drawn in panel (a) (default: the group with most axis values),
               "rules": names of rules drawn in panel (b) (default: all), "custom": true}
              Figure 1 is never overwritten when figure1.custom is true, layout is "custom", figs/fig1_main.custom exists,
              or figs/fig1_main.png was not written by this script (no "Generator: auto_analysis" PNG tag). Same for figs 2-3.

A sweep = rows equal in every knob except `knob`. Best value: lowest loss, refined by a parabola in log value
through it and its two neighbours; a best at the sweep edge is marked and left out of the fits.
Outputs: runs/summary.json, figs/fig1_main.png (7.0 x 2.8 in, full width, bottom of page 1),
figs/fig2_length.png, figs/fig3_gain.png, and PAPER.md blocks between <!-- AUTO:x --> and <!-- /AUTO:x -->.
"""
import argparse, json, math, os, re, sys
from collections import defaultdict

import numpy as np

NON_KNOBS = {"tag", "out", "save", "facts_dump", "device", "threads", "band_cache", "curve_points", "eval_every",
             "diag", "diag_every", "eval_chunks", "weight_stats", "sync_every", "compile", "ns_dtype", "seed", "init"}
SIZE = ("d", "layers", "heads")


def knobs_of(r):
    k = r.get("knobs") or r.get("config") or {}
    k = {a: b for a, b in k.items() if a not in NON_KNOBS}
    if "data" in k:
        k["data"] = os.path.basename(os.path.normpath(str(k["data"])))
    return k


def load_rows(pack, spec):
    rows, seen = [], set()
    for f in spec.get("rows", ["runs/index_rows.jsonl", "runs/new.jsonl"]):
        p = os.path.join(pack, f)
        if not os.path.exists(p):
            continue
        for l in open(p):
            if not l.strip():
                continue
            r = json.loads(l)
            k = knobs_of(r)
            if not k:
                continue
            loss = r.get("val_loss")
            if loss is not None and not math.isfinite(loss):
                loss = None
            key = json.dumps(k, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(k=k, loss=loss, params=r.get("params"), tokens=r.get("tokens") or k.get("steps", 0) * k.get("batch", 0) * k.get("seq", 0),
                             wall=r.get("wall_s", r.get("seconds")), src=r.get("src", f), diverged=r.get("diverged", loss is None)))
    # a knob missing from some rows (added to the testbed later) takes its most common value in the rows that have it,
    # which is the testbed default for every knob added after the older runs
    from collections import Counter
    flags = known_flags(pack)
    allk = {a for r in rows for a in r["k"] if not flags or a in flags}
    for a in allk:
        vals = [json.dumps(r["k"][a]) for r in rows if r["k"].get(a) is not None]
        if vals and len(vals) < len(rows) and not a.endswith("_lr") and a != spec["knob"]:
            fill = json.loads(Counter(vals).most_common(1)[0][0])
            for r in rows:
                if r["k"].get(a) is None:
                    r["k"][a] = fill
    fix = spec.get("fix") or {}
    def ok(k):
        return all(any(_eq(k.get(a), v) for v in (vs if isinstance(vs, list) else [vs])) for a, vs in fix.items())
    rows = [r for r in rows if ok(r["k"]) and (r["params"] or 0) <= 2e7]
    return profile_rows(rows, spec)


def profile_rows(rows, spec):
    """spec "profile": ["lr"] collapses rows that differ only in those knobs to the lowest-loss row, so each value of
    `knob` is compared at its own best lr. A point needs profile_min (default 3) values with its best inside the grid."""
    prof = spec.get("profile") or []
    if not prof:
        return rows
    need = spec.get("profile_min", 3)
    groups = defaultdict(list)
    for r in rows:
        groups[json.dumps({a: b for a, b in r["k"].items() if a not in prof}, sort_keys=True)].append(r)
    out, dropped = [], 0
    for g in groups.values():
        fin = [r for r in g if r["loss"] is not None]
        if len({json.dumps([r["k"].get(p) for p in prof]) for r in g}) < need or not fin:
            dropped += 1
            continue
        b = dict(min(fin, key=lambda r: r["loss"]))
        order = sorted({r["k"].get(prof[0]) for r in g if r["k"].get(prof[0]) is not None})
        bv = b["k"].get(prof[0])
        b["profile_edge"] = bool(order) and bv in (order[0], order[-1])
        b["profile_n"] = len(g)
        b["profile_new"] = sum(1 for r in g if ":" not in str(r["src"]))
        b["k"] = {a: v for a, v in b["k"].items() if a not in prof}
        b["best_" + prof[0]] = bv
        out.append(b)
    edge = sum(1 for r in out if r["profile_edge"])
    print(f"profile over {prof}: {len(rows)} rows -> {len(out)} points ({dropped} points with < {need} {prof[0]} values dropped, "
          f"{edge} with the best {prof[0]} at the grid edge)")
    return out


def _eq(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-9 * max(1, abs(a), abs(b))
    return str(a) == str(b)


def ev(expr, k, **extra):
    env = {a: b for a, b in k.items()}
    env.update(extra)
    try:
        return eval(expr, {"__builtins__": {"abs": abs, "min": min, "max": max, "float": float}, "math": math}, env)
    except Exception:
        return None


def best_of(vals):
    """vals: sorted [(value, loss)], loss None = diverged. Returns (best, edge, i)."""
    fin = [(v, l) for v, l in vals if l is not None]
    i = min(range(len(fin)), key=lambda j: fin[j][1])
    v = fin[i][0]
    if i == 0 or i == len(fin) - 1:
        # an edge best next to a diverged run is still an interior best in practice
        allv = [x for x, _ in vals]
        j = allv.index(v)
        if (i == len(fin) - 1 and j < len(vals) - 1) or (i == 0 and j > 0):
            return v, None, i
        return v, "low" if i == 0 else "high", i
    (x0, y0), (x1, y1), (x2, y2) = [(math.log(fin[j][0]), fin[j][1]) for j in (i - 1, i, i + 1)]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
    if a <= 0:
        return v, None, i
    xs = min(max(-b / (2 * a), x0), x2)
    return math.exp(xs), None, i


def ols(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    if n <= p:
        return None
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    s2 = res @ res / (n - p)
    cov = s2 * np.linalg.pinv(X.T @ X)
    r2 = 1 - (res @ res) / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return dict(coef=[round(float(b), 4) for b in beta], se=[round(float(math.sqrt(max(c, 0))), 4) for c in np.diag(cov)],
                r2=round(float(r2), 3), n=int(n))


def analyse(pack, spec):
    knob = spec["knob"]
    vexpr = spec.get("value", knob)
    rows = load_rows(pack, spec)
    sweeps = defaultdict(list)
    for r in rows:
        key = tuple(sorted((a, json.dumps(b)) for a, b in r["k"].items() if a != knob))
        sweeps[key].append(r)
    out = []
    minv = spec.get("min_values", 4)
    for key, rs in sweeps.items():
        byv = {}
        for r in rs:
            v = ev(vexpr, r["k"])
            if v is None or v <= 0:
                continue
            old = byv.get(v)
            if old is None or (r["loss"] is not None and (old["loss"] is None or r["loss"] < old["loss"])):
                byv[v] = r
        vals = sorted((v, r["loss"]) for v, r in byv.items())
        if len([1 for _, l in vals if l is not None]) < minv:
            continue
        best, edge, _ = best_of(vals)
        lmin = min(l for _, l in vals if l is not None)
        k0 = rs[0]["k"]
        base = [r["loss"] for v, r in byv.items() if ev(spec.get("baseline", "False"), r["k"], value=v) and r["loss"] is not None]
        bl = min(base) if base else None
        rel = spec.get("relative_to")
        p0 = next((r["params"] for r in rs if r["params"]), None)
        out.append(dict(key=dict((a, json.loads(b)) for a, b in key), params=p0, tokens=rs[0]["tokens"], best=best, edge=edge,
                        best_rel=(best / k0[rel]) if rel and k0.get(rel) else None, loss_min=lmin, loss_base=bl,
                        gain=(bl - lmin) if bl is not None else None, n_values=len(vals),
                        curve=[(v, l) for v, l in vals], walls=[r["wall"] for r in byv.values()]))
    return rows, out


def setting_knobs(sw):
    vals = defaultdict(set)
    for s in sw:
        for a, b in s["key"].items():
            vals[a].add(json.dumps(b))
    return {a: len(v) for a, v in vals.items() if len(v) > 1}


def fits(sw, spec):
    inter = [s for s in sw if s["edge"] is None and s["params"] and s["tokens"]]
    res = {}
    for name, field in (("best", "best"), ("best_rel", "best_rel")):
        pts = [s for s in inter if s.get(field)]
        if len(pts) < 3:
            continue
        y = [math.log10(s[field]) for s in pts]
        lp = [math.log10(s["params"]) for s in pts]
        lt = [math.log10(s["tokens"]) for s in pts]
        f = {"vs_params": ols([[1, a] for a in lp], y), "vs_tokens": ols([[1, b] for b in lt], y),
             "vs_params_and_tokens": ols([[1, a, b] for a, b in zip(lp, lt)], y)}
        ctrl = [c for c in spec.get("controls", []) if all(isinstance(s["key"].get(c), (int, float)) and s["key"].get(c) > 0 for s in pts)]
        if ctrl:
            f["with_controls"] = dict(controls=ctrl, fit=ols([[1, a, b] + [math.log10(s["key"][c]) for c in ctrl]
                                                               for a, b, s in zip(lp, lt, pts)], y))
        res[name] = f
    g = [s for s in sw if s["gain"] is not None and s["params"]]
    if len(g) >= 3:
        f = ols([[1, math.log10(s["params"])] for s in g], [s["gain"] for s in g])
        if f:
            f["gain_at_20M"] = round(f["coef"][0] + f["coef"][1] * math.log10(2e7), 4)
        res["gain_vs_params"] = f
        res["gain_vs_tokens"] = ols([[1, math.log10(s["tokens"])] for s in g if s["tokens"]], [s["gain"] for s in g if s["tokens"]])
    return res


def family(sw, spec):
    free = set(SIZE) | set(spec.get("family_free", []))
    fam = defaultdict(list)
    for s in sw:
        fam[tuple(sorted((a, json.dumps(b)) for a, b in s["key"].items() if a not in free))].append(s)
    if not fam:
        return []
    def score(item):
        ss = item[1]
        return (len({s["params"] for s in ss}), sum(s["edge"] is None for s in ss))
    return sorted(max(fam.items(), key=score)[1], key=lambda s: s["params"] or 0)


def fmt_p(p):
    return f"{p / 1e6:.1f}M" if p >= 1e6 else f"{p / 1e3:.0f}k"



GEN_TAG = {"Generator": "auto_analysis"}


def may_write(pack, spec, name):
    """False when figs/<name> is a custom figure: flagged in spec, marked with a .custom file, or not written by us."""
    figs = os.path.join(pack, "figs")
    f = os.path.join(figs, name)
    stem = os.path.splitext(name)[0]
    if name == "fig1_main.png":
        f1 = spec.get("figure1") or {}
        if f1.get("custom") or f1.get("layout") == "custom":
            return False
    if os.path.exists(os.path.join(figs, stem + ".custom")):
        return False
    if os.path.exists(f):
        try:
            from PIL import Image
            return Image.open(f).info.get("Generator") == "auto_analysis"
        except Exception:
            return False
    return True


def save(fig, pack, spec, name, skipped):
    import matplotlib.pyplot as plt
    if may_write(pack, spec, name):
        fig.savefig(os.path.join(pack, "figs", name), dpi=200, metadata=GEN_TAG)
    else:
        skipped.append(name)
    plt.close(fig)


def loss_at(curve, v):
    """curve: sorted [(value, loss)] with finite losses. Linear in log value; outside the range -> edge loss, flagged."""
    xs = [math.log(a) for a, _ in curve]; ys = [b for _, b in curve]; x = math.log(v)
    if x <= xs[0]:
        return ys[0], x < xs[0] - 1e-9
    if x >= xs[-1]:
        return ys[-1], x > xs[-1] + 1e-9
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i]), False


def axis_of(s, spec):
    ax = spec.get("axis")
    return s["params"] if not ax or ax == "params" else s["key"].get(ax)


def rule_groups(sw, spec):
    """Groups of sweeps equal in every setting except the axis and rules.group_free knobs (plus an equal invariant).
    One sweep per axis value (the one with the most values); groups with >= 3 axis values, largest first."""
    R = spec.get("rules") or {}
    ax = spec.get("axis") or "params"
    free = set(R.get("group_free", [])) | {ax} | ({"d", "layers", "heads"} if ax == "params" else set())
    inv = R.get("group_invariant")
    G = defaultdict(dict)
    for s in sw:
        x = axis_of(s, spec)
        if x is None:
            continue
        key = tuple(sorted((a, json.dumps(b)) for a, b in s["key"].items() if a not in free))
        if inv:
            iv = ev(inv, s["key"])
            key = key + (("__inv", json.dumps(round(iv, 9) if isinstance(iv, float) else iv)),)
        old = G[key].get(x)
        if old is None or s["n_values"] > old["n_values"]:
            G[key][x] = s
    out = [dict(key=dict((a, json.loads(b)) for a, b in k if a != "__inv"), sweeps=[v[x] for x in sorted(v)])
           for k, v in G.items() if len(v) >= 3]
    return sorted(out, key=lambda g: (-len(g["sweeps"]), -sum(s["edge"] is None for s in g["sweeps"])))


def score_rules(sw, spec):
    R = spec.get("rules") or {}
    if not R.get("list") and not R.get("fit", True):
        return None
    groups = rule_groups(sw, spec)
    if not groups:
        return None
    anchor = R.get("anchor") or {}
    hold = R.get("holdout") or {}
    def held(s):
        return any(any(_eq(s["key"].get(a), v) for v in vs) for a, vs in hold.items())
    # fitted power law in the axis: pooled slope with one intercept per group, on interior non-held-out sweeps
    X, Y, gid = [], [], []
    for gi, g in enumerate(groups):
        for s in g["sweeps"]:
            if s["edge"] is None and not held(s) and axis_of(s, spec):
                X.append(math.log(axis_of(s, spec))); Y.append(math.log(s["best"])); gid.append(gi)
    slope = None
    if len(X) >= 3 and len(set(X)) >= 2:
        xm = {i: np.mean([x for x, j in zip(X, gid) if j == i]) for i in set(gid)}
        ym = {i: np.mean([y for y, j in zip(Y, gid) if j == i]) for i in set(gid)}
        dx = np.array([x - xm[j] for x, j in zip(X, gid)]); dy = np.array([y - ym[j] for y, j in zip(Y, gid)])
        if (dx ** 2).sum() > 0:
            slope = float((dx * dy).sum() / (dx ** 2).sum())
            res = dy - slope * dx
            dof = max(len(X) - len(set(gid)) - 1, 1)
            slope_se = float(math.sqrt((res ** 2).sum() / dof / (dx ** 2).sum()))
    rules = list(R.get("list", []))
    if slope is not None and R.get("fit", True):
        rules.append(dict(name=f"fitted power law: best ∝ {spec.get('axis', 'parameters')}^{slope:.2f}", cite="this paper",
                          predict=f"A * (x / x0) ** {slope}", fitted=True))
    out = dict(axis=spec.get("axis") or "params", slope=slope, slope_se=slope_se if slope is not None else None,
               n_fit=len(X), groups=[], rules=[])
    for g in groups:
        xs = [axis_of(s, spec) for s in g["sweeps"]]
        if anchor:
            a_ax = list(anchor.values())[0]
            ai = min(range(len(xs)), key=lambda i: abs(math.log(xs[i]) - math.log(a_ax)))
        else:
            inter = [i for i, s in enumerate(g["sweeps"]) if s["edge"] is None]
            ai = (inter or list(range(len(xs))))[len(inter or xs) // 2]
        g["anchor"] = ai
        out["groups"].append(dict(key=g["key"], anchor_x=xs[ai], anchor_best=g["sweeps"][ai]["best"],
                                  sweeps=[dict(x=x, best=s["best"], edge=s["edge"], params=s["params"], tokens=s["tokens"],
                                               loss_min=s["loss_min"], held_out=held(s), key=s["key"],
                                               curve=[(v, l) for v, l in s["curve"] if l is not None])
                                          for x, s in zip(xs, g["sweeps"])]))
    for r in rules:
        per, flat = [], []
        for g, og in zip(groups, out["groups"]):
            a_s = g["sweeps"][g["anchor"]]
            env_a = {f"a_{k}": v for k, v in a_s["key"].items()}
            for s, os_ in zip(g["sweeps"], og["sweeps"]):
                p = ev(r["predict"], s["key"], A=a_s["best"], x=os_["x"], x0=og["anchor_x"], **env_a)
                if p is None or not (p > 0):
                    continue
                l, outside = loss_at(os_["curve"], p)
                e = dict(x=os_["x"], pred=p, regret=round(l - os_["loss_min"], 5), outside=outside, held_out=os_["held_out"],
                         log10_err=round(math.log10(p / os_["best"]), 4), anchor=s is a_s)
                per.append(e); flat.append(e)
        if not flat:
            continue
        uses_anchor = bool(re.search(r"\bA\b|\ba_|\bx0\b", r["predict"]))
        na = [e for e in flat if not (e["anchor"] and uses_anchor)]
        ho = [e for e in flat if e["held_out"]]
        byx = defaultdict(list)
        for e in flat:
            byx[e["x"]].append(e)
        out["rules"].append(dict({k: v for k, v in r.items()}, per_sweep=per,
                                 mean=round(float(np.mean([e["regret"] for e in na or flat])), 5),
                                 mean_heldout=round(float(np.mean([e["regret"] for e in ho])), 5) if ho else None,
                                 n_outside=sum(e["outside"] for e in flat),
                                 by_x={str(x): dict(regret=round(float(np.mean([e["regret"] for e in es])), 5),
                                                    outside=any(e["outside"] for e in es)) for x, es in sorted(byx.items())}))
    ordered = sorted(out["rules"], key=lambda r: r["mean"])
    out["best_rule"] = next((r["name"] for r in ordered if not r.get("fitted")), None)
    return out


def rules_figure(pack, spec, rj, skipped):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, a = plt.subplots(figsize=(3.4, 2.6))
    xs_all = sorted({float(x) for r in rj["rules"] for x in r["by_x"]})
    for i, r in enumerate(rj["rules"]):
        xs = sorted(float(x) for x in r["by_x"])
        ys = [max(r["by_x"][k]["regret"], 4e-4) for k in sorted(r["by_x"], key=float)]
        a.plot(xs, ys, "--" if r.get("fitted") else "-o", ms=3, lw=1.2, label=short_name(r, i))
    hold = [x for g in rj["groups"] for s in g["sweeps"] if s["held_out"] for x in [s["x"]]]
    if hold:
        a.axvspan(min(hold) / 1.15, max(hold) * 1.15, color="#dddddd", alpha=0.6, lw=0)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xticks(xs_all); a.set_xticklabels([f"{x:g}" for x in xs_all]); a.minorticks_off()
    a.set_xlabel(axis_label(spec)); a.set_ylabel("loss above the sweep's best")
    a.legend(fontsize=5.5, frameon=False, loc="best")
    fig.tight_layout()
    save(fig, pack, spec, "fig2_rules.png", skipped)


def short_name(r, i):
    n = r["name"]
    return (n if len(n) <= 34 else n[:32] + "…") + (f" ({r['cite']})" if r.get("cite") and r["cite"] != "this paper" and len(n) < 22 else "")


def axis_label(spec):
    return spec.get("axis_label") or {"d": "width", "batch": "batch size (sequences)", "layers": "layers", "steps": "steps",
                                      "params": "parameters", None: "parameters"}.get(spec.get("axis"), str(spec.get("axis")))


def figures(pack, spec, sw, fit, rj=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    figs = os.path.join(pack, "figs"); os.makedirs(figs, exist_ok=True)
    label = spec.get("label", spec["knob"])
    rel = spec.get("relative_to")
    use_rel = bool(spec.get("x_relative") and rel)
    yfield = "best_rel" if use_rel else "best"
    ylab = f"best {label} / {rel}" if use_rel else f"best {label}"
    fam = family(sw, spec)
    ps = [s["params"] for s in sw if s["params"]]
    norm = colors.LogNorm(vmin=min(ps), vmax=max(ps) * 1.5) if ps else None
    cmap = matplotlib.colormaps["viridis"]
    skipped = []
    layout = (spec.get("figure1") or {}).get("layout") or ("sweeps+best-vs-axis" if spec.get("axis") and rj else "sweeps+best-vs-params")
    if layout == "sweeps+best-vs-axis" and rj:
        figure1_axis(pack, spec, rj, skipped)
    if rj:
        rules_figure(pack, spec, rj, skipped)
    # Figure 1 (parameters layout)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    a = ax[0]
    for s in fam:
        div = s["key"].get(rel, 1) if use_rel else 1
        xs = [v / div for v, l in s["curve"] if l is not None]
        ys = [l - s["loss_min"] for v, l in s["curve"] if l is not None]
        a.plot(xs, ys, "-o", ms=3, lw=1.5, color=cmap(norm(s["params"])), label=fmt_p(s["params"]))
        bx = s[yfield] if s[yfield] else None
        if bx and s["edge"] is None:
            a.plot([bx], [0], "*", ms=9, color=cmap(norm(s["params"])), mec="black", mew=0.4, zorder=5)
    if spec.get("baseline_x") is not None:
        a.axvline(spec["baseline_x"], color="#888888", ls="--", lw=1)
    a.set_xscale("log"); a.set_ylim(-0.005, None)
    top = max([l - s["loss_min"] for s in fam for v, l in s["curve"] if l is not None] + [0.05])
    a.set_ylim(-0.003, min(top * 1.05, 0.25))
    a.set_xlabel(f"{label} / {rel}" if use_rel else label); a.set_ylabel("loss above the sweep's best")
    a.set_title("(a) one sweep per model size", fontsize=9, loc="left")
    a.legend(fontsize=7, frameon=False, title="parameters", title_fontsize=7, ncol=2)
    a = ax[1]
    inter = [s for s in sw if s["edge"] is None and s.get(yfield)]
    edge = [s for s in sw if s["edge"] is not None and s.get(yfield)]
    toks = [s["tokens"] for s in sw if s["tokens"]]
    tn = colors.LogNorm(vmin=min(toks), vmax=max(toks) * 1.5) if toks else None
    tcmap = matplotlib.colormaps["plasma"]
    a.scatter([s["params"] for s in inter], [s[yfield] for s in inter], s=14, c=[tcmap(tn(s["tokens"])) for s in inter], edgecolors="none")
    if edge:
        a.scatter([s["params"] for s in edge], [s[yfield] for s in edge], s=14, facecolors="none", edgecolors="#999999", lw=0.6, label="best at sweep edge")
    f = fit.get(yfield, {}).get("vs_params")
    if f and inter:
        xs = np.array([min(s["params"] for s in inter), max(s["params"] for s in inter)])
        a.plot(xs, 10 ** (f["coef"][0] + f["coef"][1] * np.log10(xs)), "-", color="black", lw=1.5,
               label=f"slope {f['coef'][1]:+.2f} ± {f['se'][1]:.2f}")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("parameters"); a.set_ylabel(ylab)
    a.set_title("(b) best value against model size", fontsize=9, loc="left")
    a.legend(fontsize=7, frameon=False)
    if tn:
        sm = cm.ScalarMappable(norm=tn, cmap=tcmap); sm.set_array([])
        cb = fig.colorbar(sm, ax=a, pad=0.02); cb.set_label("training tokens", fontsize=7); cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    if layout == "sweeps+best-vs-params":
        save(fig, pack, spec, "fig1_main.png", skipped)
    else:
        plt.close(fig)
    # Figure 2: best value vs training tokens, coloured by size
    fig, a = plt.subplots(figsize=(3.4, 2.6))
    a.scatter([s["tokens"] for s in inter], [s[yfield] for s in inter], s=14, c=[cmap(norm(s["params"])) for s in inter], edgecolors="none")
    f = fit.get(yfield, {}).get("vs_tokens")
    if f and inter:
        xs = np.array([min(s["tokens"] for s in inter), max(s["tokens"] for s in inter)])
        a.plot(xs, 10 ** (f["coef"][0] + f["coef"][1] * np.log10(xs)), "-", color="black", lw=1.2, label=f"slope {f['coef'][1]:+.2f} ± {f['se'][1]:.2f}")
        a.legend(fontsize=7, frameon=False)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("training tokens"); a.set_ylabel(ylab)
    if inter:
        fig.tight_layout(); save(fig, pack, spec, "fig2_length.png", skipped)
    else:
        plt.close(fig); print("fig2_length.png skipped: no sweep with an interior best")
    # Figure 3: gain over the baseline arm vs size
    g = [s for s in sw if s["gain"] is not None]
    if g:
        fig, a = plt.subplots(figsize=(3.4, 2.6))
        a.scatter([s["params"] for s in g], [s["gain"] for s in g], s=14, c=[tcmap(tn(s["tokens"])) for s in g], edgecolors="none")
        f = fit.get("gain_vs_params")
        if f:
            xs = np.array([min(s["params"] for s in g), 2e7])
            a.plot(xs, f["coef"][0] + f["coef"][1] * np.log10(xs), "--", color="black", lw=1.2, label=f"{f['coef'][1]:+.4f} per 10x parameters")
            a.legend(fontsize=7, frameon=False)
        a.axhline(0, color="#888888", lw=0.8)
        a.set_xscale("log"); a.set_xlabel("parameters"); a.set_ylabel(f"loss gain over {spec.get('baseline_label', 'baseline')}")
        fig.tight_layout(); save(fig, pack, spec, "fig3_gain.png", skipped)
    if skipped:
        print(f"kept custom figures (not overwritten): {', '.join(skipped)}")
    return skipped


def figure1_axis(pack, spec, rj, skipped):
    """(a) the sweeps of one group, one curve per axis value; (b) best value against the axis for every group,
    with the rule predictions of the group drawn in (a)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f1 = spec.get("figure1") or {}
    G = rj["groups"]
    g = G[min(f1.get("group", 0), len(G) - 1)]
    label = spec.get("label", spec["knob"])
    cmap = matplotlib.colormaps["viridis"]
    xs = [s["x"] for s in g["sweeps"]]
    col = {x: cmap(i / max(len(xs) - 1, 1) * 0.9) for i, x in enumerate(xs)}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    a = ax[0]
    top = 0.02
    for s in g["sweeps"]:
        c = s["curve"]
        ys = [l - s["loss_min"] for _, l in c]
        top = max(top, max(ys))
        a.plot([v for v, _ in c], ys, "-o", ms=2.5, lw=1.3, color=col[s["x"]], label=f"{s['x']:g}")
        if s["edge"] is None:
            a.plot([s["best"]], [0], "*", ms=8, color=col[s["x"]], mec="black", mew=0.4, zorder=5)
    a.set_xscale("log"); a.set_ylim(-0.003, min(top * 1.05, f1.get("ymax", 0.12)))
    kv = sorted({v for s in g["sweeps"] for v, _ in s["curve"]})
    if kv and all(float(v).is_integer() for v in kv) and len(kv) <= 10:
        a.set_xticks(kv); a.set_xticklabels([f"{v:g}" for v in kv]); a.minorticks_off()
    a.set_xlabel(label); a.set_ylabel("loss above the sweep's best")
    a.set_title(f"(a) one sweep per {axis_label(spec).split(' (')[0]}", fontsize=9, loc="left")
    a.legend(fontsize=6.5, frameon=False, title=axis_label(spec), title_fontsize=6.5, ncol=2)
    a = ax[1]
    mk = "osD^v<>p"
    for gi, gg in enumerate(G[:6]):
        ok = [s for s in gg["sweeps"] if s["edge"] is None]
        ed = [s for s in gg["sweeps"] if s["edge"] is not None]
        lab = ", ".join(f"{k} {v}" for k, v in gg["key"].items() if k in ("d", "steps", "batch") and k != rj["axis"])
        a.plot([s["x"] for s in ok], [s["best"] for s in ok], mk[gi % len(mk)], ms=4.5 if gi == 0 else 3.5,
               color="#1f5fa8" if gi == 0 else "#888888", label=("measured best" + (f" ({lab})" if lab else "")) if gi < 3 else None)
        if ed:
            a.plot([s["x"] for s in ed], [s["best"] for s in ed], mk[gi % len(mk)], ms=3.5, mfc="white", mec="#999999")
    want = f1.get("rules")
    i0 = G.index(g)
    styles = ["--", ":", "-.", (0, (5, 1)), (0, (1, 1)), (0, (3, 1, 1, 1))]
    k = 0
    for r in rj["rules"]:
        if want and r["name"] not in want:
            continue
        pts = sorted((e["x"], e["pred"]) for e in r["per_sweep"]
                     if any(abs(e["x"] - s["x"]) < 1e-12 for s in g["sweeps"]))
        per_g = len(g["sweeps"])
        pts = pts[:per_g] if i0 == 0 else pts
        if len(pts) >= 2:
            a.plot([p for p, _ in pts], [q for _, q in pts], ls=styles[k % len(styles)], lw=1.1,
                   color="black" if r.get("fitted") else None, label=short_name(r, k))
            k += 1
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xticks(xs); a.set_xticklabels([f"{x:g}" for x in xs]); a.minorticks_off()
    a.set_xlabel(axis_label(spec)); a.set_ylabel(f"best {label}")
    a.set_title(f"(b) best value against {axis_label(spec).split(' (')[0]}", fontsize=9, loc="left")
    if kv and all(float(v).is_integer() for v in kv):
        lo, hi = a.get_ylim()
        yt = [v for v in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128) if lo <= v <= hi]
        a.set_yticks(yt); a.set_yticklabels([f"{v:g}" for v in yt]); a.minorticks_off()
    if f1.get("legend_out"):
        a.legend(fontsize=5.6, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    else:
        a.legend(fontsize=5.6, frameon=False, loc="best")
    fig.tight_layout()
    save(fig, pack, spec, "fig1_main.png", skipped)


def fill_paper(pack, spec, summ):
    p = os.path.join(pack, "PAPER.md")
    if not os.path.exists(p):
        return
    md = open(p).read()
    label = spec.get("label", spec["knob"])
    s = summ
    rng = lambda xs: (f"{min(xs):,}-{max(xs):,}" if min(xs) != max(xs) else f"{min(xs):,}") if xs else "n/a"
    setup = (f"**Runs.** {s['n_rows']:,} runs, of which {s['n_rows_new']} are new for this paper; the rest come from earlier "
             f"small-scale studies on the same model, code and data. They form {s['n_sweeps']} sweeps of the {label} "
             f"(each with at least {spec.get('min_values', 4)} values and every other setting equal); {s['n_interior']} {'has its' if s['n_interior'] == 1 else 'have their'} best "
             f"value inside the swept range. Models have {fmt_p(s['params_range'][0])}-{fmt_p(s['params_range'][1])} parameters "
             f"(widths {rng(s['widths'])}, {rng(s['layers'])} layers) and train on " + (f"{s['tokens_range'][0] / 1e6:.2f}M-{s['tokens_range'][1] / 1e6:.2f}M" if s['tokens_range'][0] != s['tokens_range'][1] else f"{s['tokens_range'][0] / 1e6:.2f}M") + " tokens. "
             f"**Best value.** For each sweep we take the value with the lowest validation loss and refine it with a parabola in "
             f"log value through its two neighbours.")
    rows = ["| Parameters | Width | Layers | Sweeps | Median best | Median gain over " + spec.get("baseline_label", "baseline") + " |", "|---|---|---|---|---|---|"]
    for t in s["by_size"]:
        rows.append(f"| {t['params']:,} | {t['d']} | {t['layers']} | {t['n']} | {t['median_best']:.3g} | " +
                    (f"{t['median_gain']:.4f}" if t['median_gain'] is not None else "n/a") + " |")
    rows.append("")
    rows.append(f"**Table 1.** Sweeps of the {label} by model size: median best value and median loss gain over "
                f"{spec.get('baseline_label', 'the baseline')} (n/a: no run of the baseline setting in that size's sweeps).")
    g = s["fits"].get("gain_vs_params")
    lim = (f"The gain over {spec.get('baseline_label', 'the baseline')} changes by {g['coef'][1]:+.4f} loss per 10x parameters "
           f"(fit over {g['n']} sweeps, {fmt_p(s['params_range'][0])}-{fmt_p(s['params_range'][1])} parameters); the line gives "
           f"{g['gain_at_20M']:+.4f} at 20M parameters. No run above 20M parameters and no GPU check.") if g else \
          "No run above 20M parameters and no GPU check."
    for name, txt in (("setup", setup), ("table", "\n".join(rows)), ("limits", lim)):
        md = re.sub(rf"(<!-- AUTO:{name} -->\n).*?(<!-- /AUTO:{name} -->)", lambda m: m.group(1) + txt + "\n" + m.group(2), md, flags=re.S)
    open(p, "w").write(md)


def known_flags(pack):
    t = os.path.join(pack, "testbed", "train.py")
    return set(re.findall(r'add_argument\("--([a-z_0-9]+)"', open(t).read())) if os.path.exists(t) else set()


def write_grid(pack, spec, sw, n, rj=None):
    flags = known_flags(pack)
    fam = [dict(key=s["key"]) for s in rj["groups"][0]["sweeps"]] if rj else family(sw, spec)
    rows = load_rows(pack, spec)
    knob, out = spec["knob"], []
    keys = {json.dumps(sorted(s["key"].items()), sort_keys=True) for s in fam}
    for r in rows:
        k = {a: b for a, b in r["k"].items()}
        key = json.dumps(sorted((a, b) for a, b in k.items() if a != knob), sort_keys=True)
        if key not in keys or r["loss"] is None or (r["wall"] or 0) > 10 or (flags and not set(k) <= flags | {"data"}):
            continue
        for pk in spec.get("profile") or []:
            if r.get("best_" + pk) is not None:
                k[pk] = r["best_" + pk]
        tag = f"d{k.get('d')}L{k.get('layers')}_s{k.get('steps')}_{knob}{k.get(knob)}"
        out.append(dict(tag=tag, args=k, expected_val_loss=r["loss"], src=r["src"], wall_s=r["wall"]))
    # spread over the sweeps: each sweep's lowest-loss runs first, round robin, so every curve of Figure 1 is checked
    bys = defaultdict(list)
    prof = set(spec.get("profile") or [])
    for o in out:
        bys[json.dumps(sorted((a, b) for a, b in o["args"].items() if a != knob and a not in prof), sort_keys=True)].append(o)
    for v in bys.values():
        v.sort(key=lambda o: o["expected_val_loss"])
    out = [v[i] for i in range(max([len(v) for v in bys.values()] + [0])) for v in bys.values() if i < len(v)][:n]
    with open(os.path.join(pack, "grid.jsonl"), "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(f"grid.jsonl: {len(out)} rows (Figure 1 sweeps, each run <= 10 s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack"); ap.add_argument("--write-grid", type=int, default=0)
    a = ap.parse_args()
    pack = os.path.abspath(a.pack)
    spec = json.load(open(os.path.join(pack, "runs", "spec.json")))
    rows, sw = analyse(pack, spec)
    if not sw:
        sys.exit("no sweep with enough values; check runs/spec.json rows and fix")
    fit = fits(sw, spec)
    # index rows carry file:line, fresh train.py rows do not; a profiled point stands for all the runs behind it
    in_sw = {id(r) for r in rows if any(r["k"].get(spec["knob"]) is not None and all(_eq(r["k"].get(a), v) for a, v in x["key"].items()) for x in sw)}
    new = sum(r.get("profile_new", ":" not in str(r["src"])) for r in rows if id(r) in in_sw)
    n_runs = sum(r.get("profile_n", 1) for r in rows if id(r) in in_sw)
    bys = defaultdict(list)
    for s in sw:
        bys[(s["params"], s["key"].get("d"), s["key"].get("layers"))].append(s)
    yf = "best_rel" if spec.get("x_relative") and spec.get("relative_to") else "best"
    by_size = []
    for (p, d, L), ss in sorted(bys.items(), key=lambda x: x[0][0] or 0):
        ins = [s[yf] for s in ss if s["edge"] is None and s.get(yf)]
        gs = [s["gain"] for s in ss if s["gain"] is not None]
        if ins:
            by_size.append(dict(params=p, d=d, layers=L, n=len(ss), median_best=float(np.median(ins)),
                                median_gain=float(np.median(gs)) if gs else None))
    summ = dict(knob=spec["knob"], value=spec.get("value", spec["knob"]), n_rows=n_runs, n_rows_new=new,
                n_sweeps=len(sw), n_interior=sum(s["edge"] is None for s in sw), n_edge=sum(s["edge"] is not None for s in sw),
                params_range=[min(s["params"] for s in sw if s["params"]), max(s["params"] for s in sw if s["params"])],
                tokens_range=[min(s["tokens"] for s in sw), max(s["tokens"] for s in sw)],
                widths=sorted({s["key"].get("d") for s in sw if s["key"].get("d")}),
                layers=sorted({s["key"].get("layers") for s in sw if s["key"].get("layers")}),
                setting_knobs=setting_knobs(sw), fits=fit, by_size=by_size,
                gain=dict(n=sum(s["gain"] is not None for s in sw),
                          mean=float(np.mean([s["gain"] for s in sw if s["gain"] is not None])) if any(s["gain"] is not None for s in sw) else None,
                          median=float(np.median([s["gain"] for s in sw if s["gain"] is not None])) if any(s["gain"] is not None for s in sw) else None),
                figure1_family=[dict(params=s["params"], key=s["key"], best=s["best"], best_rel=s["best_rel"], edge=s["edge"]) for s in family(sw, spec)],
                sweeps=[{k: v for k, v in s.items() if k not in ("curve", "walls")} for s in sw])
    rj = score_rules(sw, spec)
    if rj:
        json.dump(rj, open(os.path.join(pack, "runs", "rules.json"), "w"), indent=1, default=float)
        summ["rules"] = dict(axis=rj["axis"], slope=rj["slope"], slope_se=rj["slope_se"], best_rule=rj["best_rule"],
                             n_groups=len(rj["groups"]),
                             scores=[dict(name=r["name"], mean=r["mean"], mean_heldout=r["mean_heldout"], n_outside=r["n_outside"])
                                     for r in rj["rules"]])
    json.dump(summ, open(os.path.join(pack, "runs", "summary.json"), "w"), indent=1, default=float)
    figures(pack, spec, sw, fit, rj)
    fill_paper(pack, spec, summ)
    if a.write_grid:
        write_grid(pack, spec, sw, a.write_grid, rj)
    f = fit.get(yf, {})
    print(f"{len(rows)} rows, {len(sw)} sweeps ({summ['n_interior']} interior), params {summ['params_range']}, tokens {summ['tokens_range']}")
    for name in ("vs_params", "vs_tokens", "vs_params_and_tokens"):
        if f.get(name):
            print(f"  log10 {yf} {name}: coef {f[name]['coef']} se {f[name]['se']} r2 {f[name]['r2']} n {f[name]['n']}")
    if f.get("with_controls"):
        print(f"  with controls {f['with_controls']['controls']}: {f['with_controls']['fit']}")
    if fit.get("gain_vs_params"):
        print(f"  gain vs log10 params: {fit['gain_vs_params']}")
    print(f"  setting knobs varying across sweeps: {summ['setting_knobs']}")
    if rj:
        print(f"  rules over {rj['axis']} ({len(rj['groups'])} groups, fitted slope {rj['slope']}):")
        for r in sorted(rj["rules"], key=lambda r: r["mean"]):
            print(f"    {r['mean']:.4f} mean regret, held-out {r['mean_heldout']}, {r['n_outside']} outside  {r['name']}")
    print("wrote runs/summary.json" + (", runs/rules.json" if rj else "") + " and figures in figs/")


if __name__ == "__main__":
    main()
