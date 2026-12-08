"""Compare a rerun of grid.jsonl with each row's expected_val_loss.

    python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl [--tol 0.003]
"""
import argparse, json, sys

ap = argparse.ArgumentParser()
ap.add_argument("grid"); ap.add_argument("rerun"); ap.add_argument("--tol", type=float, default=0.003)
a = ap.parse_args()
grid = [json.loads(l) for l in open(a.grid) if l.strip()]
got = {}
for l in open(a.rerun):
    try:
        r = json.loads(l); got[r["tag"]] = r
    except (ValueError, KeyError):
        pass
bad = 0
for g in grid:
    r = got.get(g["tag"])
    exp = g.get("expected_val_loss")
    if r is None or r.get("val_loss") is None:
        print(f"MISSING {g['tag']}"); bad += 1; continue
    d = r["val_loss"] - exp
    ok = abs(d) <= a.tol
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {g['tag']:50s} expected {exp:.4f} got {r['val_loss']:.4f} ({d:+.4f}) {r.get('seconds', 0):.1f} s")
print(f"{len(grid) - bad}/{len(grid)} runs match within {a.tol}")
sys.exit(1 if bad else 0)
