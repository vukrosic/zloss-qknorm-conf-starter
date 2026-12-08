#!/bin/sh
# Main protocol: grid.jsonl (12 runs of about 3-7 s each on a laptop CPU): widths 32 and 64, z-loss and QK-norm on/off,
# learning rates 0.004-0.057; check_repro.py compares each final loss with the stored value (Figure 1 rows).
# Figures and tables from stored runs: python3 analysis/zloss_analysis.py && python3 analysis/baselines.py
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
