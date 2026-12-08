# Open questions

Each can start the same day on a laptop CPU. Base command (width 64, QK-norm on, 200 steps):

```bash
B="python3 testbed/train.py --data data/fineweb_v1024 --layers 2 --seq 128 --batch 8 --steps 200 --sched cos --warmup 0.05 --diag 1 --out runs/new.jsonl"
```

1. **Longer runs with z-loss.** The 2,000-step sweeps have no z-loss arm. Run `$B --d 64 --heads 1 --qk_norm 1 --steps 2000 --zloss 1e-4 --lr <lr> --tag L2k_z` at the 5 learning rates of `msl_d64_qk1_z0_T2000` in `runs/reused_fixes.jsonl`. Changes the claim if the best loss moves by more than 0.01 or the edge lr by more than x1.2.
2. **Where does log Z start to drift?** Max log Z grows from 11-13 to 15-17.5 between 200 and 2,000 steps (Section 3.3). Run 10,000-20,000 steps at width 64 without z-loss and log `logz_mean` every 1,000 steps. Changes the claim if mean log Z rises above 9 within the run.
3. **Weight decay.** All runs use `--wd 0`. Repeat the width-64 and width-128 sweeps with `--wd 0.1`, z-loss on and off. Changes the claim if z-loss then moves the best loss by more than 0.01. Note: `--wd` only decays the Muon matrices; decay on the output head needs a code change.
4. **Larger vocabulary.** log Z starts near log V, so an 8,192-token vocabulary (log V = 9.0 instead of 6.9) makes the z-loss penalty 1.7 times larger and its gradient 1.3 times larger. Build `--vocab 8192` data and rerun the width-128 sweeps. Changes the claim if z-loss moves the best loss by more than 0.01.
5. **Adam-style updates on the block matrices.** Wortsman et al. (2023) saw output logit divergence with Adam-style updates. Replace Muon on the block matrices with Adam (code change in `testbed/train.py`) and rerun the width-128 sweeps, z-loss on and off. Expected: z-loss widens the stable range there; if it does not, the Muon explanation is wrong.
6. **Output logit soft-capping** (Gemma 2, arXiv:2408.00118). Add `logits = cap * tanh(logits / cap)` with cap = 30 in the model head, then score it with `analysis/baselines.py` like the other fixes.
7. **Output embedding centering** (Stollenwerk et al. 2026, arXiv:2601.02031). Subtract the mean output embedding after each step; score it as a sixth row of Table 1.
8. **Deeper models.** All runs have 2 layers. Rerun the width-128 sweeps with `--layers 8`, z-loss on and off. Changes the claim if the best loss moves by more than 0.01.
