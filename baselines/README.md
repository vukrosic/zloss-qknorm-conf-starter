# Baselines: stability fixes scored on the same sweeps

Test: for each fix, take learning-rate sweeps with and without it, compare them on the learning rates both ran, and report
(1) best loss with the fix minus without (negative = the fix helps) and (2) edge learning rate (largest rate whose loss is within 0.10 of the best) with the fix divided by without.
Scored by `python3 analysis/baselines.py`, which writes `runs/baselines.json`. All rows come from reused runs (`runs/reused.jsonl`, `runs/reused_fixes.jsonl`).

| # | Method | Source | What it is meant to fix | Settings scored | Best loss change | Edge lr ratio |
|---|---|---|---|---|---|---|
| 1 | z-loss, c = 1e-4 | Chowdhery et al. 2022, PaLM (arXiv:2204.02311) | output logit divergence (log Z drift) | 10: widths 32-512, QK-norm on/off, 200 steps | -0.0005 to +0.003 | 0.92-1.09 |
| 2 | QK-norm | Henry et al. 2020 (arXiv:2010.04245); Dehghani et al. 2023 (arXiv:2302.05442) | attention logit growth | 8: widths 32-512, 200 steps | -0.052 to +0.003 (mean -0.026) | 0.82-2.19 |
| 3 | warmup 20% instead of 5% | Wortsman et al. 2023 (arXiv:2309.14322) | early instability, learning-rate sensitivity | 8: widths 16-128, QK-norm on/off, 100 steps, 64-token windows | -0.030 to +0.030 | 0.90-1.90 |
| 4 | output-head lr fixed at 0.01 | Everett et al. 2024 (arXiv:2407.05872) | head learning rate too large at width | 4: widths 64-128, QK-norm on/off, 200 steps | -0.042 to -0.008 | 0.78-0.85 |
| 5 | embedding and head lr fixed at 0.01 | Yang et al. 2022, muP (arXiv:2203.03466) | per-layer learning-rate mismatch | 8: widths 32-256, QK-norm on/off, 200 steps | -0.110 to +0.024 (mean -0.050) | 0.19-0.43 |
| | plain recipe (no fix, extra row) | this pack | | 20 sweeps | 0 by definition | 1 |

Not scored here (no runs yet; first items in `direction/IDEAS.md`):
- Output logit soft-capping, Gemma Team 2024 (arXiv:2408.00118).
- Output embedding centering, Stollenwerk et al. 2026 (arXiv:2601.02031), proposed as a replacement for z-loss.

Rows 4 and 5: the swept learning rate then sets only the Muon step and the norm gains, which is why the edge ratio falls below 1.
