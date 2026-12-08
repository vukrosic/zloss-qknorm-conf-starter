# Research direction

- Question (one sentence): Does z-loss change the final loss or the best learning rate once QK-norm is on?
- One-sentence result: No; at the usual strength (c = 1e-4) z-loss changes nothing with QK-norm on or off, and stronger z-loss only pushes log Z to zero and raises the loss.
- Findings (numbers, runs, how they were checked):
  1. c = 1e-4, 10 settings (widths 32-512, QK-norm on/off, 200 steps, 223 reused runs): best loss change -0.0005 to +0.003, best lr ratio 0.94-1.02, edge lr ratio 0.92-1.09 (`runs/summary.json`). QK-norm on the same grid: up to -0.052.
  2. log Z: z-loss 1e-4 lowers mean log Z by 0.02-0.07 from about 7.7; without z-loss it stays at 7.7-8.2 from 200 to 2,000 steps at widths 32-128 (`runs/baselines.json`, `logz_vs_steps`). Max log Z grows from 11-13 to 15-17.5.
  3. Strength sweep, 45 new runs on a rented CPU server (widths 32 and 64, 5 learning rates): c = 1e-3 +0.003-0.004; c = 1e-2 log Z to 0.6-1.7, +0.002 to +0.024; c = 1e-1 +0.06 to +0.14 (`runs/coef.json`).
  4. 5 published fixes scored on the same test (`baselines/README.md`): z-loss is the only one with no measurable effect.
  5. Checks: 12-run reproduce grid on a rented CPU server matched all stored losses to 0.0000; two sweep rows rerun stored runs and match to 0.0001.
- Who it is for (one sentence): people choosing which stability tricks to keep in a small Muon training recipe.
- What is not shown yet: GPU check; sizes above 7.4M parameters (cap 20M); more than 2 layers; z-loss arms past 200 steps; strength sweep above width 64; an Adam-trained comparison (so we cannot say Muon is why log Z stays flat); weight decay; vocabularies larger than 1,024; soft-capping and output embedding centering not scored.
