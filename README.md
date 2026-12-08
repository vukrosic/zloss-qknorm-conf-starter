<!-- starter-top:start -->
# No z-Loss Strength Helps Small Language Models, With or Without QK-Norm

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** Does z-loss change the final loss or the best learning rate once QK-norm is on?

**Result:** No; at the usual strength (c = 1e-4) z-loss changes nothing with QK-norm on or off, and stronger z-loss only pushes log Z to zero and raises the loss.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/zloss-qknorm-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/zloss-qknorm-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/zloss-qknorm-conf-starter
cd zloss-qknorm-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each can start the same day on a laptop CPU. Base command (width 64, QK-norm on, 200 steps):

```bash
B="python3 testbed/train.py --data data/fineweb_v1024 --layers 2 --seq 128 --batch 8 --steps 200 --sched cos --warmup 0.05 --diag 1 --out runs/new.jsonl"
```

**Longer runs with z-loss.** The 2,000-step sweeps have no z-loss arm. Run `$B --d 64 --heads 1 --qk_norm 1 --steps 2000 --zloss 1e-4 --lr <lr> --tag L2k_z` at the 5 learning rates of `msl_d64_qk1_z0_T2000` in `runs/reused_fixes.jsonl`. Changes the claim if the best loss moves by more than 0.01 or the edge lr by more than x1.2.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "No z-Loss Strength Helps Small Language Models, With or Without QK-Norm".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter. Question: does z-loss change the final loss or the best learning rate once QK-norm is on?
Answer from 1,071 reused and 47 new small-scale runs: at the usual strength (c = 1e-4, as in PaLM), z-loss moves the best loss by at most 0.003, the best learning rate by x0.94-1.02 and the stable range by x0.92-1.09, with QK-norm on or off, at 92k-7.4M parameters. QK-norm moves the best loss by up to 0.052 on the same runs. log Z never drifts in these Muon runs, so z-loss has nothing to fix. Stronger z-loss (10-1,000 times, widths 32 and 64) pushes log Z toward zero but never lowers the best loss and raises it by up to 0.14. Closest paper: Wortsman et al. (2023), arXiv:2309.14322.

## What is inside

| Path | What it is |
|---|---|
| `PAPER.md` -> `PAPER.pdf` | The paper (two-column ICML preprint). Build: `python3 paper/build_pdf.py "$PWD"`. |
| `testbed/` | Decoder-only transformer (RMSNorm, RoPE, optional QK-norm, SwiGLU, no biases, untied head), Muon on block matrices and Adam on embeddings, head and norm gains; z-loss and QK-norm switches; a diagnostic mode logs mean and max log Z. |
| `data/` | FineWeb-Edu token files with a 1,024-token BPE vocabulary, built by `testbed/prepare_data.py`. |
| `runs/reused.jsonl` | 298 runs: the 200-step z-loss and QK-norm sweeps, widths 32-512 (each row has `src`, the file it came from). |
| `runs/reused_fixes.jsonl` | 773 runs: warmup, fixed head and embedding learning-rate sweeps, and 400/800/2,000-step sweeps for log Z (`family` field). |
| `runs/new.jsonl` | 47 new runs on a rented CPU server (CPU): z-loss strengths 1e-3, 1e-2, 1e-1 at 5 learning rates, plus 2 reruns of stored runs. |
| `runs/summary.json`, `runs/baselines.json`, `runs/coef.json` | Analysis output: per-pair best loss, best lr, edge lr, log Z change; scores of 5 fixes; strength sweep. |
| `analysis/zloss_analysis.py` | Figures 1 and 2, `runs/summary.json`, and the 12-run reproduce grid `grid.jsonl`. |
| `analysis/coef_sweep.py` | Figure 4 and `runs/coef.json` (z-loss strength). |
| `analysis/baselines.py` | Table 1, Figure 3, `runs/baselines.json`. |
| `baselines/README.md` | The 5 published stability fixes and their scores on this test. |
| `direction/` | `DIRECTION.md` (question, findings, what is not shown), `IDEAS.md` (open questions with commands), `LITERATURE.md` (verdict). |
| `reproduce.sh` | Reruns 12 stored runs and checks their final losses. |

## Quick start

```bash
pip install -r requirements-train.txt
python3 -I testbed/prepare_data.py --vocab 1024
python3 analysis/zloss_analysis.py && python3 analysis/baselines.py && python3 analysis/coef_sweep.py   # figures and tables from stored runs
sh reproduce.sh                                                       # 12 runs, about 1 minute on a laptop CPU
python3 testbed/train.py --data data/fineweb_v1024 --d 64 --layers 2 --heads 1 --seq 128 --batch 8 --steps 200 \
  --lr 0.01 --qk_norm 1 --zloss 1e-4 --diag 1 --tag try --out runs/try.jsonl
```

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
