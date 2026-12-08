# No z-Loss Strength Helps Small Language Models, With or Without QK-Norm

## Abstract

Adding z-loss did not help small language models train, at any strength we tried, with or without QK-norm. z-loss is a small penalty that keeps the log normalizer of the output layer, log Z, near zero; recipes often pair it with QK-norm. We swept the learning rate of small Muon-trained transformers at five widths, with z-loss and QK-norm each on and off. At the usual strength (as in PaLM), z-loss left the best loss, the best learning rate and the largest stable learning rate where they were, at every width: the best loss moved by at most 0.003, while QK-norm alone moved it many times more. log Z stayed flat in runs ten times longer, so z-loss had nothing to fix. Stronger z-loss, tested at the two smallest widths, pushed log Z to zero but never lowered the best loss. The closest work, Wortsman et al. (2023), showed that z-loss prevents output logit divergence in models trained with Adam-style updates; in our Muon-trained models that divergence never appeared. Main limit: at most 7.4M parameters, and no Adam-trained comparison.

![](figs/fig1_main.png)

**Figure 1.** z-loss at strength 10^-4 changes neither the best loss nor the best learning rate, with QK-norm on or off, in all 10 settings (largest change: 0.003, width 512, QK-norm off). (a) Final validation loss against the learning rate at width 128 with QK-norm on; the two curves lie on top of each other near the best rate. (b) Best loss with z-loss minus best loss without it, against parameters (blue: QK-norm on, red: off). Grey triangles: best loss without QK-norm minus with it, no z-loss, as a yardstick for an effect the test can see. Grey band: 0.02, the usual run-to-run noise. (c) Best learning rate of each arm against parameters (circles: no z-loss, crosses: z-loss). Best loss and best learning rate come from a parabola in log learning rate through the lowest point of a sweep and its two neighbours, on the learning rates both arms ran. Settings: 2 layers, 200 steps, batch 8, 128-token windows, cosine schedule.

## 1 Introduction

The output layer of a language model turns a hidden vector into one score (logit) per token. The softmax divides by the sum of the exponentiated scores; the log of that sum is called log Z. If all scores drift up together, log Z grows while the predicted probabilities stay the same, and in large runs this drift can end in a loss spike. z-loss adds c · (log Z)^2 to the training loss so that log Z stays near zero. Example: with log Z = 7.7 and c = 10^-4, z-loss adds 0.006 to a loss of about 4.6. PaLM (Chowdhery et al. 2022) introduced c = 10^-4, and recipes such as OLMo 2 and Chameleon ship it next to QK-norm, which normalizes queries and keys so attention scores cannot grow without bound. Wortsman et al. (2023) showed that each fix removes a different instability in small models: QK-layernorm removes attention logit growth and z-loss removes output logit divergence.

We ask: once QK-norm is on, does z-loss still change the final loss or the best learning rate? And does the answer depend on QK-norm at all? We find:

1. **At the usual strength, z-loss moves neither the best loss, the best learning rate nor the stable range.** Across 5 widths (92k-7.4M parameters), with QK-norm on and off, the best loss changes by -0.0005 to +0.003, the best learning rate by a factor of 0.94-1.02, and the largest learning rate within 0.10 of the best loss by 0.92-1.09. QK-norm itself changes the best loss by up to 0.052 on the same runs (Sections 3.1-3.2).
2. **There is nothing for z-loss to fix here.** z-loss lowers log Z by only 0.02-0.07, and without z-loss the mean log Z stays between 7.7 and 8.2 from 200 to 2,000 steps (Section 3.3).
3. **Among 5 published stability fixes, z-loss is the only one with no effect.** QK-norm, a longer warmup, and fixed output-head or embedding learning rates each move the best loss by 0.02-0.11 in some setting (Section 3.4, Table 1).
4. **A stronger z-loss does not help either.** At 10 times the usual strength the best loss rises by 0.003-0.004; at 100 times log Z falls from 7.5 to 0.6-1.7 and the best loss rises by 0.002-0.024; at 1,000 times it rises by 0.06-0.14 (widths 32 and 64 only; Section 3.5).

Who it is for: anyone choosing which stability tricks to keep in a small Muon training recipe. Closest paper: Wortsman et al. (2023).

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, optional QK-norm, a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps, update scaled by 0.2 sqrt(max dim)) updates the block matrices; Adam updates the embeddings, the output head and the norm gains, with the same learning rate unless stated. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens. Main setting: 2 layers, 200 steps, batch 8, 128-token windows (0.2M tokens), cosine schedule with 5% warmup, no weight decay. Width 32 and 64 use one attention head; wider models use heads of size 64.

**z-loss.** The training objective is cross-entropy + c · mean over tokens of (log Z)^2, with c = 10^-4. Validation loss is plain cross-entropy.

**Runs.** 1,071 runs are reused from an earlier small-scale study of the stability edge on the same model, code and data, and 47 are new (Section 3.5; two of them rerun stored runs and match to 0.0001). Of the reused runs, 223 form the 20 z-loss sweeps (5 widths x QK-norm on/off x z-loss on/off, 5-14 learning rates each); 75 more give the QK-norm yardstick at widths 48, 96 and 192; 773 give the other fixes (Section 3.4) and the longer runs (Section 3.3). Each grid point is one run.

**Measures.** For each sweep: best loss and best learning rate (parabola in log learning rate through the lowest point and its two neighbours); edge learning rate, the largest learning rate whose loss is within 0.10 of the best (linear in log learning rate between points). Two sweeps are compared only on the learning rates both ran.

## 3 Results

### 3.1 Best loss and best learning rate

At every width the two learning-rate curves coincide near the best rate (Figure 1a). The best loss moves by at most 0.003 (width 512, QK-norm off), and by 0.001 or less in the other 9 settings (Figure 1b). The best learning rate falls with width from 0.023 to 0.004 and z-loss changes it by a factor of 0.94-1.02 (Figure 1c). On the same grid QK-norm lowers the best loss by 0.014 at 0.24M parameters and by 0.024-0.052 from 0.42M to 7.4M parameters. So the test resolves effects of 0.01 or more, and z-loss stays below that at every width, with QK-norm on or off.

### 3.2 The stable learning-rate range

![](figs/fig2_edge.png)

**Figure 2.** z-loss neither widens the stable range nor moves log Z. (a) Edge learning rate (largest rate whose loss is within 0.10 of the best) with z-loss divided by without, against parameters; 1 means no change. (b) Mean log Z at each learning rate with z-loss minus without, averaged over the learning rates both arms ran.

The edge learning rate changes by a factor of 0.92-1.09, with no sign shared across widths or QK-norm settings (Figure 2a). Past the edge, where a single run is close to failing, losses with and without z-loss differ by up to 0.36 at one point, but the median difference over the 52 such points is 0.0002. z-loss does not let a model train at a larger learning rate here.

### 3.3 Why z-loss has nothing to do

![](figs/fig3_logz.png)

**Figure 3.** Without z-loss, mean log Z stays between 7.7 and 8.2 from 200 to 2,000 steps at widths 32-128, while the largest single-token log Z grows from 11-13 to 15-17.5. (a) Mean log Z and (b) largest log Z, at each sweep's best learning rate, against training steps; solid lines QK-norm on, dotted lines off; the grey line is log 1024, the value for uniform guessing.

z-loss lowers mean log Z by only 0.02-0.07 (Figure 2b), from about 7.7. The gradient z-loss adds to the logits is 2c · log Z times the softmax probabilities, about 0.0015 times the probabilities, while the cross-entropy gradient is of order one. Output logit divergence, the failure z-loss was built for, is a slow drift of log Z. In these runs log Z does not drift: from 200 to 2,000 steps (10 times longer, best loss falling from 4.6-4.7 to 3.7-4.3) it stays between 7.7 and 8.2 at widths 32-128, with QK-norm on or off (Figure 3). The largest single-token log Z does grow, from 11-13 to 15-17.5 (Figure 3b), which is the place to look first in longer runs.

### 3.4 Comparison with other stability fixes

| Fix | Source | Settings | Best loss change | Edge lr ratio |
|---|---|---|---|---|
| z-loss, c = 10^-4 | Chowdhery et al. 2022 | 10 | -0.0005 to +0.003 | 0.92-1.09 |
| QK-norm | Henry et al. 2020; Dehghani et al. 2023 | 8 | -0.052 to +0.003 | 0.82-2.19 |
| warmup 20% instead of 5% | Wortsman et al. 2023 | 8 | -0.030 to +0.030 | 0.90-1.90 |
| output-head lr fixed at 0.01 | Everett et al. 2024 | 4 | -0.042 to -0.008 | 0.78-0.85 |
| embedding and head lr fixed at 0.01 | Yang et al. 2022 | 8 | -0.110 to +0.024 | 0.19-0.43 |

**Table 1.** Each fix against the same sweeps without it. Best loss change: best loss with the fix minus without (negative helps). Edge lr ratio: edge learning rate with the fix divided by without. z-loss and QK-norm: main setting, widths 32-512. Warmup: 100 steps, 64-token windows, widths 16-128. Output-head and embedding rates: main setting, widths 64-128 and 32-256, with the swept rate then setting only Muon and the norm gains. QK-norm and warmup rows include QK-norm off as the baseline or both QK-norm settings.

Every other fix moves the best loss by 0.02-0.11 in some setting, in either direction; z-loss is the only row whose change stays under 0.003 everywhere (Table 1). The fixed Adam rates help most at width 128 and above, and they narrow the stable range of the shared rate because that rate then sets only the Muon step.

### 3.5 Stronger z-loss

![](figs/fig4_coef.png)

**Figure 4.** A stronger z-loss pushes log Z to zero but never lowers the best loss. (a) Best loss with z-loss minus without, against the z-loss coefficient, over 5 learning rates from 0.0054 to 0.22 (width 32: the 3 rates the no-z-loss sweep also ran, so its best rate sits at the grid edge). Grey band: 0.02. (b) Mean log Z over the same runs; without z-loss it is 7.5-7.8.

We ran 45 new runs: c = 10^-3, 10^-2 and 10^-1 at 5 learning rates, at width 64 with QK-norm on and off and at width 32 with QK-norm on. The best loss never falls below the no-z-loss value (Figure 4a). At c = 10^-3 log Z moves only from 7.5-7.7 to 7.3-7.4 and the best loss rises by 0.003-0.004. At c = 10^-2 log Z collapses to 0.6-1.7 (Figure 4b); the best loss rises by 0.002 at width 64 with QK-norm on, and by 0.023-0.024 in the other two settings. At c = 10^-1 log Z is near zero and the best loss rises by 0.06-0.14, with the best learning rate moving up by a factor of 1.2-1.3 at width 64. So even a z-loss strong enough to pin log Z at zero buys nothing in these runs, and the usual strength is too weak to move log Z at all.

## 4 Related work

**Closest paper: Wortsman et al. (2023).** They reproduced attention logit growth and output logit divergence in small transformers trained with Adam-style updates, and showed that QK-layernorm and z-loss remove them, with learning-rate sensitivity as the measure. Their default recipe uses both. The gap this paper takes: the effect of the usual z-loss on the best loss, the best learning rate and the stable range in Muon-trained models, separately with QK-norm on and off, across width and strength, next to QK-norm's own effect on the same runs.

**Other work.** Chowdhery et al. (2022) introduced z-loss with c = 10^-4 for PaLM; Zoph et al. (2022) used a z-loss on mixture-of-experts routers. Henry et al. (2020) and Dehghani et al. (2023) introduced and scaled QK-norm. OLMo 2 (OLMo et al. 2025) and Chameleon (Chameleon Team 2024) ship QK-norm and z-loss together. Rybakov et al. (2024) compared QK-norm, softmax capping and related fixes by the largest learning rate that trains. Stollenwerk et al. (2026) proposed output embedding centering as a replacement for z-loss, and Gemma 2 (Gemma Team 2024) caps output logits instead.

## 5 Limits and open questions

No run above 20M parameters and no GPU check. Models span 92k-7.4M parameters with 2 layers, and the z-loss sweeps stop at 200 steps; the longer runs (up to 2,000 steps) have no z-loss arm, so they show only that log Z does not drift. Stronger z-loss was tested only at widths 32 and 64 and at 5 learning rates (3 of them shared with the no-z-loss sweep at width 32, where the best rate is then at the grid edge). All runs use Muon on the block matrices; without an Adam-trained comparison we cannot say whether Muon is why log Z stays flat. Weight decay was off. Each grid point is one run. The open questions come with run commands in the starter's idea list.

## References

- Wortsman, M., Liu, P. J., Xiao, L., Everett, K., Alemi, A., Adlam, B., Co-Reyes, J. D., Gur, I., Kumar, A., Novak, R., Pennington, J., Sohl-Dickstein, J., Xu, K., Lee, J., Gilmer, J., and Kornblith, S. Small-scale proxies for large-scale Transformer training instabilities. arXiv:2309.14322, 2023.
- Chowdhery, A., Narang, S., Devlin, J., et al. PaLM: Scaling language modeling with pathways. arXiv:2204.02311, 2022.
- Zoph, B., Bello, I., Kumar, S., Du, N., Huang, Y., Dean, J., Shazeer, N., and Fedus, W. ST-MoE: Designing stable and transferable sparse expert models. arXiv:2202.08906, 2022.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020. arXiv:2010.04245.
- Dehghani, M., Djolonga, J., Mustafa, B., et al. Scaling vision transformers to 22 billion parameters. arXiv:2302.05442, 2023.
- Everett, K., Xiao, L., Wortsman, M., Alemi, A. A., Novak, R., Liu, P. J., Gur, I., Sohl-Dickstein, J., Kaelbling, L. P., Lee, J., and Pennington, J. Scaling exponents across parameterizations and optimizers. arXiv:2407.05872, 2024.
- Yang, G., Hu, E. J., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., Ryder, N., Pachocki, J., Chen, W., and Gao, J. Tensor Programs V: Tuning large neural networks via zero-shot hyperparameter transfer. arXiv:2203.03466, 2022.
- OLMo, T., Walsh, P., Soldaini, L., et al. 2 OLMo 2 Furious. arXiv:2501.00656, 2025.
- Chameleon Team. Chameleon: Mixed-modal early-fusion foundation models. arXiv:2405.09818, 2024.
- Rybakov, O., Chrzanowski, M., Dykas, P., Xue, J., and Lanir, B. Methods of improving LLM training stability. arXiv:2410.16682, 2024.
- Stollenwerk, F., et al. Output embedding centering for stable LLM pretraining. arXiv:2601.02031, 2026.
- Gemma Team. Gemma 2: Improving open language models at a practical size. arXiv:2408.00118, 2024.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
