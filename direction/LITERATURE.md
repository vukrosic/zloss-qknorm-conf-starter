# Closest published work

Closest paper: Wortsman et al. 2023 (arXiv 2309.14322, "Small-scale proxies for large-scale Transformer training instabilities"): reproduces the two known instabilities in small models, attention logit growth (fixed by QK-layernorm) and output logit divergence (fixed by z-loss), and measures how sensitive the final loss is to the learning rate with and without each fix. It treats z-loss and QK-norm as separate stability fixes, uses both in its default recipe, and trains with Adam-style updates.

Verdict: PARTLY KNOWN. That z-loss fixes output logit divergence, and QK-norm fixes attention logit growth, is published. No paper we found measures whether the usual z-loss (coefficient 1e-4) changes the best loss, the best learning rate or the stability edge of a Muon-trained model, separately with QK-norm on and off, across width.

Other close work:
- Chowdhery et al. 2022 (arXiv 2204.02311, PaLM): introduced z-loss with coefficient 1e-4 for language models, to keep log Z near 0.
- Zoph et al. 2022 (arXiv 2202.08906, ST-MoE): router z-loss for sparse experts.
- Henry et al. 2020 (arXiv 2010.04245) and Dehghani et al. 2023 (arXiv 2302.05442, ViT-22B): QK-norm against attention logit growth.
- OLMo 2 (Walsh et al. 2025, arXiv 2501.00656) and Chameleon (2024, arXiv 2405.09818): ship QK-norm and z-loss together.
- Rybakov et al. 2024 (arXiv 2410.16682): compares QK-norm, softmax capping and related fixes by the largest learning rate that trains.
- Stollenwerk et al. 2026 (arXiv 2601.02031): output embedding centering as a replacement for z-loss against output logit divergence.
- Gemma Team 2024 (arXiv 2408.00118, Gemma 2): logit soft-capping on the output layer.
- Kim 2026 (arXiv 2609.16179): the backward geometry of z-loss in output heads and routers.

Gap this starter takes: the effect of the usual z-loss on best loss, best learning rate and the stability edge under Muon, with QK-norm on and off, at 5 widths (0.09M-7.4M parameters), from 223 paired runs; plus the size of the QK-norm effect on the same runs as a yardstick.
