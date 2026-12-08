"""Muon for hidden matrices, Adam for embeddings, output head, norms and scalars.

Muon update for a matrix W with gradient G:
    m  = mom * m + G
    u  = G + mom * m                       (Nesterov; plain momentum uses u = m)
    W *= 1 - lr * wd                       (decoupled weight decay)
    W -= lr * 0.2 * k * sqrt(max(rows, cols)) * NS5(u)
NS5 is five Newton-Schulz steps that push the update toward the nearest
orthogonal matrix. The 0.2 * sqrt(max dim) factor makes the update RMS close
to Adam's, so one learning rate works for both groups. k = --muon_mult (default 1).

scale_mode "ratio" (flag --muon_scale ratio) multiplies that factor by
sqrt(64 / min dim), a width-free update (max-stable-lr starter's cause control).

Run bank merge of the starters' optimizer knobs: momentum and Nesterov (muon-momentum),
scale mode (max-stable-lr), scale multiplier (muon-weight-decay), norm lr (muon-depth-transfer).
NS_DTYPE: None = the template rule (bf16 on CUDA, fp32 elsewhere); the GPU runner sets fp16 on
GPUs without bf16 tensor cores (T4, P100). It changes only the internal precision of NS5.
"""
import torch

NS_COEF = (3.4445, -4.7750, 2.0315)
NS_DTYPE = None
BATCHED = False   # GPU runner speed option: one stacked NS5 per matrix shape instead of one per matrix (same math)


@torch.no_grad()
def ns5(G, steps=5, eps=1e-7):
    a, b, c = NS_COEF
    if NS_DTYPE is not None and G.is_cuda:
        X = G.to(NS_DTYPE)
    else:
        X = G.bfloat16() if G.is_cuda else G.float()
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tall:
        X = X.mT
    return X.to(G.dtype)


def is_muon_param(name, p):
    return p.dim() >= 2 and not name.startswith(("emb", "head"))


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.95, wd=0.0, ns_steps=5, nesterov=True,
                 scale_mode="max", scale_mult=1.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd, ns_steps=ns_steps, nesterov=nesterov,
                                      scale_mult=scale_mult))
        self.scale_mode = scale_mode

    @torch.no_grad()
    def step(self):
        if BATCHED:
            return self._step_batched()
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                m.mul_(g["momentum"]).add_(p.grad)
                u = p.grad.add(m, alpha=g["momentum"]) if g["nesterov"] else m.clone()
                scale = 0.2 * max(p.shape[-2:]) ** 0.5
                if self.scale_mode == "ratio":
                    scale *= (64 / min(p.shape[-2:])) ** 0.5
                if g["scale_mult"] != 1.0:
                    scale *= g["scale_mult"]
                if g["wd"]:
                    p.mul_(1 - g["lr"] * g["wd"])
                p.add_(ns5(u, g["ns_steps"]), alpha=-g["lr"] * scale)

    @torch.no_grad()
    def _step_batched(self):
        for g in self.param_groups:
            by_shape = {}
            for p in g["params"]:
                if p.grad is not None:
                    by_shape.setdefault(tuple(p.shape), []).append(p)
            mom = g["momentum"]
            for shape, ps in by_shape.items():
                grads = [p.grad for p in ps]
                ms = []
                for p in ps:
                    st = self.state[p]
                    if "m" not in st:
                        st["m"] = torch.zeros_like(p)
                    ms.append(st["m"])
                torch._foreach_mul_(ms, mom)
                torch._foreach_add_(ms, grads)
                us = torch._foreach_add(grads, ms, alpha=mom) if g["nesterov"] else ms
                upd = ns5(torch.stack(us), g["ns_steps"])
                scale = 0.2 * max(shape[-2:]) ** 0.5
                if self.scale_mode == "ratio":
                    scale *= (64 / min(shape[-2:])) ** 0.5
                if g["scale_mult"] != 1.0:
                    scale *= g["scale_mult"]
                if g["wd"]:
                    torch._foreach_mul_(ps, 1 - g["lr"] * g["wd"])
                torch._foreach_add_(ps, list(upd.unbind(0)), alpha=-g["lr"] * scale)


def build_optimizers(model, lr, emb_lr=None, head_lr=None, muon_wd=0.0, adam_betas=(0.9, 0.95),
                     momentum=0.95, nesterov=True, muon_scale="max", muon_mult=1.0, norm_lr=None):
    """Return a list of optimizers. Every param group stores its base lr in
    `base_lr`; the training loop multiplies it by the schedule each step."""
    emb_lr = lr if emb_lr is None else emb_lr
    head_lr = lr if head_lr is None else head_lr
    norm_lr = lr if norm_lr is None else norm_lr   # norms and scalars (Adam)
    mats, emb, head, other = [], [], [], []
    for n, p in model.named_parameters():
        if is_muon_param(n, p):
            mats.append(p)
        elif n.startswith("emb"):
            emb.append(p)
        elif n.startswith("head"):
            head.append(p)
        else:
            other.append(p)
    muon = Muon([dict(params=mats, lr=lr, base_lr=lr)], wd=muon_wd, momentum=momentum, nesterov=nesterov,
                scale_mode=muon_scale, scale_mult=muon_mult)
    groups = [dict(params=emb, lr=emb_lr, base_lr=emb_lr),
              dict(params=head, lr=head_lr, base_lr=head_lr),
              dict(params=other, lr=norm_lr, base_lr=norm_lr)]
    adam = torch.optim.Adam([g for g in groups if g["params"]], betas=adam_betas, eps=1e-10,
                            weight_decay=0.0)
    return [muon, adam]
