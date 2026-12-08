"""Run bank testbed: train one small language model and print one JSON row of results.

    python3 testbed/train.py --d 128 --layers 4 --steps 500 --tag d128_s500 --out results.jsonl

This is icml-paper-starter-template/testbed/train.py with the knobs every paper starter added merged in.
Every knob is a flag whose default is the template behavior, so a template run gives the same loss here.

Knobs merged in (starter -> flags):
    muon-momentum        --momentum --nesterov --mom_warmup --init --skip_batches
    wsd-decay-share      --decay_shape
    muon-depth-transfer  --res_alpha --norm_lr --diag_every
    max-stable-lr        --zloss --muon_scale {max,ratio} --diag --autocast
    seq-length           --eval_seq --seq_start --seq_warm --seq_cycles --seq_ramp --eval_chunks --contig --accum
    vocab-size           --unigram_logit --pad_vocab (token files per vocabulary via --data)
    repeated-data-lr     --unique_tokens --unique_offset --repeat_shift
    warmup-length        --warmup_steps --warmup_on --init_std
    muon-weight-decay    --wd (template) --muon_mult (that starter's --muon_scale float) --weight_stats
    run bank (GPU)       --sync_every --compile --ns_dtype (speed only; no effect on the math in fp32)

Learning-rate schedules (peak lr, warmup is a fraction of the steps unless --warmup_steps >= 0):
    cos    warmup, then cosine from peak to min_lr_frac * peak
    const  warmup, then flat
    wsd    warmup, flat, then decay to min_lr_frac * peak over the last `decay` share
           (--decay_shape linear, or sqrt = 1 - sqrt(progress), Hagele et al. 2024)

--curve_points N adds an "lc" entry: validation loss at N evenly spaced steps, the lr multiplier there, and
the validation loss split into 4 token-frequency bands (top 1% of token types, next 9%, next 40%, rest).

main(argv) can be called many times in one process (the GPU runner does this): token files, the tokenizer,
validation byte counts and band ids are cached in memory, so data is loaded once per worker.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT  # noqa: E402
import muon as muon_mod  # noqa: E402
from muon import build_optimizers  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# flags that only control logging, speed or file locations; they are left out of a run's knob hash
NON_KNOBS = ("tag", "out", "save", "facts_dump", "device", "threads", "band_cache", "curve_points",
             "eval_every", "diag", "diag_every", "eval_chunks", "weight_stats", "sync_every", "compile",
             "ns_dtype", "muon_batch", "data")


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default="", help="append the JSON row to this file")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "fineweb_v1024"))
    # model
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff_mult", type=float, default=8 / 3)
    ap.add_argument("--qk_norm", type=int, default=1)
    ap.add_argument("--res_alpha", type=float, default=0.0,
                    help="multiply each residual branch by layers^-res_alpha (0 = plain, 0.5 = 1/sqrt(L), 1 = 1/L)")
    ap.add_argument("--init_std", type=float, default=0.02, help="init std of the Muon (hidden) matrices")
    ap.add_argument("--unigram_logit", type=int, default=0,
                    help="1 = add fixed log unigram frequencies (from train tokens) to the logits")
    ap.add_argument("--pad_vocab", type=int, default=0,
                    help="model vocab = max(tokenizer vocab, this); extra rows are never targets")
    # training
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.01, help="peak lr (Muon and Adam)")
    ap.add_argument("--emb_lr", type=float, default=None)
    ap.add_argument("--head_lr", type=float, default=None)
    ap.add_argument("--norm_lr", type=float, default=None, help="Adam lr of norms and scalars (default = --lr)")
    ap.add_argument("--wd", type=float, default=0.0, help="Muon decoupled weight decay (W *= 1 - lr * wd)")
    ap.add_argument("--momentum", type=float, default=0.95, help="Muon momentum beta")
    ap.add_argument("--nesterov", type=int, default=1, help="1 = Nesterov Muon momentum, 0 = plain")
    ap.add_argument("--mom_warmup", type=float, default=0.0,
                    help="share of steps over which Muon beta ramps linearly from 0 to --momentum (0 = off)")
    ap.add_argument("--muon_scale", choices=["max", "ratio"], default="max",
                    help="max = 0.2 sqrt(max dim); ratio = that x sqrt(64 / min dim), a width-free update")
    ap.add_argument("--muon_mult", type=float, default=1.0, help="multiplies Muon's update size")
    ap.add_argument("--zloss", type=float, default=0.0, help="coefficient on mean logZ^2 of the output logits")
    ap.add_argument("--sched", choices=["cos", "const", "wsd"], default="cos")
    ap.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    ap.add_argument("--warmup_steps", type=int, default=-1, help="warmup length in steps; overrides --warmup when >= 0")
    ap.add_argument("--warmup_on", choices=["all", "muon", "adam"], default="all",
                    help="which optimizer gets the warmup ramp; the other starts at full lr (same decay)")
    ap.add_argument("--decay", type=float, default=0.2, help="wsd decay share")
    ap.add_argument("--decay_shape", choices=["linear", "sqrt"], default="linear")
    ap.add_argument("--min_lr_frac", type=float, default=0.0)
    ap.add_argument("--autocast", choices=["none", "fp16", "bf16"], default="none",
                    help="mixed precision for the training forward pass; none = fp32")
    ap.add_argument("--accum", type=int, default=1, help="split each batch into this many micro-batches")
    # sequence length schedule (seq-length starter)
    ap.add_argument("--seq_start", type=int, default=0, help="seq warmup start length; 0 = off")
    ap.add_argument("--seq_warm", type=float, default=0.0, help="seq warmup length as a share of steps")
    ap.add_argument("--seq_cycles", type=int, default=8, help="number of cycles for --seq_ramp cyc")
    ap.add_argument("--seq_ramp", choices=["geo", "lin", "step", "mix", "cyc"], default="geo")
    ap.add_argument("--contig", type=int, default=0,
                    help="0 = off. Else each batch is made of contiguous stretches of this many tokens, cut into seq")
    # data repetition (repeated-data-lr starter)
    ap.add_argument("--unique_tokens", type=int, default=0,
                    help="use only N train tokens, cut into non-overlapping windows, repeated in shuffled epochs")
    ap.add_argument("--unique_offset", type=int, default=0, help="with --unique_tokens: start position in train.bin")
    ap.add_argument("--repeat_shift", type=int, default=0,
                    help="with --unique_tokens: 1 = cut the same text at a new random offset each epoch")
    # warm start (muon-momentum starter)
    ap.add_argument("--init", default="", help="start from these saved weights (optimizer state starts empty)")
    ap.add_argument("--skip_batches", type=int, default=0, help="draw and drop this many batches first")
    # eval
    ap.add_argument("--eval_tokens", type=int, default=131072)
    ap.add_argument("--eval_seq", type=int, default=0,
                    help="eval window length; 0 = the training seq. When set the row gets ctx_loss and pos_loss_log2")
    ap.add_argument("--eval_chunks", default="", help="comma list of window lengths; the row gets chunk_loss")
    ap.add_argument("--eval_every", type=int, default=0, help="0 = only at the end")
    ap.add_argument("--band_cache", default="", help="folder to cache the token-band ids of --curve_points in")
    ap.add_argument("--curve_points", type=int, default=0)
    ap.add_argument("--diag", type=int, default=0,
                    help="1 = log max attention logit per layer, output logZ and a 32-point train-loss trace")
    ap.add_argument("--diag_every", type=int, default=0,
                    help="every N steps, measure how one step's residual-branch changes add up across layers")
    ap.add_argument("--weight_stats", type=int, default=0, help="1 = log Muon matrix sizes at the end")
    # planted facts
    ap.add_argument("--facts", type=int, default=0)
    ap.add_argument("--facts_per_bin", type=int, default=64)
    ap.add_argument("--facts_kmax", type=int, default=16)
    ap.add_argument("--facts_start", type=float, default=0.0)
    ap.add_argument("--facts_end", type=float, default=1.0)
    ap.add_argument("--facts_dump", default="", help="write per-person recall rows here")
    # system
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save", default="", help="save the final weights here")
    ap.add_argument("--sync_every", type=int, default=1,
                    help="read the train loss back from the GPU every N steps (1 = every step, the template)")
    ap.add_argument("--compile", type=int, default=0, help="1 = torch.compile the training forward on CUDA")
    ap.add_argument("--ns_dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                    help="Newton-Schulz precision on CUDA; auto = bf16 if the GPU has bf16 tensor cores, else fp16")
    ap.add_argument("--muon_batch", type=int, default=0,
                    help="1 = one stacked Newton-Schulz call per matrix shape (fewer GPU launches, same math)")
    return ap.parse_args(argv)


def lr_mult(step, a, warm=True):
    T = a.steps
    w = a.warmup_steps if a.warmup_steps >= 0 else int(round(a.warmup * T))
    if not warm:   # same decay as the warmed group, but no ramp: full lr from step 0
        if step < w:
            return 1.0
    if step < w:
        return (step + 1) / w
    if a.sched == "const":
        return 1.0
    if a.sched == "cos":
        p = (step - w) / max(1, T - w)
        return a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p))
    d0 = T - int(round(a.decay * T))
    if step < d0:
        return 1.0
    p = (step - d0 + 1) / max(1, T - d0)
    if a.decay_shape == "sqrt":
        p = math.sqrt(p)
    return 1.0 - (1.0 - a.min_lr_frac) * p


def seq_at(step, a):
    """Training seq at this step (seq warmup); the batch is scaled so tokens per step stay batch*seq."""
    if not a.seq_start or step >= a.seq_warm * a.steps:
        return a.seq
    f = step / max(1.0, a.seq_warm * a.steps)
    if a.seq_ramp in ("mix", "cyc"):
        lo, hi = int(math.log2(a.seq_start)), int(math.log2(a.seq))
        n = hi - lo + 1
        k = (step * 2654435761 >> 5) % n if a.seq_ramp == "mix" else int((f * a.seq_cycles) % 1.0 * n)
        return int(2 ** (lo + min(k, n - 1)))
    if a.seq_ramp == "step":
        return a.seq_start
    if a.seq_ramp == "geo":
        lo, hi = math.log2(a.seq_start), math.log2(a.seq)
        k = int(math.floor(f * (hi - lo + 1)))
        return int(2 ** min(hi, lo + k))
    L = a.seq_start + f * (a.seq - a.seq_start)
    return int(2 ** math.floor(math.log2(L)))


_CACHE = {}


def cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


class Data:
    def __init__(self, path, seq, batch, seed, unique_tokens=0, repeat_shift=0, offset=0, contig=0):
        self.train = cached(("train", path), lambda: np.memmap(os.path.join(path, "train.bin"), dtype=np.uint16, mode="r"))
        self.val = cached(("val", path), lambda: np.memmap(os.path.join(path, "val.bin"), dtype=np.uint16, mode="r"))
        self.seq, self.batch, self.contig = seq, batch, contig
        self.rng = np.random.default_rng(seed)
        self.unique = None
        if unique_tokens:
            n = max(1, unique_tokens // (seq + 1))          # non-overlapping windows of seq+1 tokens
            assert offset + n * (seq + 1) <= len(self.train), "unique_tokens larger than train.bin"
            self.unique = np.asarray(self.train[offset:offset + n * (seq + 1)]).reshape(n, seq + 1)
            self.offset = offset
            self.order, self.pos, self.epochs_started = self.rng.permutation(n), 0, 1
            self.windows, self.shift = self.unique, repeat_shift

    def batch_np(self, seq=None, batch=None):
        if self.unique is not None:   # shuffled passes over the capped windows
            out = []
            while len(out) < self.batch:
                if self.pos == len(self.order):
                    self.order, self.pos = self.rng.permutation(len(self.unique)), 0
                    self.epochs_started += 1
                    if self.shift:
                        o = int(self.rng.integers(1, self.seq + 1))
                        self.windows = np.roll(self.unique.reshape(-1), -o).reshape(self.unique.shape)
                out.append(self.windows[self.order[self.pos]])
                self.pos += 1
            return np.stack(out).astype(np.int64)
        seq, batch = seq or self.seq, batch or self.batch
        if self.contig and self.contig > seq:
            k = self.contig // seq
            st = self.rng.integers(0, len(self.train) - self.contig - 1, max(1, batch // k))
            ix = np.concatenate([i + seq * np.arange(k) for i in st])
        else:
            ix = self.rng.integers(0, len(self.train) - seq - 1, batch)
        return np.stack([self.train[i:i + seq + 1] for i in ix]).astype(np.int64)


@torch.no_grad()
def evaluate(model, val_windows, val_bytes, device, per_pos=False):
    model.eval()
    tot, n = 0.0, 0
    T = val_windows.shape[1] - 1
    pos = torch.zeros(T, dtype=torch.float64)
    bs = max(16, 8192 // T) if T <= 256 else max(1, 16 * 256 * 256 // (T * T))
    for i in range(0, len(val_windows), bs):
        w = torch.from_numpy(val_windows[i:i + bs]).to(device)
        logits = model(w[:, :-1]).float()
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), w[:, 1:].reshape(-1),
                             reduction="none").view(w.shape[0], -1)
        tot += ce.sum().item()
        if per_pos:
            pos += ce.sum(0).float().cpu().double()
        n += w[:, 1:].numel()
    model.train()
    loss = tot / n
    if per_pos:
        return loss, loss / math.log(2) * n / val_bytes, (pos / len(val_windows)).numpy()
    return loss, loss / math.log(2) * n / val_bytes


BANDS = (0.01, 0.10, 0.50, 1.00)   # cumulative share of token types, most frequent first


def curve_steps(T, n):
    """n evenly spaced steps in 1..T; the last one is T."""
    return sorted({max(1, int(round(i * T / n))) for i in range(1, n + 1)})


def token_bands(train, vocab, chunk=1 << 24):
    counts = np.zeros(vocab, dtype=np.int64)
    for i in range(0, len(train), chunk):
        counts += np.bincount(np.asarray(train[i:i + chunk]), minlength=vocab)[:vocab]
    order = np.lexsort((np.arange(vocab), -counts))
    band = np.empty(vocab, dtype=np.int64)
    lo = 0
    for b, cum in enumerate(BANDS):
        hi = vocab if b == len(BANDS) - 1 else max(lo + 1, int(round(cum * vocab)))
        band[order[lo:hi]] = b
        lo = hi
    return band


@torch.no_grad()
def evaluate_bands(model, val_windows, band, device):
    model.eval()
    nb = len(BANDS)
    tot, cnt = np.zeros(nb), np.zeros(nb)
    band_t = torch.from_numpy(band).to(device)
    for i in range(0, len(val_windows), 64):
        w = torch.from_numpy(val_windows[i:i + 64]).to(device)
        logits = model(w[:, :-1]).float()
        y = w[:, 1:].reshape(-1)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y, reduction="none")
        bid = band_t[y]
        tot += torch.zeros(nb, device=device).index_add_(0, bid, ce).cpu().numpy()
        cnt += torch.bincount(bid, minlength=nb).cpu().numpy()
    model.train()
    return float(tot.sum() / cnt.sum()), [float(t / c) if c else float("nan") for t, c in zip(tot, cnt)], cnt


@torch.no_grad()
def diagnostics(model, val_windows, device):
    """Largest attention logit per layer, and output logZ stats, over the first 16 val windows."""
    model.eval()
    attn = [b.attn for b in model.blocks]
    for m in attn:
        m.track, m.max_logit = True, float("-inf")
    w = torch.from_numpy(val_windows[:16]).to(device)
    logits = model(w[:, :-1]).float()
    for m in attn:
        m.track = False
    logz = torch.logsumexp(logits, dim=-1)
    model.train()
    r = lambda v: round(float(v), 4) if math.isfinite(float(v)) else float(v)  # noqa: E731
    r3 = lambda v: round(float(v), 3) if math.isfinite(float(v)) else float(v)  # noqa: E731
    return dict(attn_max=[r3(m.max_logit) for m in attn], logz_mean=r(logz.mean()),
                logz_absmax=r(logz.abs().max()), logit_absmax=r3(logits.abs().max()))


@torch.no_grad()
def branch_contribs(model, x):
    """Each block's total residual contribution on a fixed batch, and the final residual stream."""
    model.eval()
    h = model.emb(x)
    outs = []
    for blk in model.blocks:
        h2 = blk(h, model.cos, model.sin)
        outs.append((h2 - h).float())
        h = h2
    model.train()
    return outs, h.float()


def coherence(d0, d1, x_end):
    """R = |sum_l dh_l|^2 / sum_l |dh_l|^2 per token (1 = layer changes unrelated, L = all aligned)."""
    dh = [b - a for a, b in zip(d0, d1)]
    tot = torch.stack(dh).sum(0)
    num = tot.pow(2).sum(-1).mean().item()
    den = sum(v.pow(2).sum(-1).mean().item() for v in dh)
    per = [v.pow(2).sum(-1).mean().sqrt().item() for v in dh]
    xs = x_end.pow(2).sum(-1).mean().sqrt().item()
    br = sum(v.pow(2).sum(-1).mean().item() for v in d1) ** 0.5
    return dict(R=num / max(den, 1e-30), move=num ** 0.5 / max(xs, 1e-30), dh_rms=sum(per) / len(per),
                stream=xs, branches=br)


@torch.no_grad()
def weight_stats(model, a):
    """Mean largest singular value and RMS entry of the Muon matrices; share of the wd cap; embedding RMS."""
    from muon import is_muon_param
    sig, rms, share = [], [], []
    for n, p in model.named_parameters():
        if is_muon_param(n, p):
            W = p.detach().float().cpu()
            s1 = torch.linalg.matrix_norm(W, ord=2).item()
            sig.append(s1)
            rms.append(W.pow(2).mean().sqrt().item())
            if a.wd > 0:
                share.append(s1 / (0.2 * a.muon_mult * max(W.shape) ** 0.5 / a.wd))
    out = dict(sigma_max=round(float(np.mean(sig)), 5), rms=round(float(np.mean(rms)), 6))
    if share:
        out["cap_share"] = round(float(np.mean(share)), 4)
    emb = [p for n, p in model.named_parameters() if n.startswith("emb")]
    if emb:
        out["emb_rms"] = round(emb[0].detach().float().pow(2).mean().sqrt().item(), 5)
    return out


def knob_dict(a):
    """The training knobs of a run (every flag except logging, speed and file flags), plus the data name."""
    d = {k: v for k, v in vars(a).items() if k not in NON_KNOBS}
    d["data"] = os.path.basename(os.path.normpath(a.data))
    return d


def main(argv=None):
    a = get_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = a.device
    if device == "auto":   # NVIDIA GPU, then Mac GPU, then CPU
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device {device}", flush=True)
    is_cuda = str(device).startswith("cuda")
    if is_cuda:
        nd = a.ns_dtype
        if nd == "auto":
            nd = "bf16" if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8 else "fp16"
        muon_mod.NS_DTYPE = dict(bf16=torch.bfloat16, fp16=torch.float16, fp32=torch.float32)[nd]
    muon_mod.BATCHED = bool(a.muon_batch)
    torch.manual_seed(a.seed)
    t0 = time.time()

    from tokenizers import Tokenizer
    tok = cached(("tok", a.data), lambda: Tokenizer.from_file(os.path.join(a.data, "tokenizer.json")))
    vocab = tok.get_vocab_size()
    data = Data(a.data, a.seq, a.batch, a.seed, a.unique_tokens, a.repeat_shift, a.unique_offset, a.contig)

    # fixed validation windows and their exact UTF-8 byte count (for bits per byte)
    es = a.eval_seq or a.seq
    nwin = max(1, a.eval_tokens // es)
    val_windows = np.stack([data.val[i * es:i * es + es + 1] for i in range(nwin)]).astype(np.int64)
    val_bytes = cached(("vb", a.data, es, nwin), lambda: sum(
        len(tok.decode(w[1:].tolist(), skip_special_tokens=False).encode("utf-8")) for w in val_windows))

    world = None
    if a.facts:
        from facts import FactWorld
        world = FactWorld(tok, a.facts_per_bin, a.facts_kmax, a.facts_start, a.facts_end,
                          a.steps, seed=a.seed)

    lc = None
    if a.curve_points:
        def bands():
            cache = os.path.join(a.band_cache, f"bands_{vocab}_{len(data.train)}.npy") if a.band_cache else ""
            if cache and os.path.exists(cache):
                return np.load(cache)
            band = token_bands(data.train, vocab)
            if cache:
                os.makedirs(a.band_cache, exist_ok=True)
                np.save(cache, band)
            return band
        band = cached(("band", a.data), bands)
        lc = dict(points=curve_steps(a.steps, a.curve_points), step=[], lr_mult=[], val_loss=[], band_loss=[],
                  bands=list(BANDS))
        lc_at = set(lc["points"])

    mvocab = max(vocab, a.pad_vocab)
    model = GPT(mvocab, a.d, a.layers, a.heads, max(a.seq, a.eval_seq), a.ff_mult, bool(a.qk_norm),
                a.res_alpha).to(device)
    if a.unigram_logit:
        cnt = np.bincount(np.asarray(data.train), minlength=mvocab)[:mvocab].astype(np.float64) + 1.0
        ub = torch.tensor(np.log(cnt / cnt.sum()), dtype=torch.float32, device=device)
        model.head.register_forward_hook(lambda mod, inp, out: out + ub.to(out.dtype))
    if a.init_std != 0.02:
        from muon import is_muon_param
        with torch.no_grad():
            for n, p in model.named_parameters():
                if is_muon_param(n, p):
                    p.normal_(0.0, a.init_std)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=device))
    for _ in range(a.skip_batches):
        data.batch_np()
    # --compile: keep one compiled model per architecture in this process and copy the fresh weights into it,
    # so a run with a known architecture skips the ~40 s compile. Same weights, same math as a fresh model.
    fwd = model
    reuse = a.compile and (is_cuda or os.environ.get("RB_REUSE_TEST")) and not a.unigram_logit
    if reuse:
        mkey = ("model", mvocab, a.d, a.layers, a.heads, max(a.seq, a.eval_seq), a.ff_mult, bool(a.qk_norm),
                a.res_alpha, str(device))
        if mkey in _CACHE:
            cm, fwd = _CACHE.pop(mkey)
            cm.load_state_dict(model.state_dict())
            del model
            model = cm
        else:
            fwd = torch.compile(model) if is_cuda else model
            models = [k for k in _CACHE if k[0] == "model"]
            if len(models) >= 6:   # keep at most 6 compiled models on the GPU
                del _CACHE[models[0]]
        _CACHE[mkey] = (model, fwd)   # most recently used last
    elif a.compile and is_cuda:
        fwd = torch.compile(model)
    opts = build_optimizers(model, a.lr, a.emb_lr, a.head_lr, a.wd, momentum=a.momentum,
                            nesterov=bool(a.nesterov), muon_scale=a.muon_scale, muon_mult=a.muon_mult,
                            norm_lr=a.norm_lr)
    dev_type = "cuda" if is_cuda else "cpu" if device == "cpu" else str(device)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(a.autocast)
    scaler = torch.amp.GradScaler("cuda") if (a.autocast == "fp16" and is_cuda) else None

    curve, recent, dropped, diag_rows = [], [], 0, []
    losses, pending, nonfinite_run = [], [], 0
    stop = False

    def flush():
        nonlocal recent, nonfinite_run, stop
        if not pending:
            return
        vals = torch.stack(pending).float().cpu().tolist() if len(pending) > 1 else [pending[0].item()]
        pending.clear()
        for v in vals:
            recent.append(v)
            losses.append(v)
            if scaler is not None:   # fp16: GradScaler skips single overflow steps; stop only on a run of them
                nonfinite_run = 0 if math.isfinite(v) else nonfinite_run + 1
                if nonfinite_run >= 10:
                    stop = True
            elif not math.isfinite(v):
                stop = True
        recent = recent[-20:]

    for step in range(a.steps):
        st = seq_at(step, a)
        buf = data.batch_np(st, a.batch * a.seq // st)
        if world is not None:
            bt = world.step_tokens(step)
            if bt:
                flat = buf.reshape(-1)
                if len(bt) > flat.size:
                    dropped += len(bt) - flat.size
                    bt = bt[:flat.size]
                flat[:len(bt)] = bt
        b = torch.from_numpy(buf).to(device)
        do_diag = a.diag_every and (step + 1) % a.diag_every == 0
        if do_diag:
            dx = torch.from_numpy(val_windows[:8, :-1]).to(device)
            d0, _ = branch_contribs(model, dx)
        if a.accum > 1:
            parts = [p for p in torch.tensor_split(b, a.accum) if len(p)]
            tot = 0.0
            for p in parts:
                with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    lg = fwd(p[:, :-1])
                lp = F.cross_entropy(lg.float().reshape(-1, mvocab), p[:, 1:].reshape(-1),
                                     reduction="sum") / b[:, 1:].numel()
                (scaler.scale(lp) if scaler is not None else lp).backward()
                tot += lp.item()
            loss = torch.tensor(tot)
        else:
            with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = fwd(b[:, :-1])
            logits = logits.float()
            loss = F.cross_entropy(logits.reshape(-1, mvocab), b[:, 1:].reshape(-1))
            obj = loss + a.zloss * torch.logsumexp(logits, dim=-1).pow(2).mean() if a.zloss else loss
            (scaler.scale(obj) if scaler is not None else obj).backward()
        m = lr_mult(step, a)
        if a.mom_warmup > 0:
            ramp = min(1.0, (step + 1) / max(1, round(a.mom_warmup * a.steps)))
            for g in opts[0].param_groups:
                g["momentum"] = a.momentum * ramp
        for name, o in zip(("muon", "adam"), opts):
            mo = m if a.warmup_on in ("all", name) else lr_mult(step, a, warm=False)
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * mo
            if scaler is not None:
                scaler.step(o)
            else:
                o.step()
        if scaler is not None:
            scaler.update()
        for o in opts:
            o.zero_grad(set_to_none=True)
        if do_diag:
            d1, xe = branch_contribs(model, dx)
            dg = coherence(d0, d1, xe)
            dg["step"] = step + 1
            diag_rows.append({k: round(v, 6) if isinstance(v, float) else v for k, v in dg.items()})
        pending.append(loss.detach())
        if a.sync_every <= 1 or (step + 1) % a.sync_every == 0 or step + 1 == a.steps:
            flush()
            if stop:
                break
        if a.eval_every and (step + 1) % a.eval_every == 0 and step + 1 < a.steps:
            vl, _ = evaluate(model, val_windows, val_bytes, device)
            pt = dict(step=step + 1, val_loss=round(vl, 4))
            if world is not None:
                pt["facts_acc"] = world.evaluate(model, device)[0]["acc"]
            curve.append(pt)
        if lc is not None and step + 1 in lc_at:
            vl_all, vl_band, cnt = evaluate_bands(model, val_windows, band, device)
            lc["step"].append(step + 1)
            lc["lr_mult"].append(round(m, 6))
            lc["val_loss"].append(round(vl_all, 5))
            lc["band_loss"].append([round(x, 5) for x in vl_band])
            lc.setdefault("band_share", [round(float(c / cnt.sum()), 5) for c in cnt])
    flush()

    if a.eval_seq:
        vl, bpb, pos = evaluate(model, val_windows, val_bytes, device, per_pos=True)
        cs = np.cumsum(pos)
        ctx = {}
        c = 16
        while c <= len(pos):
            ctx[str(c)] = round(float(cs[c - 1] / c), 5)
            c *= 2
    else:
        vl, bpb = evaluate(model, val_windows, val_bytes, device)
    rep = {}
    if data.unique is not None:   # memorization probe: loss on windows the model trained on
        seen = data.unique[:min(len(data.unique), nwin)].astype(np.int64)
        sl, _ = evaluate(model, seen, val_bytes, device)
        lo = data.offset + data.unique.size       # control: never-seen train windows right after the cap
        k = min(nwin, (len(data.train) - lo) // (a.seq + 1))
        unseen = np.asarray(data.train[lo:lo + k * (a.seq + 1)]).astype(np.int64).reshape(k, a.seq + 1)
        ul, _ = evaluate(model, unseen, val_bytes, device)
        rep = dict(unique_tokens=int(data.unique.size), epochs=round(a.steps * a.batch / len(data.unique), 4),
                   epochs_started=data.epochs_started, seen_loss=round(sl, 5), gap=round(vl - sl, 5),
                   unseen_train_loss=round(ul, 5), gap_train=round(ul - sl, 5))
    gpu = torch.cuda.get_device_name() if is_cuda else device
    row = dict(tag=a.tag, config={k: v for k, v in vars(a).items()
                                  if k not in ("out", "tag", "save", "facts_dump", "device", "threads", "band_cache")},
               vocab=vocab, model_vocab=mvocab, params=model.n_params(False), nonemb_params=model.n_params(True),
               tokens=a.steps * a.batch * a.seq, val_loss=round(vl, 5), val_bpb=round(bpb, 5),
               train_loss=round(float(np.mean(recent)), 5) if recent else float("nan"),
               diverged=not math.isfinite(vl), steps_done=len(losses), device=gpu, **rep)
    if curve:
        curve.append(dict(step=a.steps, val_loss=round(vl, 4)))
        row["curve"] = curve
    if lc is not None:
        del lc["points"]
        row["lc"] = lc
    if diag_rows:
        row["diag_coherence"] = diag_rows
    if a.diag:
        dg = diagnostics(model, val_windows, device)
        tr = np.array_split(np.array(losses), min(32, len(losses)))
        dg["train_trace"] = [round(float(np.mean(c)), 4) for c in tr]
        runmin = np.minimum.accumulate(np.array(losses))
        dg["max_rise"] = round(float(np.nanmax(np.array(losses) - runmin)), 4) if losses else None
        dg["steps_done"] = len(losses)
        row["diag"] = dg
    if a.weight_stats:
        row["weights"] = weight_stats(model, a)
    if a.eval_chunks:
        ntok = nwin * es
        row["chunk_loss"] = {}
        for c in [int(x) for x in a.eval_chunks.split(",")]:
            wc = np.stack([data.val[i * c:i * c + c + 1] for i in range(ntok // c)]).astype(np.int64)
            row["chunk_loss"][str(c)] = round(evaluate(model, wc, 1, device)[0], 5)
    if a.eval_seq:
        row["ctx_loss"] = ctx
        row["pos_loss_log2"] = [round(float(pos[max(0, 2 ** j - 1):2 ** (j + 1) - 1].mean()), 5)
                                for j in range(int(math.log2(len(pos))) + 1) if 2 ** j - 1 < len(pos)]
    if world is not None:
        summary, rows = world.evaluate(model, device)
        row["facts"] = summary
        if dropped:
            row["facts"]["dropped_tokens"] = dropped
        if a.facts_dump:
            with open(a.facts_dump, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    row["seconds"] = round(time.time() - t0, 1)
    row["finished"] = round(time.time(), 1)
    if a.save:
        torch.save(model.state_dict(), a.save)
    line = json.dumps(row)
    print(line)
    if a.out:
        with open(a.out, "a") as f:
            f.write(line + "\n")
    return row


if __name__ == "__main__":
    main()
