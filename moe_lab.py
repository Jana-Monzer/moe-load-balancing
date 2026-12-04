"""
Load balancing in small Mixture-of-Experts language models (COE549 final project).

Re-implements auxiliary-loss-free balancing (Wang et al., 2024) and compares it with no
balancing and with the Switch auxiliary loss (Fedus et al., 2022), computed over the global
batch or per sequence (Qiu et al., 2025). Data: code, math, science and general text.
Each balancing method is trained as a separate model.

Metrics: validation loss per domain, batch and global MaxVio, domain specialization
(normalized mutual information), and balance under a change of the input domain mix.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DOMAINS = ["code", "math", "science", "general"]


# Configuration
@dataclass
class Config:
    # model
    vocab_size: int = 50257
    ctx_len: int = 256
    d_model: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_experts: int = 8
    top_k: int = 2
    d_expert: int = 512
    gate: str = "softmax"
    dropout: float = 0.0

    # balancing
    # "none"          : no balancing
    # "aux"           : Switch auxiliary loss over the global batch
    # "aux_seq"       : same loss per sequence, averaged
    # "lossfree_sign" : b_i += u * sign(Lbar - L_i)
    # "lossfree_prop" : b_i += u * (Lbar - L_i) / Lbar
    balance: str = "lossfree_sign"
    alpha: float = 1e-2
    bias_u: float = 1e-3
    z_loss: float = 0.0

    # training
    batch_size: int = 32
    steps: int = 3000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup: int = 200
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 0
    domain_mix: List[float] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])

    # logging
    log_every: int = 50
    eval_every: int = 500
    eval_batches: int = 20
    save_every: int = 500
    out_dir: str = "runs"
    name: str = ""

    def run_name(self) -> str:
        if self.name:
            return self.name
        tag = {"none": "none", "aux": f"aux_a{self.alpha:g}", "aux_seq": f"auxseq_a{self.alpha:g}",
               "lossfree_sign": f"lfsign_u{self.bias_u:g}", "lossfree_prop": f"lfprop_u{self.bias_u:g}"}[self.balance]
        return f"{tag}_{self.gate}_s{self.seed}"


# Data
class DomainData:
    """Train/val token arrays per domain. Each sequence in a batch comes from one domain."""

    def __init__(self, data_dir: str, ctx_len: int):
        self.ctx = ctx_len
        self.train, self.val = {}, {}
        for d in DOMAINS:
            self.train[d] = np.load(os.path.join(data_dir, f"{d}_train.npy"), mmap_mode="r")
            self.val[d] = np.load(os.path.join(data_dir, f"{d}_val.npy"), mmap_mode="r")

    def _sample(self, arr, n, rng):
        ix = rng.integers(0, len(arr) - self.ctx - 1, size=n)
        x = np.stack([arr[i:i + self.ctx] for i in ix]).astype(np.int64)
        y = np.stack([arr[i + 1:i + 1 + self.ctx] for i in ix]).astype(np.int64)
        return x, y

    def batch(self, split: str, batch_size: int, mix, rng, device):
        """mix: probability of each domain. Returns x, y and the domain of each sequence."""
        src = self.train if split == "train" else self.val
        dom = rng.choice(len(DOMAINS), size=batch_size, p=np.asarray(mix) / np.sum(mix))
        xs, ys = [], []
        for d_idx in range(len(DOMAINS)):
            n = int((dom == d_idx).sum())
            if n:
                x, y = self._sample(src[DOMAINS[d_idx]], n, rng)
                xs.append(x); ys.append(y)
        dom_sorted = np.sort(dom)
        x = torch.from_numpy(np.concatenate(xs)).to(device)
        y = torch.from_numpy(np.concatenate(ys)).to(device)
        return x, y, torch.from_numpy(dom_sorted).to(device)


# Model
class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = cfg.dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.drop if self.training else 0.0)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MoELayer(nn.Module):
    """Sparse MoE feed-forward layer.

    s = W_r x, p = softmax(s) or sigmoid(s)
    selected experts: TopK(p + b, k), with b = 0 unless loss-free balancing is used
    gates: p_i renormalized over the selected experts (b is not used here)
    y = sum_i g_i E_i(x)
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        N, d, h = cfg.n_experts, cfg.d_model, cfg.d_expert
        self.router = nn.Linear(d, N, bias=False)
        # E_i(x) = W2_i gelu(W1_i x), stored as batched tensors
        self.w1 = nn.Parameter(torch.randn(N, d, h) * (1.0 / math.sqrt(d)))
        self.w2 = nn.Parameter(torch.randn(N, h, d) * (1.0 / math.sqrt(h)))
        # buffer, not a parameter, so it gets no gradient
        self.register_buffer("bias", torch.zeros(N))
        self.last = {}

    def forward(self, x, seq_len: int):
        cfg = self.cfg
        BT, d = x.shape
        logits = self.router(x).float()
        if cfg.gate == "softmax":
            probs = logits.softmax(dim=-1)
        else:
            probs = torch.sigmoid(logits)

        # selection (the bias is used only here)
        sel_scores = probs + self.bias if cfg.balance.startswith("lossfree") else probs
        topk_idx = sel_scores.topk(cfg.top_k, dim=-1).indices
        topk_p = probs.gather(1, topk_idx)
        gates = topk_p / (topk_p.sum(dim=-1, keepdim=True) + 1e-9)

        # expert computation
        out = torch.zeros_like(x)
        flat_idx = topk_idx.reshape(-1)
        flat_gate = gates.reshape(-1).to(x.dtype)
        tok = torch.arange(BT, device=x.device).repeat_interleave(cfg.top_k)
        for e in range(cfg.n_experts):
            m = flat_idx == e
            if m.any():
                t = tok[m]
                hdn = F.gelu(x[t] @ self.w1[e].to(x.dtype))
                out.index_add_(0, t, ((hdn @ self.w2[e].to(x.dtype)) * flat_gate[m, None]).to(out.dtype))

        # routing statistics
        N = cfg.n_experts
        load = torch.bincount(flat_idx, minlength=N).float()
        self.last = {"topk_idx": topk_idx.detach(), "load": load.detach()}

        # auxiliary losses
        aux = x.new_zeros((), dtype=torch.float32)
        if cfg.balance in ("aux", "aux_seq"):
            # P_i uses affinities normalized over experts
            pn = probs / probs.sum(dim=-1, keepdim=True)
            onehot = F.one_hot(topk_idx, N).sum(dim=1).float()
            if cfg.balance == "aux":
                f = onehot.mean(0) / cfg.top_k
                P = pn.mean(0)
                aux = cfg.alpha * N * (f * P).sum()
            else:
                S = BT // seq_len
                f = onehot.view(S, seq_len, N).mean(1) / cfg.top_k
                P = pn.view(S, seq_len, N).mean(1)
                aux = cfg.alpha * N * (f * P).sum(-1).mean()
        if cfg.z_loss > 0:
            aux = aux + cfg.z_loss * (torch.logsumexp(logits, dim=-1) ** 2).mean()
        return out, aux

    @torch.no_grad()
    def update_bias(self):
        """Moves each bias against the load of the previous batch (Wang et al.)."""
        cfg = self.cfg
        if not cfg.balance.startswith("lossfree") or "load" not in self.last:
            return
        load = self.last["load"]
        err = load.mean() - load
        if cfg.balance == "lossfree_sign":
            self.bias += cfg.bias_u * torch.sign(err)
        else:
            self.bias += cfg.bias_u * err / (load.mean() + 1e-9)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.moe = MoELayer(cfg)

    def forward(self, x):
        B, T, C = x.shape
        x = x + self.attn(self.ln1(x))
        y, aux = self.moe(self.ln2(x).reshape(B * T, C), seq_len=T)
        return x + y.view(B, T, C), aux


class MoEGPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.ctx_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        aux_total = x.new_zeros((), dtype=torch.float32)
        for blk in self.blocks:
            x, aux = blk(x)
            aux_total = aux_total + aux
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1),
                                   reduction="none").view(B, T)
        return logits, loss, aux_total

    def moe_layers(self):
        return [b.moe for b in self.blocks]

    def update_biases(self):
        for m in self.moe_layers():
            m.update_bias()

    def n_params(self):
        total = sum(p.numel() for p in self.parameters())
        expert = sum(m.w1.numel() + m.w2.numel() for m in self.moe_layers())
        active = total - expert + expert * self.cfg.top_k // self.cfg.n_experts
        return total, active


# Metrics
def maxvio(load: torch.Tensor) -> float:
    """MaxVio = (max_i L_i - Lbar) / Lbar."""
    m = load.mean()
    return float((load.max() - m) / (m + 1e-9))


CAPACITY_FACTORS = (1.0, 1.25, 1.5)


def dropped_fraction(load: torch.Tensor, capacity_factor: float) -> float:
    """Fraction of token slots above a buffer of capacity_factor * fair share per expert.
    Nothing is dropped in our models; this estimates the cost of imbalance under a capacity limit."""
    cap = capacity_factor * float(load.mean())
    return float(torch.clamp(load - cap, min=0).sum() / (load.sum() + 1e-9))


def mutual_information(counts: np.ndarray) -> Dict[str, float]:
    """counts[d, e]: token slots of domain d routed to expert e. Returns I(D;E) / H(D)."""
    p = counts / max(counts.sum(), 1)
    pd = p.sum(1, keepdims=True)
    pe = p.sum(0, keepdims=True)
    nz = p > 0
    mi = float((p[nz] * np.log2(p[nz] / (pd @ pe)[nz])).sum())
    hd = float(-(pd[pd > 0] * np.log2(pd[pd > 0])).sum())
    return {"mi_bits": mi, "mi_norm": mi / hd if hd > 0 else 0.0}


@torch.no_grad()
def evaluate(model: MoEGPT, data: DomainData, cfg: Config, device, n_batches=None, seed=1234):
    """Per-domain validation loss, global MaxVio, dead experts and specialization."""
    model.eval()
    n_batches = n_batches or cfg.eval_batches
    rng = np.random.default_rng(seed)
    L, N = cfg.n_layer, cfg.n_experts
    counts = np.zeros((L, len(DOMAINS), N))
    loss_sum = np.zeros(len(DOMAINS)); tok_sum = np.zeros(len(DOMAINS))
    batch_maxvio = []
    for d_idx in range(len(DOMAINS)):
        mix = np.eye(len(DOMAINS))[d_idx]
        for _ in range(n_batches):
            x, y, dom = data.batch("val", cfg.batch_size, mix, rng, device)
            with autocast_ctx(device):
                _, loss, _ = model(x, y)
            loss_sum[d_idx] += float(loss.sum()); tok_sum[d_idx] += loss.numel()
            for l, m in enumerate(model.moe_layers()):
                counts[l, d_idx] += m.last["load"].cpu().numpy()
    # balanced-mix batches for batch-level MaxVio at inference
    for _ in range(n_batches):
        x, y, _ = data.batch("val", cfg.batch_size, [0.25] * 4, rng, device)
        with autocast_ctx(device):
            model(x, y)
        batch_maxvio.append(np.mean([maxvio(m.last["load"]) for m in model.moe_layers()]))
    model.train()

    val_loss = loss_sum / tok_sum
    glob_load = counts.sum(1)
    glob_mv = [maxvio(torch.tensor(g)) for g in glob_load]
    dead = [(g < 0.1 * g.mean()).sum() / N for g in glob_load]
    mi = [mutual_information(counts[l]) for l in range(L)]
    return {
        "val_loss": {d: float(v) for d, v in zip(DOMAINS, val_loss)},
        "val_loss_avg": float(val_loss.mean()),
        "val_ppl": {d: float(math.exp(v)) for d, v in zip(DOMAINS, val_loss)},
        "maxvio_global": float(np.mean(glob_mv)),
        "maxvio_global_per_layer": [float(v) for v in glob_mv],
        "maxvio_batch_eval": float(np.mean(batch_maxvio)),
        "dead_expert_frac": float(np.mean(dead)),
        "spec_mi_norm": float(np.mean([m["mi_norm"] for m in mi])),
        "spec_mi_norm_per_layer": [m["mi_norm"] for m in mi],
        "domain_expert_counts": counts.tolist(),
    }


@torch.no_grad()
def shift_test(model: MoEGPT, data: DomainData, cfg: Config, device, phases=None,
               windows_per_phase: int = 20, adapt_bias: bool = False, seed=777):
    """Frozen model on a stream whose domain mix changes between phases; records MaxVio per batch.
    With adapt_bias=True the loss-free bias update stays on during inference."""
    model.eval()
    rng = np.random.default_rng(seed)
    phases = phases or [("balanced", [0.25, 0.25, 0.25, 0.25]),
                        ("math-heavy", [0.05, 0.85, 0.05, 0.05]),
                        ("code-heavy", [0.85, 0.05, 0.05, 0.05])]
    saved = [m.bias.clone() for m in model.moe_layers()]
    trace = []
    for name, mix in phases:
        for w in range(windows_per_phase):
            x, y, _ = data.batch("val", cfg.batch_size, mix, rng, device)
            with autocast_ctx(device):
                _, loss, _ = model(x, y)
            mv = [maxvio(m.last["load"]) for m in model.moe_layers()]
            rec = {"phase": name, "window": len(trace), "maxvio": float(np.mean(mv)),
                   "maxvio_worst_layer": float(np.max(mv)), "loss": float(loss.mean())}
            for c in CAPACITY_FACTORS:
                rec[f"drop_c{c:g}"] = float(np.mean([dropped_fraction(m.last["load"], c)
                                                     for m in model.moe_layers()]))
            trace.append(rec)
            if adapt_bias:
                model.update_biases()
    for m, b in zip(model.moe_layers(), saved):
        m.bias.copy_(b)
    model.train()
    return trace


# Training
def autocast_ctx(device):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.float16)
    return torch.autocast("cpu", enabled=False)


def lr_at(step, cfg: Config):
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    prog = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * min(1.0, prog)))


def train(cfg: Config, data: DomainData, device="cuda", verbose=True):
    """Trains one model. Resumes from the last checkpoint in out_dir/run_name."""
    run_dir = os.path.join(cfg.out_dir, cfg.run_name())
    os.makedirs(run_dir, exist_ok=True)
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    final_path = os.path.join(run_dir, "final_metrics.json")
    if os.path.exists(final_path):
        if verbose:
            print(f"[skip] {cfg.run_name()} already finished")
        return json.load(open(final_path))

    torch.manual_seed(cfg.seed)
    model = MoEGPT(cfg).to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.95))
    use_scaler = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    log, evals, start = [], [], 0
    rng = np.random.default_rng(cfg.seed)

    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        log, evals, start = st["log"], st["evals"], st["step"]
        rng = np.random.default_rng(cfg.seed + start)
        if verbose:
            print(f"[resume] {cfg.run_name()} from step {start}")

    total, active = model.n_params()
    if verbose and start == 0:
        print(f"[train] {cfg.run_name()} | params total {total/1e6:.1f}M, active {active/1e6:.1f}M")
    t0 = time.time()
    for step in range(start, cfg.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, y, dom = data.batch("train", cfg.batch_size, cfg.domain_mix, rng, device)
        with autocast_ctx(device):
            _, loss, aux = model(x, y)
            lm = loss.mean()
            total_loss = lm + aux
        opt.zero_grad(set_to_none=True)
        scaler.scale(total_loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt); scaler.update()
        model.update_biases()

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            mvs = [maxvio(m.last["load"]) for m in model.moe_layers()]
            rec = {"step": step, "lm_loss": float(lm.detach()), "aux": float(aux.detach()),
                   "maxvio_batch": float(np.mean(mvs)), "maxvio_batch_worst": float(np.max(mvs)),
                   "load_layer0": model.moe_layers()[0].last["load"].tolist(),
                   "bias_layer0": model.moe_layers()[0].bias.tolist(),
                   "time": time.time() - t0}
            log.append(rec)
            if verbose:
                print(f"  step {step:5d} | lm {rec['lm_loss']:.3f} | aux {rec['aux']:.4f} | "
                      f"MaxVio(batch) {rec['maxvio_batch']:.2f} | {rec['time']:.0f}s")
        if (step + 1) % cfg.eval_every == 0 or step == cfg.steps - 1:
            ev = evaluate(model, data, cfg, device)
            ev["step"] = step + 1
            evals.append({k: v for k, v in ev.items() if k != "domain_expert_counts"})
            if verbose:
                print(f"  [eval] val loss {ev['val_loss_avg']:.3f} | MaxVio(global) "
                      f"{ev['maxvio_global']:.2f} | dead {ev['dead_expert_frac']:.2f} | "
                      f"spec MI {ev['spec_mi_norm']:.3f}")
        if (step + 1) % cfg.save_every == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "log": log,
                        "evals": evals, "step": step + 1, "cfg": asdict(cfg)}, ckpt_path)

    final = evaluate(model, data, cfg, device)
    final["shift_frozen"] = shift_test(model, data, cfg, device, adapt_bias=False)
    if cfg.balance.startswith("lossfree"):
        final["shift_adaptive"] = shift_test(model, data, cfg, device, adapt_bias=True)
    final.update({"cfg": asdict(cfg), "params_total": total, "params_active": active,
                  "train_time_s": time.time() - t0})
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg)}, os.path.join(run_dir, "model.pt"))
    json.dump({"log": log, "evals": evals}, open(os.path.join(run_dir, "train_log.json"), "w"))
    json.dump(final, open(final_path, "w"))
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return final


def load_model(run_dir: str, device="cpu") -> MoEGPT:
    st = torch.load(os.path.join(run_dir, "model.pt"), map_location=device, weights_only=False)
    model = MoEGPT(Config(**st["cfg"])).to(device)
    model.load_state_dict(st["model"])
    model.eval()
    return model


@torch.no_grad()
def route_text(model: MoEGPT, token_ids: List[int], device="cpu") -> np.ndarray:
    """Expert usage per layer for one text (fraction of token slots)."""
    ids = torch.tensor(token_ids[-model.cfg.ctx_len:], device=device)[None]
    model(ids)
    out = np.stack([m.last["load"].cpu().numpy() for m in model.moe_layers()])
    return out / out.sum(1, keepdims=True)


# Data preparation (real data, run once in Colab)
DATA_SOURCES = {
    # per domain: candidate (dataset, config, split, text fn); the first that loads is used
    "general": [("Salesforce/wikitext", "wikitext-103-raw-v1", "train", lambda r: r["text"])],
    "code": [("codeparrot/codeparrot-clean-valid", None, "train", lambda r: r["content"]),
             ("bigcode/the-stack-smol", "data/python", "train", lambda r: r["content"])],
    "math": [("open-web-math/open-web-math", None, "train", lambda r: r["text"]),
             ("openai/gsm8k", "main", "train", lambda r: r["question"] + "\n" + r["answer"])],
    "science": [("ccdv/arxiv-summarization", None, "train", lambda r: r["abstract"]),
                ("allenai/sciq", None, "train", lambda r: r["support"] + "\n" + r["question"])],
}


def prepare_data(data_dir: str, train_tokens: int = 8_000_000, val_tokens: int = 300_000):
    """Downloads and tokenizes each domain (GPT-2 tokenizer); saves {domain}_train/val.npy."""
    import tiktoken
    from datasets import load_dataset
    enc = tiktoken.get_encoding("gpt2")
    os.makedirs(data_dir, exist_ok=True)
    report = {}
    for dom, sources in DATA_SOURCES.items():
        if os.path.exists(os.path.join(data_dir, f"{dom}_train.npy")):
            print(f"[data] {dom}: already prepared"); continue
        need = train_tokens + val_tokens
        for name, conf, split, fn in sources:
            try:
                ds = load_dataset(name, conf, split=split, streaming=True)
                toks = []
                n = 0
                for r in ds:
                    t = fn(r)
                    if not t or len(t.strip()) < 20:
                        continue
                    ids = enc.encode_ordinary(t) + [enc.eot_token]
                    toks.append(np.asarray(ids, dtype=np.uint16)); n += len(ids)
                    if n >= need:
                        break
                arr = np.concatenate(toks)
                if len(arr) < 0.5 * need:
                    print(f"[data] {dom}: {name} gave only {len(arr):,} tokens (using it anyway)")
                v = min(val_tokens, len(arr) // 10)
                np.save(os.path.join(data_dir, f"{dom}_val.npy"), arr[:v])
                np.save(os.path.join(data_dir, f"{dom}_train.npy"), arr[v:])
                report[dom] = {"source": name, "tokens": int(len(arr))}
                print(f"[data] {dom}: {name} -> {len(arr):,} tokens")
                break
            except Exception as e:
                print(f"[data] {dom}: {name} failed ({type(e).__name__}: {str(e)[:120]})")
        else:
            raise RuntimeError(f"No data source worked for domain '{dom}'.")
    json.dump(report, open(os.path.join(data_dir, "sources.json"), "w"), indent=1)
    return report


def make_synthetic_data(data_dir: str, vocab=512, n_train=200_000, n_val=20_000, seed=0):
    """Small synthetic 4-domain corpus for testing (Markov chains, partly shared vocabulary)."""
    rng = np.random.default_rng(seed)
    os.makedirs(data_dir, exist_ok=True)
    for i, dom in enumerate(DOMAINS):
        lo = i * vocab // 8
        sub = np.arange(lo, lo + vocab // 2)
        T = rng.dirichlet(np.ones(len(sub)) * 0.1, size=len(sub))
        seq = np.empty(n_train + n_val, dtype=np.uint16)
        s = 0
        for t in range(len(seq)):
            s = rng.choice(len(sub), p=T[s]); seq[t] = sub[s]
        np.save(os.path.join(data_dir, f"{dom}_train.npy"), seq[:n_train])
        np.save(os.path.join(data_dir, f"{dom}_val.npy"), seq[n_train:])


def adapt_experiment(runs_dir, data_dir, out_path, step_sizes=(0.001, 0.01, 0.05),
                     prefix="lfsign_u0.001_softmax_s", device=None):
    """Shift stream with the bias update kept on at inference, for several step sizes.
    Averaged over the seeds of the loss-free model. Saves {label: mean MaxVio per batch}."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dirs = sorted(d for d in os.listdir(runs_dir) if d.startswith(prefix)
                  and os.path.exists(os.path.join(runs_dir, d, "model.pt")))
    if not dirs:
        raise RuntimeError(f"no runs starting with {prefix} in {runs_dir}")
    data = None
    curves = {"frozen (as deployed)": []}
    curves.update({f"bias keeps adapting, u={u:g}": [] for u in step_sizes})
    losses = {k: [] for k in curves}
    drops = {k: [] for k in curves}
    phases = None
    for d in dirs:
        model = load_model(os.path.join(runs_dir, d), device)
        data = data or DomainData(data_dir, model.cfg.ctx_len)
        tr = shift_test(model, data, model.cfg, device, adapt_bias=False)
        phases = [{"phase": w["phase"]} for w in tr]
        curves["frozen (as deployed)"].append([w["maxvio"] for w in tr])
        losses["frozen (as deployed)"].append([w["loss"] for w in tr])
        drops["frozen (as deployed)"].append([w["drop_c1.25"] for w in tr])
        u0 = model.cfg.bias_u
        for u in step_sizes:
            model.cfg.bias_u = u
            tr = shift_test(model, data, model.cfg, device, adapt_bias=True)
            curves[f"bias keeps adapting, u={u:g}"].append([w["maxvio"] for w in tr])
            losses[f"bias keeps adapting, u={u:g}"].append([w["loss"] for w in tr])
            drops[f"bias keeps adapting, u={u:g}"].append([w["drop_c1.25"] for w in tr])
        model.cfg.bias_u = u0
        print(f"[adapt] {d} done")
    res = {k: np.mean(v, 0).tolist() for k, v in curves.items()}
    w = len(phases) // 3
    print("MaxVio (lower = more balanced) | LM loss in brackets (does adapting hurt quality?)")
    for k, v in res.items():
        L = np.mean(losses[k], 0)
        print(f"  {k:32s} | before {np.mean(v[:w]):.2f} [{L[:w].mean():.3f}] | math-heavy "
              f"{np.mean(v[w:2*w]):.2f} [{L[w:2*w].mean():.3f}] | code-heavy {np.mean(v[2*w:]):.2f} "
              f"[{L[2*w:].mean():.3f}]")
    res["_phases"] = phases
    json.dump({k: np.mean(v, 0).tolist() for k, v in losses.items()},
              open(out_path.replace(".json", "_loss.json"), "w"))
    json.dump({k: np.mean(v, 0).tolist() for k, v in drops.items()},
              open(out_path.replace(".json", "_drop.json"), "w"))
    print("Would-be dropped tokens at capacity factor 1.25 (% of token-slots):")
    for k, v in drops.items():
        D = np.mean(v, 0) * 100
        print(f"  {k:32s} | before {D[:w].mean():5.1f}% | math-heavy {D[w:2*w].mean():5.1f}% "
              f"| code-heavy {D[2*w:].mean():5.1f}%")
    json.dump(res, open(out_path, "w"))
    return res


KEY_PREFIXES = [("No balancing", "none_softmax_s"), ("Aux loss α=0.01", "aux_a0.01_softmax_s"),
                ("Aux loss α=0.1", "aux_a0.1_softmax_s"), ("Aux loss per-seq α=0.01", "auxseq_a0.01_softmax_s"),
                ("Loss-free sign u=0.001", "lfsign_u0.001_softmax_s"), ("Loss-free prop u=0.001", "lfprop_u0.001_softmax_s")]


def capacity_experiment(runs_dir, data_dir, out_path, adapt_u=0.01, device=None):
    """Would-be dropped slots at capacity factors 1.0, 1.25 and 1.5 on the shift stream, for every
    method and for the loss-free model with an adapting bias. Mean over seeds, saved as JSON."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows = [(lab, pre, False) for lab, pre in KEY_PREFIXES] + \
           [(f"Loss-free sign + adapting at inference (u={adapt_u:g})", "lfsign_u0.001_softmax_s", True)]
    data, out = None, {}
    for lab, pre, adapt in rows:
        dirs = sorted(d for d in os.listdir(runs_dir) if d.startswith(pre)
                      and os.path.exists(os.path.join(runs_dir, d, "model.pt")))
        if not dirs:
            print(f"[capacity] skip {lab}: no runs"); continue
        per_seed = []
        for d in dirs:
            model = load_model(os.path.join(runs_dir, d), device)
            data = data or DomainData(data_dir, model.cfg.ctx_len)
            u0 = model.cfg.bias_u
            if adapt:
                model.cfg.bias_u = adapt_u
            per_seed.append(shift_test(model, data, model.cfg, device, adapt_bias=adapt))
            model.cfg.bias_u = u0
        phases = list(dict.fromkeys(w["phase"] for w in per_seed[0]))
        res = {}
        for ph in phases:
            idx = [i for i, w in enumerate(per_seed[0]) if w["phase"] == ph]
            res[ph] = {key: float(np.mean([[tr[i][key] for i in idx] for tr in per_seed]))
                       for key in ["maxvio", "loss"] + [f"drop_c{c:g}" for c in CAPACITY_FACTORS]}
        out[lab] = res
        print(f"[capacity] {lab}: " + " | ".join(
            f"{ph} drop@1.25 {res[ph]['drop_c1.25']*100:4.1f}%" for ph in phases))
    json.dump(out, open(out_path, "w"), indent=1)
    return out