#!/usr/bin/env python3
"""
ScAGI Counts-Chat v6 (SGC6) — Matched-Budget NeuralOnly vs Jointly-Trained Count-Residual Trainer & Quantizer
=============================================================================================================
Trains TWO identically-sized, identically-seeded, identically-budgeted 9.81M Gated-Dyadic + RoPE Attention
models on our idle local RTX 2060 (6 GB) over the strictly leak-free chat + instruction corpus:
  1. ScAGI-Chat-10M-NeuralOnly  (ZERO counts, pure neural matched control)
  2. ScAGI-SGC6-CountRes-10M    (Jointly-trained Count-Residual Logit Fusion with strict 2-fold
                                 out-of-fold Top-16 AGI Counts + learned hidden-state trust gate +
                                 meta-episodic zero-backprop continual learning!)

Evaluates BOTH FP32 and exported Q4_0-g32 (.sgm6, ~5.3 MiB) checkpoints strictly on:
  - Validation splits: val_everyday (120 convs) + val_oasst (200 turns)
  - FROZEN TEST SPLIT: everyday_test (119 convs, exact 17,122 tokens / 58,481 bytes — apples-to-apples
                       with SGC4 1.7081 bpb / 57.04 PPL and SGC5 1.2455 bpb / 19.08 PPL!)
"""
import hashlib
import json
import math
import pathlib
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6")
DATA = ROOT / "data"
PACKED = DATA / "packed"
ART = ROOT / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

V = 4096
EOS = 4095
SEQ_LEN = 256
TOP_K_SPARSE = 16
LLR_MAX = 8.0
LLR_INV_SCALE = LLR_MAX / 255.0

CFG = dict(
    vocab_size=V,
    n_layers=8,
    d_model=288,
    n_heads=9,      # d_head = 32
    d_dyadic=96,    # multiple of 32
    d_ff=768,       # multiple of 32
    max_seq=SEQ_LEN,
    rope_theta=10000.0,
    rms_eps=1e-5,
    gate_hidden=32,
    g_mlp_max=2.0,
    g_tot_max=2.5,
)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * w


def precompute_rope(max_seq: int, d_head: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
    t = torch.arange(max_seq, dtype=torch.float32)
    ang = torch.outer(t, freqs)  # [T, d_head/2]
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, d_head], cos/sin: [T, d_head/2]
    T = x.size(2)
    c = cos[:T].view(1, 1, T, -1).to(x.dtype)
    s = sin[:T].view(1, 1, T, -1).to(x.dtype)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    out0 = x0 * c - x1 * s
    out1 = x0 * s + x1 * c
    return torch.stack((out0, out1), dim=-1).flatten(-2)


class DyadicAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_dyadic: int, d_ff: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_dyadic = d_dyadic

        self.ln1 = nn.Parameter(torch.ones(d_model))
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        # Scott's V6 Gated-Dyadic Dual-Timescale Mixer (parallel Toeplitz in training, O(1) EMA in inference!)
        self.wd_in = nn.Linear(d_model, d_dyadic, bias=False)
        self.wd_gate = nn.Linear(d_model, d_dyadic, bias=False)
        self.wd_out = nn.Linear(d_dyadic, d_model, bias=False)
        # Initialize fast decay ~0.35..0.75, slow decay ~0.90..0.985
        self.a_fast = nn.Parameter(torch.linspace(-0.5, 1.2, d_dyadic))
        self.a_slow = nn.Parameter(torch.linspace(-0.5, 2.0, d_dyadic))
        self.mix_fs = nn.Parameter(torch.zeros(d_dyadic))

        self.ln2 = nn.Parameter(torch.ones(d_model))
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def _causal_ema_parallel(self, u: torch.Tensor, alpha: torch.Tensor, diff_mat: torch.Tensor, tril_mask: torch.Tensor) -> torch.Tensor:
        # u: [B, T, R], alpha: [R] in (0, 1)
        # Exact parallel equivalent of s_t = alpha * s_{t-1} + (1 - alpha) * u_t with s_{-1} = 0!
        # K[r, t, j] = (1 - alpha[r]) * alpha[r]^(t - j) for t >= j else 0
        T = u.size(1)
        af = alpha.float().clamp(1e-4, 0.996)  # [R]
        log_a = torch.log(af).view(-1, 1, 1)    # [R, 1, 1]
        d = diff_mat[:T, :T].unsqueeze(0)       # [1, T, T]
        m = tril_mask[:T, :T].unsqueeze(0)      # [1, T, T]
        K = torch.exp(log_a * d) * (1.0 - af).view(-1, 1, 1) * m  # [R, T, T] fp32
        # u: [B, T, R] -> [B, R, T] @ [R, T, T]^T? K[r, t, j] sums over j: out[b, r, t] = sum_j K[r, t, j] * u[b, r, j]
        u_brj = u.float().permute(0, 2, 1)      # [B, R, T]
        out_brt = torch.einsum("rtj,brj->brt", K, u_brj)
        return out_brt.permute(0, 2, 1).to(u.dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, diff_mat: torch.Tensor, tril_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        xn = rms_norm(x, self.ln1)

        # 1. Causal RoPE Attention
        q = self.wq(xn).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.wk(xn).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.wv(xn).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o_attn = self.wo(attn.transpose(1, 2).contiguous().view(B, T, D))

        # 2. Gated-Dyadic Dual-Timescale Mixer
        u = self.wd_in(xn)
        g = torch.sigmoid(self.wd_gate(xn))
        alpha_f = torch.sigmoid(self.a_fast) * 0.85
        alpha_s = 0.85 + 0.145 * torch.sigmoid(self.a_slow)
        sf = self._causal_ema_parallel(u, alpha_f, diff_mat, tril_mask)
        ss = self._causal_ema_parallel(u, alpha_s, diff_mat, tril_mask)
        wfs = torch.sigmoid(self.mix_fs).to(u.dtype).view(1, 1, -1)
        o_dyad = self.wd_out(g * (wfs * sf + (1.0 - wfs) * ss))

        x = x + o_attn + o_dyad

        # 3. SwiGLU FFN
        xf = rms_norm(x, self.ln2)
        x = x + self.w2(F.silu(self.w1(xf)) * self.w3(xf))
        return x


class ScagiSgc6Model(nn.Module):
    def __init__(self, use_counts: bool = True):
        super().__init__()
        self.use_counts = use_counts
        D = CFG["d_model"]
        self.wte = nn.Embedding(CFG["vocab_size"], D)
        self.blocks = nn.ModuleList([
            DyadicAttnBlock(D, CFG["n_heads"], CFG["d_dyadic"], CFG["d_ff"])
            for _ in range(CFG["n_layers"])
        ])
        self.ln_f = nn.Parameter(torch.ones(D))

        if use_counts:
            # Tiny 9.6K-param SGC6 Count-Residual Hidden-State Trust Gate (FP32 exact!)
            self.gate_w1 = nn.Linear(D + 6, CFG["gate_hidden"], bias=True)
            self.gate_w2 = nn.Linear(CFG["gate_hidden"], 1, bias=True)
            # Learned positive episodic boost weight (softplus(ep_raw) >= 0)
            self.ep_raw = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        else:
            self.gate_w1 = None
            self.gate_w2 = None
            self.ep_raw = None

        cos, sin = precompute_rope(CFG["max_seq"], D // CFG["n_heads"], CFG["rope_theta"])
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        idx = torch.arange(CFG["max_seq"], dtype=torch.float32)
        diff = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(min=0.0)
        tril = torch.tril(torch.ones(CFG["max_seq"], CFG["max_seq"], dtype=torch.float32))
        self.register_buffer("diff_mat", diff, persistent=False)
        self.register_buffer("tril_mask", tril, persistent=False)
        self._init_weights()

    def _init_weights(self):
        std_out = 0.02 / math.sqrt(2.0 * CFG["n_layers"])
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            for m in (blk.wq, blk.wk, blk.wv, blk.wd_in, blk.wd_gate, blk.w1, blk.w3):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            for m in (blk.wo, blk.wd_out, blk.w2):
                nn.init.normal_(m.weight, mean=0.0, std=std_out)
        if self.use_counts:
            nn.init.normal_(self.gate_w1.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.gate_w1.bias)
            nn.init.normal_(self.gate_w2.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.gate_w2.bias, -0.8)  # initial gate ~0.62

    def compute_gate(self, h: torch.Tensor, c_feats: torch.Tensor) -> torch.Tensor:
        # Always run tiny gate in FP32 for exact Rattle / C11 / JS parity!
        gin = torch.cat([h.float(), c_feats.float()], dim=-1)
        g_mlp = CFG["g_mlp_max"] * torch.sigmoid(self.gate_w2(F.silu(self.gate_w1(gin))))
        g_ep = F.softplus(self.ep_raw.float()) * c_feats[..., 5:6].float()
        return torch.clamp(g_mlp + g_ep, 0.0, CFG["g_tot_max"])

    def forward(self, input_ids: torch.Tensor, cnt_ids=None, cnt_llr=None, cnt_feats=None, return_gate: bool = False):
        x = self.wte(input_ids)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin, self.diff_mat, self.tril_mask)
        h = rms_norm(x, self.ln_f)
        logits = F.linear(h, self.wte.weight)  # tied LM head!
        g_tot = None
        if self.use_counts and cnt_ids is not None:
            g_tot = self.compute_gate(h, cnt_feats)  # [B, T, 1] fp32
            boost = (g_tot * cnt_llr.float()).to(logits.dtype)
            logits = logits.scatter_add(dim=-1, index=cnt_ids, src=boost)
        if return_gate:
            return logits, g_tot
        return logits


def verify_ema_equivalence():
    """Sanity unit test: verify parallel Toeplitz EMA == sequential O(1) recurrence to <1e-5!"""
    blk = DyadicAttnBlock(288, 9, 96, 768)
    idx = torch.arange(32, dtype=torch.float32)
    diff = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(min=0.0)
    tril = torch.tril(torch.ones(32, 32, dtype=torch.float32))
    u = torch.randn(2, 32, 96)
    alpha = torch.sigmoid(blk.a_fast) * 0.85
    y_par = blk._causal_ema_parallel(u, alpha, diff, tril)
    s = torch.zeros(2, 96)
    ys = []
    for t in range(32):
        s = alpha * s + (1.0 - alpha) * u[:, t, :]
        ys.append(s)
    y_seq = torch.stack(ys, dim=1)
    max_diff = float((y_par - y_seq).abs().max().item())
    assert max_diff < 1e-5, f"EMA mismatch: {max_diff}"
    print(f"[OK] Dyadic parallel Toeplitz == O(1) recurrence exact check: max_abs_diff = {max_diff:.2e}")


# ---------- Q4_0-g32 Quantization & SGM6 Export (Exact Match with Browser JS / C11 / Rattle!) ----------
def quantize_q4_0_g32(w_np: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Symmetric int4[-8..7] group-32 quantization with float16 group scales + exact dequantized array."""
    orig_shape = w_np.shape
    rows, cols = w_np.reshape(-1, w_np.shape[-1]).shape
    assert cols % 32 == 0, f"cols {cols} not divisible by 32"
    wf = w_np.astype(np.float32).reshape(rows, cols // 32, 32)
    amax = np.max(np.abs(wf), axis=-1, keepdims=True)  # [rows, ng, 1]
    scale = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float16)
    scale_f32 = scale.astype(np.float32)
    q = np.clip(np.round(wf / scale_f32), -8, 7).astype(np.int8)  # [rows, ng, 32]
    # Pack pairs of nibbles (lo = q[2i]+8, hi = q[2i+1]+8) into 16 uint8 bytes per group
    u = (q + 8).astype(np.uint8)
    packed = (u[..., 0::2] | (u[..., 1::2] << 4)).astype(np.uint8)  # [rows, ng, 16]
    # Interleave per group: 2B fp16 scale + 16B packed nibbles = 18B per 32 weights
    sc_bytes = scale.reshape(rows, cols // 32, 1).view(np.uint8)  # [rows, ng, 2]
    combined = np.concatenate([sc_bytes, packed], axis=-1)        # [rows, ng, 18]
    # Exact dequantized float32 weights for matched quantized PyTorch evaluation!
    deq = (q.astype(np.float32) * scale_f32).reshape(orig_shape)
    return combined.tobytes(), deq


def export_sgm6_and_dequantize(model: ScagiSgc6Model, out_path: pathlib.Path) -> tuple[ScagiSgc6Model, dict]:
    """Exports model to compact Q4_0-g32 .sgm6 binary AND returns an exact dequantized copy for honest Q4 eval."""
    q_model = ScagiSgc6Model(use_counts=model.use_counts)
    q_model.load_state_dict(model.state_dict())

    buf = bytearray()
    # 32-byte header
    buf += struct.pack(
        "<4sHHHHHHHHHHHH",
        b"SGM6", 1,
        CFG["vocab_size"], CFG["n_layers"], CFG["d_model"], CFG["n_heads"],
        CFG["d_dyadic"], CFG["d_ff"], CFG["max_seq"],
        1 if model.use_counts else 0,
        CFG["gate_hidden"],
        0, 0,
    )
    assert len(buf) == 28
    buf += struct.pack("<f", CFG["rope_theta"])  # 32 bytes total header!

    def pack_q4(param: torch.Tensor):
        b, deq = quantize_q4_0_g32(param.detach().cpu().numpy())
        buf.extend(b)
        param.data.copy_(torch.from_numpy(deq))

    def pack_f32(param: torch.Tensor):
        arr = param.detach().cpu().numpy().astype(np.float32)
        buf.extend(arr.tobytes())
        param.data.copy_(torch.from_numpy(arr))

    # Tied wte [V, D]
    pack_q4(q_model.wte.weight)

    # Layers
    for blk in q_model.blocks:
        pack_f32(blk.ln1)
        pack_q4(blk.wq.weight)
        pack_q4(blk.wk.weight)
        pack_q4(blk.wv.weight)
        pack_q4(blk.wo.weight)
        pack_q4(blk.wd_in.weight)
        pack_q4(blk.wd_gate.weight)
        pack_q4(blk.wd_out.weight)
        pack_f32(blk.a_fast)
        pack_f32(blk.a_slow)
        pack_f32(blk.mix_fs)
        pack_f32(blk.ln2)
        pack_q4(blk.w1.weight)
        pack_q4(blk.w3.weight)
        pack_q4(blk.w2.weight)

    pack_f32(q_model.ln_f)

    if q_model.use_counts:
        pack_f32(q_model.gate_w1.weight)
        pack_f32(q_model.gate_w1.bias)
        pack_f32(q_model.gate_w2.weight)
        pack_f32(q_model.gate_w2.bias)
        pack_f32(q_model.ep_raw)

    raw = bytes(buf)
    out_path.write_bytes(raw)
    info = {
        "file": out_path.name,
        "bytes": len(raw),
        "mib": round(len(raw) / (1024 * 1024), 3),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    return q_model, info


# ---------- Evaluation on Exact Frozen Splits (17,122 tok / 58,481 B Everyday Test!) ----------
@torch.no_grad()
def evaluate_bundle(model: ScagiSgc6Model, bundle: dict, device: torch.device, post_hoc_g: float | None = None, batch_size: int = 32) -> dict:
    model.eval()
    turns = bundle["turns"]
    tot_nll = 0.0
    tot_hit = 0
    tot_toks = 0
    tot_bytes = 0
    g_sum = 0.0
    g_cnt = 0

    # Group turns in batches of sequences padded to max len (<=256)
    for bi in range(0, len(turns), batch_size):
        chunk = turns[bi:bi + batch_size]
        B = len(chunk)
        seqs_in = []
        seqs_tgt = []
        seqs_mask = []
        seqs_cid = []
        seqs_cllr = []
        seqs_cfeat = []
        max_l = 0
        for tr in chunk:
            p_ids = tr["p_ids"]
            r_ids = tr["r_ids"]
            L_rep = len(r_ids) + 1  # r_ids + EOS
            # Ensure p_ids + L_rep fits inside SEQ_LEN=256
            keep_p = min(len(p_ids), SEQ_LEN - L_rep)
            p_use = p_ids[-keep_p:]
            inp = p_use + r_ids
            tgt = p_use[1:] + r_ids + [EOS]
            L = len(inp)
            assert L == len(tgt) and L <= SEQ_LEN
            mask = [0] * (len(p_use) - 1) + [1] * L_rep
            cid = [[0] * TOP_K_SPARSE for _ in range(len(p_use) - 1)] + tr["cids"]
            cllr = [[0] * TOP_K_SPARSE for _ in range(len(p_use) - 1)] + tr["cllrs"]
            cfeat = [[0] * 6 for _ in range(len(p_use) - 1)] + tr["cfeats"]
            seqs_in.append(inp); seqs_tgt.append(tgt); seqs_mask.append(mask)
            seqs_cid.append(cid); seqs_cllr.append(cllr); seqs_cfeat.append(cfeat)
            if L > max_l: max_l = L

        t_in = torch.zeros((B, max_l), dtype=torch.long, device=device)
        t_tgt = torch.zeros((B, max_l), dtype=torch.long, device=device)
        t_mask = torch.zeros((B, max_l), dtype=torch.bool, device=device)
        t_cid = torch.zeros((B, max_l, TOP_K_SPARSE), dtype=torch.long, device=device)
        t_cllr = torch.zeros((B, max_l, TOP_K_SPARSE), dtype=torch.float32, device=device)
        t_cfeat = torch.zeros((B, max_l, 6), dtype=torch.float32, device=device)
        for i in range(B):
            L = len(seqs_in[i])
            t_in[i, :L] = torch.tensor(seqs_in[i], dtype=torch.long)
            t_tgt[i, :L] = torch.tensor(seqs_tgt[i], dtype=torch.long)
            t_mask[i, :L] = torch.tensor(seqs_mask[i], dtype=torch.bool)
            t_cid[i, :L] = torch.tensor(seqs_cid[i], dtype=torch.long)
            t_cllr[i, :L] = torch.tensor(seqs_cllr[i], dtype=torch.float32) * LLR_INV_SCALE
            t_cfeat[i, :L] = torch.tensor(seqs_cfeat[i], dtype=torch.float32) / 255.0

        if post_hoc_g is not None:
            logits = model(t_in)
            if post_hoc_g > 0.0:
                logits = logits.scatter_add(dim=-1, index=t_cid, src=post_hoc_g * t_cllr)
            g_tot = None
        else:
            logits, g_tot = model(t_in, t_cid, t_cllr, t_cfeat, return_gate=True)

        m_logits = logits[t_mask].float()
        m_tgt = t_tgt[t_mask]
        logp = F.log_softmax(m_logits, dim=-1)
        tot_nll += float(-logp.gather(1, m_tgt.unsqueeze(1)).sum().item())
        tot_hit += int((m_logits.argmax(dim=-1) == m_tgt).sum().item())
        tot_toks += int(m_tgt.numel())
        if g_tot is not None:
            gm = g_tot[t_mask]
            g_sum += float(gm.sum().item())
            g_cnt += int(gm.numel())

    tot_bytes = bundle["totBytes"]
    assert tot_toks == bundle["totToks"], f"Token count mismatch {tot_toks} != {bundle['totToks']}"
    bpb = (tot_nll / math.log(2.0)) / tot_bytes
    ppl = math.exp(tot_nll / tot_toks)
    acc = 100.0 * tot_hit / tot_toks
    res = {
        "bpb": round(bpb, 4),
        "tok_ppl": round(ppl, 2),
        "top1_acc_pct": round(acc, 2),
        "eval_tokens": tot_toks,
        "eval_bytes": tot_bytes,
    }
    if g_cnt > 0:
        res["mean_gate_g"] = round(g_sum / g_cnt, 4)
    return res


def train_one(name: str, use_counts: bool, arrays: dict, val_ev: dict, val_oa: dict, device: torch.device,
              steps: int = 2400, batch_size: int = 32, grad_accum: int = 1, lr: float = 1.6e-3, seed: int = 20261225):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ScagiSgc6Model(use_counts=use_counts).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training {name} (use_counts={use_counts}, params={n_params:,}, steps={steps}, eff_bs={batch_size*grad_accum}) ===")

    # Separate weight decay on 2D weights only
    decay_p, nodecay_p = [], []
    for pn, p in model.named_parameters():
        if p.ndim >= 2 and "gate_" not in pn:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    opt = torch.optim.AdamW([
        {"params": decay_p, "weight_decay": 0.05},
        {"params": nodecay_p, "weight_decay": 0.0},
    ], lr=lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda")

    N = arrays["n_seqs"]
    rng = np.random.default_rng(seed)
    order = rng.permutation(N)
    ptr = 0

    t0 = time.perf_counter()
    curve = []
    warmup = 160
    min_lr = lr * 0.08

    for step in range(1, steps + 1):
        # Cosine LR schedule
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(grad_accum):
            if ptr + batch_size > N:
                order = rng.permutation(N)
                ptr = 0
            idx = order[ptr:ptr + batch_size]
            ptr += batch_size

            b_in = torch.from_numpy(arrays["in"][idx].astype(np.int64)).to(device, non_blocking=True)
            b_tgt = torch.from_numpy(arrays["tgt"][idx].astype(np.int64)).to(device, non_blocking=True)
            b_mask = torch.from_numpy(arrays["mask"][idx].astype(np.float32)).to(device, non_blocking=True)

            if use_counts:
                b_cid = torch.from_numpy(arrays["cid"][idx].astype(np.int64)).to(device, non_blocking=True)
                b_cllr = torch.from_numpy(arrays["cllr"][idx].astype(np.float32)).to(device, non_blocking=True) * LLR_INV_SCALE
                b_cfeat = torch.from_numpy(arrays["cfeat"][idx].astype(np.float32)).to(device, non_blocking=True) / 255.0
                # 15% Count-Dropout on non-episodic tokens so neural backbone stays rock-solid when counts are empty!
                is_ep = (b_cfeat[..., 5] > 0.05)  # preserve episodic meta-learning signal!
                drop_mask = (torch.rand(b_in.shape, device=device) < 0.15) & (~is_ep)
                if drop_mask.any():
                    b_cllr = b_cllr.masked_fill(drop_mask.unsqueeze(-1), 0.0)
                    b_cfeat = b_cfeat.masked_fill(drop_mask.unsqueeze(-1), 0.0)
            else:
                b_cid = b_cllr = b_cfeat = None

            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(b_in, b_cid, b_cllr, b_cfeat)
                # Assistant reply tokens weight 1.0, prompt tokens weight 0.08 (identical for both models!)
                per_tok = F.cross_entropy(logits.view(-1, V), b_tgt.view(-1), reduction="none").view_as(b_mask)
                w = torch.where(b_mask > 0.5, torch.ones_like(b_mask), torch.full_like(b_mask, 0.08))
                loss = (per_tok * w).sum() / (w.sum() + 1e-6)
                loss_scaled = loss / grad_accum

            scaler.scale(loss_scaled).backward()
            loss_val += float(loss.item()) / grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step in (100, 400, 800, 1200, 1600, 2000, steps):
            elapsed = time.perf_counter() - t0
            toks_seen = step * batch_size * grad_accum * SEQ_LEN
            ve = evaluate_bundle(model, val_ev, device)
            vo = evaluate_bundle(model, val_oa, device)
            model.train()
            row = {
                "step": step,
                "tokens_seen": toks_seen,
                "elapsed_sec": round(elapsed, 1),
                "tok_per_sec": round(toks_seen / max(0.1, elapsed), 0),
                "train_loss": round(loss_val, 4),
                "val_everyday_bpb": ve["bpb"],
                "val_everyday_ppl": ve["tok_ppl"],
                "val_oasst_bpb": vo["bpb"],
                "val_oasst_ppl": vo["tok_ppl"],
                "mean_gate_g": ve.get("mean_gate_g", 0.0),
            }
            curve.append(row)
            print(f"  step {step:4d}/{steps} | {elapsed:5.1f}s ({row['tok_per_sec']:,.0f} tok/s) | loss={loss_val:.4f} | val_ev={ve['bpb']:.4f} bpb ({ve['tok_ppl']:.2f} ppl) | val_oa={vo['bpb']:.4f} bpb | g={row['mean_gate_g']:.3f}", flush=True)

    return model, curve, round(time.perf_counter() - t0, 2)


def main():
    t_all = time.perf_counter()
    verify_ema_equivalence()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")

    meta = json.loads((PACKED / "packed_meta.json").read_text("utf-8"))
    N = meta["n_train_seqs"]
    print(f"Loading memmapped packed dataset: {N:,} seqs x {SEQ_LEN} = {N*SEQ_LEN:,} positions ({meta['n_train_supervised_toks']:,} supervised reply toks)")
    arrays = {
        "n_seqs": N,
        "in": np.memmap(PACKED / "train_in.u16", dtype=np.uint16, mode="r", shape=(N, SEQ_LEN)),
        "tgt": np.memmap(PACKED / "train_tgt.u16", dtype=np.uint16, mode="r", shape=(N, SEQ_LEN)),
        "mask": np.memmap(PACKED / "train_mask.u8", dtype=np.uint8, mode="r", shape=(N, SEQ_LEN)),
        "cid": np.memmap(PACKED / "train_cid.u16", dtype=np.uint16, mode="r", shape=(N, SEQ_LEN, TOP_K_SPARSE)),
        "cllr": np.memmap(PACKED / "train_cllr.u8", dtype=np.uint8, mode="r", shape=(N, SEQ_LEN, TOP_K_SPARSE)),
        "cfeat": np.memmap(PACKED / "train_cfeat.u8", dtype=np.uint8, mode="r", shape=(N, SEQ_LEN, 6)),
    }
    val_ev = json.loads((PACKED / "val_everyday_eval.json").read_text("utf-8"))
    val_oa = json.loads((PACKED / "val_oasst_eval.json").read_text("utf-8"))
    ev_test = json.loads((PACKED / "everyday_test_eval.json").read_text("utf-8"))
    assert ev_test["totToks"] == 17122 and ev_test["totBytes"] == 58481

    STEPS = 2400
    BATCH = 32

    # 1. Train Matched Pure-Neural Baseline (ZERO Counts!)
    m_neu, curve_neu, sec_neu = train_one(
        "ScAGI-Chat-10M-NeuralOnly", use_counts=False, arrays=arrays,
        val_ev=val_ev, val_oa=val_oa, device=device, steps=STEPS, batch_size=BATCH, lr=1.6e-3, seed=20261225
    )
    torch.save(m_neu.state_dict(), ART / "scagi_chat_10m_neural_fp32.pt")
    res_neu_fp32_test = evaluate_bundle(m_neu, ev_test, device)
    res_neu_fp32_val = evaluate_bundle(m_neu, val_ev, device)
    res_neu_fp32_oa = evaluate_bundle(m_neu, val_oa, device)

    # Calibrate post-hoc scalar count-residual g_post STRICTLY on validation sets (never test!)
    best_g, best_val_bpb = 0.0, 999.0
    for g_cand in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60, 0.80]:
        r_v1 = evaluate_bundle(m_neu, val_ev, device, post_hoc_g=g_cand)
        r_v2 = evaluate_bundle(m_neu, val_oa, device, post_hoc_g=g_cand)
        avg_b = 0.5 * (r_v1["bpb"] + r_v2["bpb"])
        if avg_b < best_val_bpb:
            best_val_bpb, best_g = avg_b, g_cand
    res_posthoc_test = evaluate_bundle(m_neu, ev_test, device, post_hoc_g=best_g)
    print(f"[Post-Hoc Calibration on Val] best g_post={best_g:.2f} -> Frozen Test: {res_posthoc_test}")

    # Export Q4_0-g32 for NeuralOnly & evaluate quantized model honestly
    m_neu_q4, info_neu_q4 = export_sgm6_and_dequantize(m_neu, ART / "scagi_chat_10m_neural_q4.sgm6")
    m_neu_q4 = m_neu_q4.to(device)
    res_neu_q4_test = evaluate_bundle(m_neu_q4, ev_test, device)
    print(f"[NeuralOnly Q4_0] {info_neu_q4['mib']} MiB -> Frozen Test: {res_neu_q4_test}")
    del m_neu, m_neu_q4
    torch.cuda.empty_cache()

    # 2. Train Matched Jointly Co-Trained SGC6 Count-Residual Model (EXACT SAME seed, budget, steps!)
    m_sgc6, curve_sgc6, sec_sgc6 = train_one(
        "ScAGI-SGC6-CountRes-10M", use_counts=True, arrays=arrays,
        val_ev=val_ev, val_oa=val_oa, device=device, steps=STEPS, batch_size=BATCH, lr=1.6e-3, seed=20261225
    )
    torch.save(m_sgc6.state_dict(), ART / "scagi_sgc6_countres_10m_fp32.pt")
    res_sgc6_fp32_test = evaluate_bundle(m_sgc6, ev_test, device)
    res_sgc6_fp32_val = evaluate_bundle(m_sgc6, val_ev, device)
    res_sgc6_fp32_oa = evaluate_bundle(m_sgc6, val_oa, device)
    # Also test SGC6 with Counts ablated OFF at inference time (proves Count-Dropout keeps neural backbone strong!)
    res_sgc6_nocnt_test = evaluate_bundle(m_sgc6, ev_test, device, post_hoc_g=0.0)

    # Export Q4_0-g32 for SGC6 & evaluate quantized model honestly!
    m_sgc6_q4, info_sgc6_q4 = export_sgm6_and_dequantize(m_sgc6, ART / "scagi_sgc6_countres_10m_q4.sgm6")
    m_sgc6_q4 = m_sgc6_q4.to(device)
    res_sgc6_q4_test = evaluate_bundle(m_sgc6_q4, ev_test, device)
    res_sgc6_q4_oa = evaluate_bundle(m_sgc6_q4, val_oa, device)
    print(f"[SGC6 CountRes FP32] Frozen Test: {res_sgc6_fp32_test} | Val OASST: {res_sgc6_fp32_oa}")
    print(f"[SGC6 CountRes Q4_0] {info_sgc6_q4['mib']} MiB -> Frozen Test: {res_sgc6_q4_test} | Val OASST: {res_sgc6_q4_oa}")

    report = {
        "schema": "sgc6-training-benchmark-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "architecture": CFG,
        "training_budget": {
            "steps_per_model": STEPS,
            "batch_size": BATCH,
            "seq_len": SEQ_LEN,
            "tokens_seen_per_model": STEPS * BATCH * SEQ_LEN,
            "neural_only_train_sec": sec_neu,
            "sgc6_countres_train_sec": sec_sgc6,
            "count_dropout_p": 0.15,
            "oof_method": "strict_2fold_sha256_disjoint_counts",
        },
        "checkpoints": {
            "neural_only_q4": info_neu_q4,
            "sgc6_countres_q4": info_sgc6_q4,
        },
        "frozen_test_119_convs": {
            "sgc4_v1_pure_counts": {"bpb": 1.7081, "tok_ppl": 57.04, "top1_acc_pct": 37.41, "eval_tokens": 17122, "eval_bytes": 58481},
            "sgc5_sem_counts_only": {"bpb": 1.7036, "tok_ppl": 56.44, "top1_acc_pct": 38.00, "eval_tokens": 17122, "eval_bytes": 58481},
            "sgc5_posthoc_ts7m": {"bpb": 1.2455, "tok_ppl": 19.08, "top1_acc_pct": 48.81, "eval_tokens": 17122, "eval_bytes": 58481},
            "neural_only_10m_fp32": res_neu_fp32_test,
            "neural_only_10m_q4": res_neu_q4_test,
            "neural_only_10m_posthoc_counts": {"val_calibrated_g": best_g, **res_posthoc_test},
            "sgc6_countres_10m_nocounts_ablation": res_sgc6_nocnt_test,
            "sgc6_countres_10m_fp32": res_sgc6_fp32_test,
            "sgc6_countres_10m_q4": res_sgc6_q4_test,
        },
        "val_splits": {
            "neural_only_val_ev": res_neu_fp32_val,
            "neural_only_val_oasst": res_neu_fp32_oa,
            "sgc6_val_ev": res_sgc6_fp32_val,
            "sgc6_val_oasst": res_sgc6_fp32_oa,
            "sgc6_q4_val_oasst": res_sgc6_q4_oa,
        },
        "curves": {
            "neural_only_10m": curve_neu,
            "sgc6_countres_10m": curve_sgc6,
        },
        "ep_scale_learned": round(float(F.softplus(m_sgc6.ep_raw).item()), 4),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    (ART / "sgc6_training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SAVED sgc6_training_report.json ===")
    print(json.dumps(report["frozen_test_119_convs"], indent=2))


if __name__ == "__main__":
    main()
