#!/usr/bin/env python3
"""
ScAGI Counts-Chat v7 (SGC7-Generalize-10M) — Two-Stage Compositional Generalization Trainer & Q4_0 Quantizer
=============================================================================================================
Initializes from SGC6-Stage2-10M (9.82M 8L D=288 H=9 R=96 Gated-Dyadic + RoPE + SwiGLU + Count-Residual Gate)
with RoPE context length extended seamlessly 256 -> 512 (zero extra weight bytes; Q4_0 binary stays 5.324 MiB!).

Stage 1 (3,000 steps, Counts = OFF, pos-0 length-bucketed batching, response-only supervised loss):
  - 35% Multi-Step Symbolic Algebra (21,000 verified CoT traces, 16 train vars; 7 OOD vars NEVER seen!)
  - 15% Place-Value Arithmetic Micro-Traces (7,000 verified algorithmic traces; 0 algebra vars)
  - 35% Multi-Step Python Code Debugging (22,000 verified 1-bug & train-only 2-bug traces; OOD IDs NEVER seen!)
  - 15% SGC6 Chat & Meta-Episodic Replay (0 leak with frozen Everyday 119-conv test)
  -> Eliminates count-shortcut gradient starvation; forces genuine neural compositional generalization FROM SCRATCH!

Stage 2 (600 steps, Mixed 50% SGC6 OOF Count-Residual Chat/Episodic + 50% SGC7 Reasoning with Counts=OFF):
  - Re-calibrates the 9.5K-param FP32 Count-Residual Gate + episodic bypass so:
    (a) Zero-count-evidence OOD reasoning generalization stays at peak,
    (b) Frozen 119-conv Everyday Conversations chat BPB stays elite (~1.00-1.03 bpb),
    (c) Zero-backprop 50-fact Online Episodic Continual Learning stays high with 0.0000 bpb forgetting!

Exports:
  - artifacts/scagi_sgc7_stage1_fp32.pt
  - artifacts/scagi_sgc7_generalize_10m_fp32.pt
  - artifacts/scagi_sgc7_generalize_10m_q4.sgm6 (5.324 MiB, max_seq=512, bit-compatible with Browser JS!)
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
import struct
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_V6 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6")
ROOT_V7 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v7")
ART_V7 = ROOT_V7 / "artifacts"
ART_V7.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT_V6 / "src"))
sys.path.insert(0, str(ROOT_V7 / "src"))

import prep_sgc6_data as prep6  # noqa: E402
import eval_sgc7_ood as ev7  # noqa: E402
from sgc6_train_and_eval import (  # noqa: E402
    CFG,
    EOS,
    LLR_INV_SCALE,
    SEQ_LEN as SGC6_SEQ_LEN,
    ScagiSgc6Model,
    TOP_K_SPARSE,
    V,
    evaluate_bundle,
    export_sgm6_and_dequantize,
)

MAX_SEQ_V7 = 512


def tokenize_reasoning_corpus(tok: prep6.SgtkTokenizer) -> dict[str, list[tuple[list[int], int]]]:
    """Tokenize all 50,000 verified SGC7 reasoning examples; returns (token_ids, prompt_len) per domain."""
    t0 = time.time()
    by_dom: dict[str, list[tuple[list[int], int]]] = {"algebra": [], "arith_micro": [], "code_debug": []}
    tr_path = ROOT_V7 / "data" / "sgc7_reasoning_train.jsonl"
    skipped = 0
    with tr_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            p_ids = tok.encode("User: " + row["prompt"] + "\nScAGI: ")
            r_ids = tok.encode(row["response"]) + [EOS]
            full = p_ids + r_ids
            if len(full) > MAX_SEQ_V7:
                skipped += 1
                continue
            by_dom[row["domain"]].append((full, len(p_ids)))
    # Also load SGC6 chat conversations (strictly leak-free!) for pos-0 chat replay
    chat_items: list[tuple[list[int], int]] = []
    chat_convs = json.loads((ROOT_V6 / "data" / "sgc6_train_convs.json").read_text(encoding="utf-8"))
    rng = random.Random(2026122570)
    rng.shuffle(chat_convs)
    for conv in chat_convs[:24000]:
        turns = conv.get("turns", []) if isinstance(conv, dict) else []
        if not turns:
            continue
        # Format 1-2 turns cleanly starting at pos 0, supervising final assistant reply!
        prefix_txt = ""
        for ti, turn in enumerate(turns[:2]):
            u = turn.get("user", "").strip()
            a = turn.get("assistant", "").strip()
            if not u or not a:
                break
            p_str = prefix_txt + "User: " + u + "\nScAGI: "
            if ti == min(len(turns), 2) - 1:
                p_ids = tok.encode(p_str)
                r_ids = tok.encode(a) + [EOS]
                full = p_ids + r_ids
                if len(full) <= MAX_SEQ_V7 and len(r_ids) >= 3:
                    chat_items.append((full, len(p_ids)))
            else:
                prefix_txt = p_str + a + "\n"
    by_dom["chat_replay"] = chat_items
    print(
        f"[DATA] Tokenized in {time.time()-t0:.1f}s (skipped>{MAX_SEQ_V7}: {skipped}): "
        + ", ".join(f"{k}={len(v)}" for k, v in by_dom.items()),
        flush=True,
    )
    return by_dom


def make_pos0_batch(
    rng: random.Random,
    by_dom: dict[str, list[tuple[list[int], int]]],
    batch_size: int,
    probs: tuple[float, float, float, float] = (0.36, 0.14, 0.36, 0.14),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a length-consistent pos-0 microbatch with response-only target mask (-100 on prompt & pad)."""
    doms = ["algebra", "arith_micro", "code_debug", "chat_replay"]
    # Pick one primary domain per microbatch 70% of time for tight length bucketing (fast GPU!), 30% mixed
    chosen: list[tuple[list[int], int]] = []
    if rng.random() < 0.70:
        d = rng.choices(doms, weights=probs, k=1)[0]
        pool = by_dom[d]
        for _ in range(batch_size):
            chosen.append(pool[rng.randrange(len(pool))])
    else:
        for _ in range(batch_size):
            d = rng.choices(doms, weights=probs, k=1)[0]
            pool = by_dom[d]
            chosen.append(pool[rng.randrange(len(pool))])

    raw_max = max(len(x[0]) for x in chosen)
    # Round up to multiple of 16 for clean Tensor Core utilization
    L = min(MAX_SEQ_V7, ((raw_max + 15) // 16) * 16)
    L = max(L, 32)
    inp = torch.full((batch_size, L - 1), EOS, dtype=torch.long)
    tgt = torch.full((batch_size, L - 1), -100, dtype=torch.long)
    for b, (seq, plen) in enumerate(chosen):
        n = min(len(seq), L)
        inp[b, : n - 1] = torch.tensor(seq[: n - 1], dtype=torch.long)
        # Position t predicts seq[t + 1]; supervise ONLY when t + 1 >= plen (i.e. t >= plen - 1)
        start_t = max(0, plen - 1)
        if start_t < n - 1:
            tgt[b, start_t : n - 1] = torch.tensor(seq[start_t + 1 : n], dtype=torch.long)
    return inp, tgt


def load_sgc6_packed_oof():
    """Load SGC6 strict 2-fold out-of-fold packed chat+episodic dataset for Stage 2 Count-Residual co-adaptation."""
    packed = ROOT_V6 / "data" / "packed"
    meta = json.loads((packed / "packed_meta.json").read_text("utf-8"))
    N = meta["n_train_seqs"]
    t_in = np.memmap(packed / "train_in.u16", dtype=np.uint16, mode="r", shape=(N, SGC6_SEQ_LEN))
    t_tg = np.memmap(packed / "train_tgt.u16", dtype=np.uint16, mode="r", shape=(N, SGC6_SEQ_LEN))
    mask = np.memmap(packed / "train_mask.u8", dtype=np.uint8, mode="r", shape=(N, SGC6_SEQ_LEN))
    cids = np.memmap(packed / "train_cid.u16", dtype=np.uint16, mode="r", shape=(N, SGC6_SEQ_LEN, TOP_K_SPARSE))
    cllr = np.memmap(packed / "train_cllr.u8", dtype=np.uint8, mode="r", shape=(N, SGC6_SEQ_LEN, TOP_K_SPARSE))
    cfts = np.memmap(packed / "train_cfeat.u8", dtype=np.uint8, mode="r", shape=(N, SGC6_SEQ_LEN, 6))
    return t_in, t_tg, mask, cids, cllr, cfts


def sample_oof_batch(oof_arrays, rng: random.Random, batch_size: int, device: torch.device, drop_p: float = 0.25):
    t_in, t_tg, mask, cids, cllr, cfts = oof_arrays
    N = t_in.shape[0]
    idxs = [rng.randrange(N) for _ in range(batch_size)]
    inp = torch.from_numpy(np.array(t_in[idxs], dtype=np.int64)).to(device)
    tgt = torch.from_numpy(np.array(t_tg[idxs], dtype=np.int64)).to(device)
    m_arr = torch.from_numpy(np.array(mask[idxs], dtype=np.int64)).to(device)
    tgt[m_arr == 0] = -100
    ci = torch.from_numpy(np.array(cids[idxs], dtype=np.int64)).to(device)
    cl = (torch.from_numpy(np.array(cllr[idxs], dtype=np.float32)).to(device)) * LLR_INV_SCALE
    cf = (torch.from_numpy(np.array(cfts[idxs], dtype=np.float32)).to(device)) / 255.0

    if drop_p > 0.0:
        keep = (torch.rand(batch_size, 1, 1, device=device) >= drop_p).float()
        ep_row = (cf[..., 5:6].max(dim=1, keepdim=True).values > 0.2).float()
        keep = torch.maximum(keep, ep_row)
        cl = cl * keep
        cf = cf * keep
    return inp, tgt, ci, cl, cf


def eval_everyday_test(model: ScagiSgc6Model, device: torch.device, use_counts: bool) -> dict[str, Any]:
    """Exact frozen 119-conv Everyday Conversations test (17,122 tok / 58,481 B) — apples-to-apples with SGC4/5/6!"""
    ev_test = json.loads((ROOT_V6 / "data" / "packed" / "everyday_test_eval.json").read_text("utf-8"))
    old_use = model.use_counts
    model.use_counts = use_counts
    res = evaluate_bundle(model, ev_test, device)
    model.use_counts = old_use
    return res


def quick_val_check(model: ScagiSgc6Model, tok: prep6.SgtkTokenizer, val_items: list[dict], device: torch.device) -> dict[str, Any]:
    model.eval()
    prompts = [x["prompt"] for x in val_items]
    preds = ev7.generate_batch_zero_counts(model, tok, prompts, max_new_tokens=240, max_seq=MAX_SEQ_V7, device=device, temperature=0.0, batch_size=32)
    alg_p = alg_t = code_p = code_t = 0
    tiers: dict[str, list[int]] = {}
    code_cases, code_tiers = [], []
    for item, pred in zip(val_items, preds):
        t = item["tier"]
        tiers.setdefault(t, [0, 0])
        tiers[t][1] += 1
        if item["domain"] == "algebra":
            alg_t += 1
            ok, _ = ev7.grade_algebra(item, pred)
            if ok:
                alg_p += 1
                tiers[t][0] += 1
        else:
            code_t += 1
            code_cases.append((item, pred))
            code_tiers.append(t)
    if code_cases:
        for t, (ok, _) in zip(code_tiers, ev7.grade_python_batch(code_cases)):
            if ok:
                code_p += 1
                tiers[t][0] += 1
    model.train()
    return {
        "alg": f"{alg_p}/{alg_t}",
        "code": f"{code_p}/{code_t}",
        "overall": f"{alg_p+code_p}/{alg_t+code_t}",
        "tiers": {k: f"{v[0]}/{v[1]}" for k, v in sorted(tiers.items())},
    }


def main():
    t_all = time.time()
    torch.manual_seed(2026122507)
    np.random.seed(2026122507)
    rng = random.Random(2026122507)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SGC7] Training on {torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} (max_seq={MAX_SEQ_V7})", flush=True)

    tok = prep6.SgtkTokenizer(ROOT_V6 / "data" / "tok_r50k_4096.bin")
    by_dom = tokenize_reasoning_corpus(tok)
    val_items = json.loads((ROOT_V7 / "data" / "sgc7_reasoning_val.json").read_text(encoding="utf-8"))

    # Initialize from SGC6-Stage2-10M FP32 with max_seq=512 (RoPE extends seamlessly!)
    CFG["max_seq"] = MAX_SEQ_V7
    model = ScagiSgc6Model(use_counts=True)
    init_state = torch.load(ROOT_V6 / "artifacts" / "scagi_sgc6_countres_10m_fp32.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(init_state, strict=True)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[SGC7] Initialized from SGC6-Stage2-10M ({n_params:,} params)", flush=True)

    # ---------- STAGE 1: PURE COMPOSITIONAL GENERALIZATION (COUNTS = OFF) ----------
    S1_STEPS = 3000
    MICRO_B = 16
    ACCUM = 2  # effective batch = 32 pos-0 episodes/step -> 96,000 episodes!
    LR_MAX = 4.0e-4
    LR_MIN = 4.0e-5
    WARMUP = 150

    opt = torch.optim.AdamW(model.parameters(), lr=LR_MAX, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    s1_log = []
    t_s1 = time.time()
    tok_seen_s1 = 0
    model.train()

    for step in range(1, S1_STEPS + 1):
        if step <= WARMUP:
            lr = LR_MAX * (step / WARMUP)
        else:
            prog = (step - WARMUP) / max(1, S1_STEPS - WARMUP)
            lr = LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(ACCUM):
            inp, tgt = make_pos0_batch(rng, by_dom, MICRO_B)
            inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            tok_seen_s1 += int((tgt != -100).sum().item())
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(inp, cnt_ids=None, cnt_llr=None, cnt_feats=None)
                loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), ignore_index=-100) / ACCUM
            scaler.scale(loss).backward()
            step_loss += float(loss.item())

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 250 == 0 or step == 1:
            el = time.time() - t_s1
            msg = f"[S1 step {step:4d}/{S1_STEPS}] loss={step_loss:.4f} lr={lr:.2e} sup_tok={tok_seen_s1/1e6:.2f}M elapsed={el:.1f}s"
            row: dict[str, Any] = {"step": step, "loss": round(step_loss, 4), "lr": lr, "elapsed_s": round(el, 1)}
            if step % 1000 == 0:
                vc = quick_val_check(model, tok, val_items, device)
                row["val_ood_80"] = vc
                msg += f" | VAL_80={vc['overall']} (alg={vc['alg']} code={vc['code']})"
            print(msg, flush=True)
            s1_log.append(row)

    s1_sec = time.time() - t_s1
    s1_path = ART_V7 / "scagi_sgc7_stage1_fp32.pt"
    torch.save(model.state_dict(), s1_path)
    print(f"[S1 DONE] {s1_sec:.1f}s -> saved {s1_path.name}", flush=True)

    # ---------- STAGE 2: COUNT-RESIDUAL + EPISODIC + REASONING CO-ADAPTATION ----------
    oof_arrays = load_sgc6_packed_oof()
    S2_STEPS = 600
    S2_LR_MAX = 1.0e-4
    S2_LR_MIN = 1.5e-5
    opt2 = torch.optim.AdamW(model.parameters(), lr=S2_LR_MAX, betas=(0.9, 0.95), weight_decay=0.03)
    scaler2 = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t_s2 = time.time()
    s2_log = []
    model.train()
    for step in range(1, S2_STEPS + 1):
        prog = step / S2_STEPS
        lr = S2_LR_MIN + 0.5 * (S2_LR_MAX - S2_LR_MIN) * (1.0 + math.cos(math.pi * prog))
        for pg in opt2.param_groups:
            pg["lr"] = lr

        opt2.zero_grad(set_to_none=True)
        # Half step: SGC6 OOF Count-Residual + Meta-Episodic (preserves chat BPB + 90/100 continual learning!)
        inp_c, tgt_c, ci, cl, cf = sample_oof_batch(oof_arrays, rng, 16, device, drop_p=0.25)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits_c = model(inp_c, cnt_ids=ci, cnt_llr=cl, cnt_feats=cf)
            loss_c = F.cross_entropy(logits_c.reshape(-1, V), tgt_c.reshape(-1), ignore_index=-100) * 0.5
        scaler2.scale(loss_c).backward()

        # Half step: SGC7 Reasoning with Counts=OFF (preserves zero-count-evidence generalization!)
        inp_r, tgt_r = make_pos0_batch(rng, by_dom, 16, probs=(0.42, 0.14, 0.42, 0.02))
        inp_r, tgt_r = inp_r.to(device, non_blocking=True), tgt_r.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits_r = model(inp_r, cnt_ids=None, cnt_llr=None, cnt_feats=None)
            loss_r = F.cross_entropy(logits_r.reshape(-1, V), tgt_r.reshape(-1), ignore_index=-100) * 0.5
        scaler2.scale(loss_r).backward()

        scaler2.unscale_(opt2)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler2.step(opt2)
        scaler2.update()

        if step % 150 == 0 or step == 1:
            el = time.time() - t_s2
            tot_l = float(loss_c.item() + loss_r.item())
            print(f"[S2 step {step:3d}/{S2_STEPS}] loss={tot_l:.4f} (chat_cnt={loss_c.item()*2:.4f} reason={loss_r.item()*2:.4f}) elapsed={el:.1f}s", flush=True)
            s2_log.append({"step": step, "loss": round(tot_l, 4), "chat_cnt_loss": round(loss_c.item()*2, 4), "reason_loss": round(loss_r.item()*2, 4)})

    s2_sec = time.time() - t_s2
    s2_path = ART_V7 / "scagi_sgc7_generalize_10m_fp32.pt"
    torch.save(model.state_dict(), s2_path)
    print(f"[S2 DONE] {s2_sec:.1f}s -> saved {s2_path.name}", flush=True)

    # ---------- EXPORT Q4_0-g32 BROWSER BINARY (5.324 MiB, max_seq=512) ----------
    q4_path = ART_V7 / "scagi_sgc7_generalize_10m_q4.sgm6"
    q_model, q4_meta = export_sgm6_and_dequantize(model, q4_path)
    q_model = q_model.to(device).eval()
    torch.save(q_model.state_dict(), ART_V7 / "scagi_sgc7_generalize_10m_q4deq.pt")
    print(f"[EXPORT Q4] {q4_path.name}: {q4_meta['bytes']:,} B ({q4_meta['mib']:.3f} MiB) sha256={q4_meta['sha256'][:16]}", flush=True)

    # ---------- EVALUATE FROZEN 119-CONV EVERYDAY CONVERSATIONS TEST (FP32 + Q4 DEQUANT!) ----------
    model.eval()
    ev_fp32_on = eval_everyday_test(model, device, use_counts=True)
    ev_fp32_off = eval_everyday_test(model, device, use_counts=False)
    ev_q4_on = eval_everyday_test(q_model, device, use_counts=True)
    ev_q4_off = eval_everyday_test(q_model, device, use_counts=False)
    print(f"[EVERYDAY TEST 119-conv] FP32 ON={ev_fp32_on['bpb']:.4f} ({ev_fp32_on['tok_ppl']:.2f} PPL) OFF={ev_fp32_off['bpb']:.4f} | Q4 ON={ev_q4_on['bpb']:.4f} ({ev_q4_on['tok_ppl']:.2f} PPL) OFF={ev_q4_off['bpb']:.4f}", flush=True)

    val_final = quick_val_check(model, tok, val_items, device)
    print(f"[S2 FINAL VAL_80] {val_final}", flush=True)

    summary = {
        "schema": "sgc7-training-summary-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "params": n_params,
        "max_seq": MAX_SEQ_V7,
        "stage1_steps": S1_STEPS,
        "stage1_sec": round(s1_sec, 2),
        "stage1_supervised_tokens": tok_seen_s1,
        "stage2_steps": S2_STEPS,
        "stage2_sec": round(s2_sec, 2),
        "total_sec": round(time.time() - t_all, 2),
        "checkpoint_q4": q4_meta,
        "everyday_test_119_convs": {
            "sgc7_fp32_counts_on": ev_fp32_on,
            "sgc7_fp32_counts_off": ev_fp32_off,
            "sgc7_q4_counts_on": ev_q4_on,
            "sgc7_q4_counts_off": ev_q4_off,
        },
        "stage1_log": s1_log,
        "stage2_log": s2_log,
        "stage2_val_80": val_final,
    }
    (ART_V7 / "sgc7_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[SGC7 TRAINING COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
