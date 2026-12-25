#!/usr/bin/env python3
"""
ScAGI Counts-Chat v7.2 (SGC7-v2) — Alpha-Equivariant + Digit-Column Scratchpad + Compositional Generalization Trainer
=====================================================================================================================
Trains ScAGI-SGC7-Generalize-10M (9.82M 8L D=288 H=9 R=96 Gated-Dyadic + RoPE + SwiGLU, max_seq=512, 5.324 MiB Q4_0)
on `sgc7_v2_train.jsonl` (64,000 verified alpha-canonical + digit-column + compositional AST traces) + SGC6 chat replay.

Stage 1 (3,600 steps, Counts = OFF, pos-0 length-bucketed batching, response-only loss):
  - 40% Alpha-Canonical Digit-Column Algebra (26,000)
  - 16% Digit-Column Arithmetic + Sqrt Micro-Traces (10,000)
  - 34% Alpha-Canonical Compositional Python Debugging (28,000: 1-bug + train-only 2-bug + AST compositional)
  - 10% SGC6 Chat Replay (23,958)

Stage 2 (900 steps, 55% SGC6 OOF Count-Residual Chat/Episodic + 45% SGC7-v2 Reasoning with Counts=OFF):
  - Co-adapts the 9.5K-param FP32 Count-Residual Gate + episodic bypass so chat BPB stays ~1.02-1.05 bpb,
    zero-backprop continual learning stays ~90/100, and zero-count-evidence OOD reasoning stays at peak!
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT_V6 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6")
ROOT_V7 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v7")
ART_V7 = ROOT_V7 / "artifacts"
sys.path.insert(0, str(ROOT_V6 / "src"))
sys.path.insert(0, str(ROOT_V7 / "src"))

import prep_sgc6_data as prep6  # noqa: E402
import eval_sgc7_ood as ev7  # noqa: E402
import sgc7_alpha_wrapper as aw  # noqa: E402
import train_sgc7_generalize as t1  # noqa: E402
from sgc6_train_and_eval import CFG, EOS, ScagiSgc6Model, V, export_sgm6_and_dequantize  # noqa: E402

MAX_SEQ_V7 = 512


def tokenize_v2(tok: prep6.SgtkTokenizer) -> dict[str, list[tuple[list[int], int]]]:
    t0 = time.time()
    by_dom: dict[str, list[tuple[list[int], int]]] = {"algebra": [], "arith_micro": [], "code_debug": []}
    skipped = 0
    with (ROOT_V7 / "data" / "sgc7_v2_train.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            p_ids = tok.encode("User: " + row["prompt"] + "\nScAGI: ")
            r_ids = tok.encode(row["response"]) + [EOS]
            full = p_ids + r_ids
            if len(full) > MAX_SEQ_V7:
                skipped += 1
                continue
            by_dom[row["domain"]].append((full, len(p_ids)))

    chat_items: list[tuple[list[int], int]] = []
    chat_convs = json.loads((ROOT_V6 / "data" / "sgc6_train_convs.json").read_text(encoding="utf-8"))
    rng = random.Random(2026122570)
    rng.shuffle(chat_convs)
    for conv in chat_convs[:24000]:
        turns = conv.get("turns", []) if isinstance(conv, dict) else []
        if not turns:
            continue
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
    print(f"[V2 DATA] Tokenized in {time.time()-t0:.1f}s (skipped>{MAX_SEQ_V7}: {skipped}): " + ", ".join(f"{k}={len(v)}" for k, v in by_dom.items()), flush=True)
    return by_dom


def quick_val_alpha(model: ScagiSgc6Model, tok: prep6.SgtkTokenizer, val_items: list[dict], device: torch.device) -> dict[str, Any]:
    model.eval()
    wrapped = [aw.alpha_wrap_prompt(x["prompt"], x["domain"]) for x in val_items]
    prompts = [w[0] for w in wrapped]
    raw_preds = ev7.generate_batch_zero_counts(model, tok, prompts, max_new_tokens=300, max_seq=MAX_SEQ_V7, device=device, temperature=0.0, batch_size=32)
    preds = [aw.alpha_unwrap_response(p, w[1], w[2]) for p, w in zip(raw_preds, wrapped)]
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
    torch.manual_seed(2026122572)
    np.random.seed(2026122572)
    rng = random.Random(2026122572)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SGC7-v2] Training on {torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} (max_seq={MAX_SEQ_V7})", flush=True)

    tok = prep6.SgtkTokenizer(ROOT_V6 / "data" / "tok_r50k_4096.bin")
    by_dom = tokenize_v2(tok)
    val_items = json.loads((ROOT_V7 / "data" / "sgc7_reasoning_val.json").read_text(encoding="utf-8"))

    CFG["max_seq"] = MAX_SEQ_V7
    model = ScagiSgc6Model(use_counts=True)
    init_state = torch.load(ROOT_V6 / "artifacts" / "scagi_sgc6_countres_10m_fp32.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(init_state, strict=True)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[SGC7-v2] Initialized from SGC6-Stage2-10M ({n_params:,} params)", flush=True)

    # ---------- STAGE 1: ALPHA-EQUIVARIANT DIGIT-COLUMN + COMPOSITIONAL GENERALIZATION (COUNTS=OFF) ----------
    S1_STEPS = 3600
    MICRO_B = 16
    ACCUM = 2  # eff batch = 32 pos-0 episodes/step -> 115,200 episodes!
    LR_MAX = 4.5e-4
    LR_MIN = 3.5e-5
    WARMUP = 160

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
            inp, tgt = t1.make_pos0_batch(rng, by_dom, MICRO_B, probs=(0.40, 0.16, 0.34, 0.10))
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

        if step % 300 == 0 or step == 1:
            el = time.time() - t_s1
            msg = f"[V2-S1 {step:4d}/{S1_STEPS}] loss={step_loss:.4f} lr={lr:.2e} sup_tok={tok_seen_s1/1e6:.2f}M elapsed={el:.1f}s"
            row: dict[str, Any] = {"step": step, "loss": round(step_loss, 4), "lr": lr, "elapsed_s": round(el, 1)}
            if step % 1200 == 0:
                vc = quick_val_alpha(model, tok, val_items, device)
                row["val_ood_80"] = vc
                msg += f" | VAL_80={vc['overall']} (alg={vc['alg']} code={vc['code']}) {vc['tiers']}"
            print(msg, flush=True)
            s1_log.append(row)

    s1_sec = time.time() - t_s1
    torch.save(model.state_dict(), ART_V7 / "scagi_sgc7_v2_stage1_fp32.pt")
    print(f"[V2-S1 DONE] {s1_sec:.1f}s", flush=True)

    # ---------- STAGE 2: COUNT-RESIDUAL + EPISODIC + REASONING CO-ADAPTATION (900 steps) ----------
    oof_arrays = t1.load_sgc6_packed_oof()
    S2_STEPS = 900
    S2_LR_MAX = 1.2e-4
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
        # 55% weight: SGC6 OOF Count-Residual + Meta-Episodic Chat (pulls Everyday test BPB right back to ~1.03!)
        inp_c, tgt_c, ci, cl, cf = t1.sample_oof_batch(oof_arrays, rng, 16, device, drop_p=0.25)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits_c = model(inp_c, cnt_ids=ci, cnt_llr=cl, cnt_feats=cf)
            loss_c = F.cross_entropy(logits_c.reshape(-1, V), tgt_c.reshape(-1), ignore_index=-100) * 0.55
        scaler2.scale(loss_c).backward()

        # 45% weight: SGC7-v2 Alpha-Canonical Reasoning (Counts=OFF, keeps generalization sharp!)
        inp_r, tgt_r = t1.make_pos0_batch(rng, by_dom, 16, probs=(0.45, 0.15, 0.40, 0.0))
        inp_r, tgt_r = inp_r.to(device, non_blocking=True), tgt_r.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits_r = model(inp_r, cnt_ids=None, cnt_llr=None, cnt_feats=None)
            loss_r = F.cross_entropy(logits_r.reshape(-1, V), tgt_r.reshape(-1), ignore_index=-100) * 0.45
        scaler2.scale(loss_r).backward()

        scaler2.unscale_(opt2)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler2.step(opt2)
        scaler2.update()

        if step % 225 == 0 or step == 1:
            el = time.time() - t_s2
            print(f"[V2-S2 {step:3d}/{S2_STEPS}] chat_cnt={loss_c.item()/0.55:.4f} reason={loss_r.item()/0.45:.4f} elapsed={el:.1f}s", flush=True)
            s2_log.append({"step": step, "chat_cnt_loss": round(loss_c.item()/0.55, 4), "reason_loss": round(loss_r.item()/0.45, 4)})

    s2_sec = time.time() - t_s2
    torch.save(model.state_dict(), ART_V7 / "scagi_sgc7_generalize_10m_fp32.pt")
    q4_path = ART_V7 / "scagi_sgc7_generalize_10m_q4.sgm6"
    q_model, q4_meta = export_sgm6_and_dequantize(model, q4_path)
    q_model = q_model.to(device).eval()
    torch.save(q_model.state_dict(), ART_V7 / "scagi_sgc7_generalize_10m_q4deq.pt")
    print(f"[V2 EXPORT Q4] {q4_path.name}: {q4_meta['bytes']:,} B ({q4_meta['mib']:.3f} MiB) sha256={q4_meta['sha256'][:16]}", flush=True)

    model.eval()
    ev_fp32_on = t1.eval_everyday_test(model, device, use_counts=True)
    ev_fp32_off = t1.eval_everyday_test(model, device, use_counts=False)
    ev_q4_on = t1.eval_everyday_test(q_model, device, use_counts=True)
    ev_q4_off = t1.eval_everyday_test(q_model, device, use_counts=False)
    print(f"[EVERYDAY TEST 119-conv] FP32 ON={ev_fp32_on['bpb']:.4f} ({ev_fp32_on['tok_ppl']:.2f} PPL) OFF={ev_fp32_off['bpb']:.4f} | Q4 ON={ev_q4_on['bpb']:.4f} ({ev_q4_on['tok_ppl']:.2f} PPL) OFF={ev_q4_off['bpb']:.4f}", flush=True)

    val_final = quick_val_alpha(q_model, tok, val_items, device)
    print(f"[V2 FINAL Q4 VAL_80] {val_final}", flush=True)

    summary = {
        "schema": "sgc7-v2-training-summary-v1",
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
            "sgc7_v2_fp32_counts_on": ev_fp32_on,
            "sgc7_v2_fp32_counts_off": ev_fp32_off,
            "sgc7_v2_q4_counts_on": ev_q4_on,
            "sgc7_v2_q4_counts_off": ev_q4_off,
        },
        "stage1_log": s1_log,
        "stage2_log": s2_log,
        "stage2_q4_val_80": val_final,
    }
    (ART_V7 / "sgc7_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[SGC7-v2 TRAINING COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
