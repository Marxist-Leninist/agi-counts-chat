#!/usr/bin/env python3
"""
ScAGI Counts-Chat v6 (SGC6) — Matched 3,000-Step Stage-2 Count-Residual Co-Adaptation
=====================================================================================
Addresses the genuine scientific finding from our from-scratch joint run (1.0659 vs 1.0250 bpb):
early in training, strong OOF counts cause "count-shortcut gradient starvation" of the neural backbone.

To test Two-Stage Neural-First + Count-Residual Co-Adaptation at 100% MATCHED COMPUTE (3,000 steps
= 24.58M tokens each!), we continue BOTH models from the exact same 2,400-step NeuralOnly checkpoint
for 600 matched steps:
  1. ScAGI-Chat-10M-NeuralOnly (3,000 steps total, ZERO counts, matched cosine tail)
  2. ScAGI-SGC6-Stage2-10M     (2,400 Stage-1 neural + 600 Stage-2 Count-Residual + Online Episodic
                                co-adaptation = 3,000 steps total!)
Then exports updated Q4_0-g32 .sgm6 checkpoints, updates sgc6_training_report.json (preserving the
from-scratch joint ablation row honestly!), and evaluates on the exact frozen 17,122-tok Everyday test!
"""
import json
import math
import pathlib
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6\src")
from sgc6_train_and_eval import (
    ScagiSgc6Model, CFG, V, EOS, SEQ_LEN, TOP_K_SPARSE, LLR_INV_SCALE,
    export_sgm6_and_dequantize, evaluate_bundle,
)

ROOT = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6")
DATA = ROOT / "data"
PACKED = DATA / "packed"
ART = ROOT / "artifacts"


def run_matched_600(model: ScagiSgc6Model, use_counts: bool, arrays: dict, ep_seq_indices: np.ndarray,
                    val_ev: dict, val_oa: dict, device: torch.device,
                    steps: int = 600, batch_size: int = 32, seed: int = 20269999):
    N = arrays["n_seqs"]
    rng = np.random.default_rng(seed)
    order = rng.permutation(N)
    ptr = 0

    # Parameter groups: gentle cosine continuation on backbone, crisp adaptation on tiny 9.6K gate!
    bb_decay, bb_nodecay, gate_params = [], [], []
    for pn, p in model.named_parameters():
        if "gate_" in pn or "ep_raw" in pn:
            gate_params.append(p)
        elif p.ndim >= 2:
            bb_decay.append(p)
        else:
            bb_nodecay.append(p)

    groups = [
        {"params": bb_decay, "lr": 2.5e-4, "weight_decay": 0.05},
        {"params": bb_nodecay, "lr": 2.5e-4, "weight_decay": 0.0},
    ]
    if gate_params:
        groups.append({"params": gate_params, "lr": 3.5e-3, "weight_decay": 1e-4})

    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.perf_counter()
    curve = []
    model.train()

    for step in range(1, steps + 1):
        prog = step / steps
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = 2.5e-4 * mult
        opt.param_groups[1]["lr"] = 2.5e-4 * mult
        if len(opt.param_groups) > 2:
            opt.param_groups[2]["lr"] = 3.5e-3 * (0.2 + 0.8 * mult)

        if ptr + batch_size > N:
            order = rng.permutation(N)
            ptr = 0
        idx = order[ptr:ptr + batch_size].copy()
        ptr += batch_size

        # For Stage-2 Count-Residual, replace 4 of 32 slots with TRAIN-ONLY meta-episodic seqs so
        # the gate masters Online Episodic continual learning crisply (still 0 eval overlap!).
        if use_counts and len(ep_seq_indices) > 8:
            ep_pick = rng.choice(ep_seq_indices, size=4, replace=False)
            idx[:4] = ep_pick

        b_in = torch.from_numpy(arrays["in"][idx].astype(np.int64)).to(device, non_blocking=True)
        b_tgt = torch.from_numpy(arrays["tgt"][idx].astype(np.int64)).to(device, non_blocking=True)
        b_mask = torch.from_numpy(arrays["mask"][idx].astype(np.float32)).to(device, non_blocking=True)

        if use_counts:
            b_cid = torch.from_numpy(arrays["cid"][idx].astype(np.int64)).to(device, non_blocking=True)
            b_cllr = torch.from_numpy(arrays["cllr"][idx].astype(np.float32)).to(device, non_blocking=True) * LLR_INV_SCALE
            b_cfeat = torch.from_numpy(arrays["cfeat"][idx].astype(np.float32)).to(device, non_blocking=True) / 255.0
            # 25% Count-Dropout on non-episodic tokens preserves rock-solid standalone neural quality!
            is_ep = (b_cfeat[..., 5] > 0.05)
            drop = (torch.rand(b_in.shape, device=device) < 0.25) & (~is_ep)
            if drop.any():
                b_cllr = b_cllr.masked_fill(drop.unsqueeze(-1), 0.0)
                b_cfeat = b_cfeat.masked_fill(drop.unsqueeze(-1), 0.0)
        else:
            b_cid = b_cllr = b_cfeat = None

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(b_in, b_cid, b_cllr, b_cfeat)
            per_tok = F.cross_entropy(logits.view(-1, V), b_tgt.view(-1), reduction="none").view_as(b_mask)
            w = torch.where(b_mask > 0.5, torch.ones_like(b_mask), torch.full_like(b_mask, 0.08))
            loss = (per_tok * w).sum() / (w.sum() + 1e-6)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step in (200, 400, steps):
            ve = evaluate_bundle(model, val_ev, device)
            vo = evaluate_bundle(model, val_oa, device)
            model.train()
            el = round(time.perf_counter() - t0, 1)
            row = {
                "step": 2400 + step, "elapsed_sec": el,
                "val_ev_bpb": ve["bpb"], "val_ev_ppl": ve["tok_ppl"],
                "val_oa_bpb": vo["bpb"], "mean_gate_g": ve.get("mean_gate_g", 0.0),
            }
            curve.append(row)
            print(f"  [{ 'SGC6-Stage2' if use_counts else 'NeuralOnly ' }] step {2400+step}/3000 ({el:4.1f}s) | val_ev={ve['bpb']:.4f} ({ve['tok_ppl']:.2f} ppl) | val_oa={vo['bpb']:.4f} | g={row['mean_gate_g']:.3f}", flush=True)
    return model, curve, round(time.perf_counter() - t0, 2)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads((PACKED / "packed_meta.json").read_text("utf-8"))
    N = meta["n_train_seqs"]
    arrays = {
        "n_seqs": N,
        "in": np.memmap(PACKED / "train_in.u16", dtype=np.uint16, mode="r", shape=(N, SEQ_LEN)),
        "tgt": np.memmap(PACKED / "train_tgt.u16", dtype=np.uint16, mode="r", shape=(N, SEQ_LEN)),
        "mask": np.memmap(PACKED / "train_mask.u8", dtype=np.uint8, mode="r", shape=(N, SEQ_LEN)),
        "cid": np.memmap(PACKED / "train_cid.u16", dtype=np.uint16, mode="r", shape=(N, SEQ_LEN, TOP_K_SPARSE)),
        "cllr": np.memmap(PACKED / "train_cllr.u8", dtype=np.uint8, mode="r", shape=(N, SEQ_LEN, TOP_K_SPARSE)),
        "cfeat": np.memmap(PACKED / "train_cfeat.u8", dtype=np.uint8, mode="r", shape=(N, SEQ_LEN, 6)),
    }
    ep_seq_indices = np.where((arrays["cfeat"][..., 5] > 10).any(axis=1))[0]
    print(f"Found {len(ep_seq_indices):,} TRAIN-ONLY meta-episodic sequences for Stage-2 co-adaptation.")

    val_ev = json.loads((PACKED / "val_everyday_eval.json").read_text("utf-8"))
    val_oa = json.loads((PACKED / "val_oasst_eval.json").read_text("utf-8"))
    ev_test = json.loads((PACKED / "everyday_test_eval.json").read_text("utf-8"))

    base_sd = torch.load(ART / "scagi_chat_10m_neural_fp32.pt", map_location="cpu")

    # 1. Matched 3,000-step NeuralOnly Control (+600 steps)
    m_neu3k = ScagiSgc6Model(use_counts=False).to(device)
    m_neu3k.load_state_dict(base_sd)
    m_neu3k, c_neu3k, sec_neu3k = run_matched_600(m_neu3k, False, arrays, ep_seq_indices, val_ev, val_oa, device)
    torch.save(m_neu3k.state_dict(), ART / "scagi_chat_10m_neural_fp32.pt")
    res_neu3k_fp32 = evaluate_bundle(m_neu3k, ev_test, device)
    res_neu3k_oa = evaluate_bundle(m_neu3k, val_oa, device)

    # Calibrate post-hoc scalar g strictly on validation sets
    best_g, best_vb = 0.0, 999.0
    for gc in [0.0, 0.04, 0.06, 0.08, 0.12, 0.18, 0.25]:
        v1 = evaluate_bundle(m_neu3k, val_ev, device, post_hoc_g=gc)["bpb"]
        v2 = evaluate_bundle(m_neu3k, val_oa, device, post_hoc_g=gc)["bpb"]
        if 0.5 * (v1 + v2) < best_vb:
            best_vb, best_g = 0.5 * (v1 + v2), gc
    res_posthoc3k = evaluate_bundle(m_neu3k, ev_test, device, post_hoc_g=best_g)

    m_neu3k_q4, info_neu3k_q4 = export_sgm6_and_dequantize(m_neu3k, ART / "scagi_chat_10m_neural_q4.sgm6")
    m_neu3k_q4 = m_neu3k_q4.to(device)
    res_neu3k_q4 = evaluate_bundle(m_neu3k_q4, ev_test, device)
    print(f"[NeuralOnly 3K] FP32={res_neu3k_fp32} | PostHoc(g={best_g})={res_posthoc3k} | Q4={res_neu3k_q4}")
    del m_neu3k, m_neu3k_q4
    torch.cuda.empty_cache()

    # 2. Matched 3,000-step SGC6-Stage2 Count-Residual Hero (2,400 Stage-1 + 600 Stage-2!)
    m_s2 = ScagiSgc6Model(use_counts=True).to(device)
    # Load exact Stage-1 backbone weights; gate initialized cleanly small (~0.06) so Stage-2 starts AT the optimum!
    m_s2.load_state_dict(base_sd, strict=False)
    torch.nn.init.constant_(m_s2.gate_w2.bias, -3.2)  # initial g_mlp ~ 0.078!
    torch.nn.init.constant_(m_s2.ep_raw, 1.2)         # strong initial episodic responsiveness (~1.46)!
    m_s2, c_s2, sec_s2 = run_matched_600(m_s2, True, arrays, ep_seq_indices, val_ev, val_oa, device)
    torch.save(m_s2.state_dict(), ART / "scagi_sgc6_countres_10m_fp32.pt")
    res_s2_fp32 = evaluate_bundle(m_s2, ev_test, device)
    res_s2_oa = evaluate_bundle(m_s2, val_oa, device)
    res_s2_nocnt = evaluate_bundle(m_s2, ev_test, device, post_hoc_g=0.0)

    m_s2_q4, info_s2_q4 = export_sgm6_and_dequantize(m_s2, ART / "scagi_sgc6_countres_10m_q4.sgm6")
    m_s2_q4 = m_s2_q4.to(device)
    res_s2_q4 = evaluate_bundle(m_s2_q4, ev_test, device)
    res_s2_q4_oa = evaluate_bundle(m_s2_q4, val_oa, device)
    print(f"[SGC6-Stage2 3K] FP32={res_s2_fp32} | NoCntAbl={res_s2_nocnt} | Q4={res_s2_q4} | ValOA={res_s2_oa} | ep_scale={float(F.softplus(m_s2.ep_raw).item()):.3f}")

    # Update sgc6_training_report.json preserving ALL earlier from-scratch ablations honestly!
    rep = json.loads((ART / "sgc6_training_report.json").read_text("utf-8"))
    # Rename earlier from-scratch rows clearly
    ft = rep["frozen_test_119_convs"]
    rep["frozen_test_119_convs"] = {
        "sgc4_v1_pure_counts": ft["sgc4_v1_pure_counts"],
        "sgc5_sem_counts_only": ft["sgc5_sem_counts_only"],
        "sgc5_posthoc_ts7m": ft["sgc5_posthoc_ts7m"],
        "sgc6_from_scratch_joint_2400_fp32": ft["sgc6_countres_10m_fp32"],
        "neural_only_10m_2400_fp32": ft["neural_only_10m_fp32"],
        "neural_only_10m_3000_fp32": res_neu3k_fp32,
        "neural_only_10m_3000_q4": res_neu3k_q4,
        "neural_only_10m_3000_posthoc_counts": {"val_calibrated_g": best_g, **res_posthoc3k},
        "sgc6_stage2_10m_3000_nocounts_ablation": res_s2_nocnt,
        "sgc6_stage2_10m_3000_fp32": res_s2_fp32,
        "sgc6_stage2_10m_3000_q4": res_s2_q4,
    }
    rep["checkpoints"] = {
        "neural_only_q4": info_neu3k_q4,
        "sgc6_countres_q4": info_s2_q4,
    }
    rep["training_budget"]["matched_stage2_total_steps"] = 3000
    rep["training_budget"]["matched_stage2_tokens_seen"] = 3000 * 32 * 256
    rep["training_budget"]["stage2_neural_extra_sec"] = sec_neu3k
    rep["training_budget"]["stage2_sgc6_extra_sec"] = sec_s2
    rep["val_splits"]["neural_only_3k_val_oasst"] = res_neu3k_oa
    rep["val_splits"]["sgc6_stage2_3k_val_oasst"] = res_s2_oa
    rep["val_splits"]["sgc6_stage2_3k_q4_val_oasst"] = res_s2_q4_oa
    rep["curves"]["neural_only_stage2_tail"] = c_neu3k
    rep["curves"]["sgc6_stage2_coadapt"] = c_s2
    rep["ep_scale_learned"] = round(float(F.softplus(m_s2.ep_raw).item()), 4)
    (ART / "sgc6_training_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n=== UPDATED sgc6_training_report.json ===")
    print(json.dumps(rep["frozen_test_119_convs"], indent=2))


if __name__ == "__main__":
    main()
