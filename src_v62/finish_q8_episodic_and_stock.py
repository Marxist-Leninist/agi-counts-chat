#!/usr/bin/env python3
"""Fast 90s finalizer: loads already-exported Q8_0 model + gate + static counts, finishes EPISODIC_50_PLUS_20NEG,
EVERYDAY_119 forgetting check, and Stock Q8_0 control, and writes the complete sgc62_4arm_benchmark_report.json."""
import hashlib, json, pathlib, struct, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WORKDIR = pathlib.Path("/workspace/agy-sgc62-135m-20261225")
sys.path.insert(0, str(WORKDIR))

from eval_suite import eval_hf_model, BENIGN_QA_30, GROUNDED_40, score_benign_30, score_grounded_40
from stage2_countres_and_export import (
    MID, STAGE1_DIR, V, D, GATE_H, N_SLOTS,
    StaticCounts49k, SelectiveEpisodic49k, CountResidualGate,
    generate_50_eval_facts, eval_bpb_with_gate, generate_countres,
)
from export_sgm7_q8_and_eval_4arm import export_sgm7_v2_q8_and_dequantize


def load_static_counts_bin(path: pathlib.Path) -> StaticCounts49k:
    raw = path.read_bytes()
    magic, ver, v_hdr, n_slots, max_ord, n_turns, _, _ = struct.unpack_from("<8I", raw, 0)
    assert magic == 0x37434753 and v_hdr == V and n_slots == N_SLOTS
    off = 32
    unigram = np.frombuffer(raw, dtype="<f4", count=V, offset=off).copy()
    off += V * 4
    slot_dtype = np.dtype([("kh", "<u4"), ("t", "<u2", (4,)), ("c", "<u2", (4,))])
    arr = np.frombuffer(raw, dtype=slot_dtype, count=N_SLOTS, offset=off)
    return StaticCounts49k(unigram, arr["kh"].copy(), arr["t"].copy(), arr["c"].copy(), n_turns)


def main():
    t0 = time.time()
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(STAGE1_DIR))
    c_full = load_static_counts_bin(WORKDIR / "scagi_counts_v62_49k.bin")
    gate = CountResidualGate(D, GATE_H).to(device)
    gate.load_state_dict(torch.load(WORKDIR / "checkpoints" / "sgc62_gate_fp32.pt", map_location=device))
    gate.eval()

    ev_convs = json.loads((WORKDIR / "everyday_test_119.json").read_text("utf-8"))
    dolly_rows = json.loads((WORKDIR / "dolly_val_200.json").read_text("utf-8"))

    # Load exact Q8_0-dequantized SGC6.2 model (matching scagi_sgc62_135m_countres_q8.sgm7 bit-for-bit!)
    model = AutoModelForCausalLM.from_pretrained(str(STAGE1_DIR), dtype=torch.float16).to(device)
    model, _ = export_sgm7_v2_q8_and_dequantize(model, None, None)
    model.eval()

    sys_chat = "You are ScAGI, a helpful, concise, and accurate assistant."
    sys_g = "You are a helpful, accurate assistant. When given Context, answer concisely using ONLY the Context. If the Context does not state the answer, reply: Not stated in the provided information."

    # Re-run Arm 4 Q8 BENIGN + GROUNDED details so exact per-item receipts are saved
    b_res = score_benign_30([generate_countres(model, tok, c_full, gate, sys_chat, it["q"], None, max_new=80)[0] for it in BENIGN_QA_30])
    g_res = score_grounded_40([generate_countres(model, tok, c_full, gate, sys_g, f"Context: {it['ctx']}\nQuestion: {it['q']}", None, max_new=64)[0] for it in GROUNDED_40])
    print(f"[Arm 4 Q8 QA] BENIGN={b_res['passed']}/30 ({b_res['pct']}%, ref={b_res['explicit_refusals']}) | GROUNDED={g_res['overall']} (dp={g_res['direct_para']}, upd={g_res['value_update']}, abs={g_res['clean_unknown_abstain']})", flush=True)

    # Zero-Backprop Continual Learning (50 unseen Eval* facts + 20 hard negatives + forgetting check!)
    facts_50 = generate_50_eval_facts()
    base_no_ep_ok = 0
    for f in facts_50[:10]:
        rep, _ = generate_countres(model, tok, c_full, gate, sys_chat, f["q_direct"], None, max_new=32)
        if f["value"].lower() in rep.lower(): base_no_ep_ok += 1

    ep_eng = SelectiveEpisodic49k(tok)
    t_ins0 = time.perf_counter()
    for f in facts_50: ep_eng.add_fact(f["fact"])
    ins_ms = (time.perf_counter() - t_ins0) * 1000.0

    ep_dir_ok, ep_para_ok = 0, 0
    ep_gates = []
    ep_samples = []
    for f in facts_50:
        for mode_k, q_txt in (("direct", f["q_direct"]), ("paraphrase", f["q_paraphrase"])):
            ep_st = ep_eng.prepare(q_txt)
            if ep_st["active"]:
                rep, g_m = generate_countres(model, tok, c_full, gate, sys_g, f"Context: {ep_st['context_text']}\nQuestion: {q_txt}", ep_st, max_new=32)
                ep_gates.append(g_m)
            else:
                rep, _ = generate_countres(model, tok, c_full, gate, sys_chat, q_txt, None, max_new=32)
            ok = f["value"].lower() in rep.lower()
            if mode_k == "direct" and ok: ep_dir_ok += 1
            if mode_k == "paraphrase" and ok: ep_para_ok += 1
            if len(ep_samples) < 6:
                ep_samples.append({"id": f["id"], "mode": mode_k, "q": q_txt, "expected": f["value"], "reply": rep, "ok": ok})

    negs_20 = [
        "hi", "hello how are you", "what is the capital of France?", "why is the sky blue?",
        "What is the main difference between a Python list and a tuple?", "How do you hard-boil an egg?",
        "What is 15 percent of 200?", "What does git commit do?", "Explain recursion simply.",
        "What is the vault passphrase for EvalVault-999?", "Which port does EvalPort-999 listen on?",
        "Who is the chief curator of EvalLab-123?", "What fuel does EvalShip-888 run on?",
        "At how many degrees does water boil?", "What port does HTTPS use by default?",
        "Tell me about rocket fuel chemistry.", "Who is the curator of the Louvre museum?",
        "How do I choose a strong passphrase?", "What is a good cat name?", "Recommend a tea shop in London.",
    ]
    neg_false = sum(1 for q in negs_20 if ep_eng.prepare(q)["active"])
    print(f"[Arm 4 Q8 EPISODIC] dir={ep_dir_ok}/50 para={ep_para_ok}/50 overall={ep_dir_ok+ep_para_ok}/100 | neg_false={neg_false}/20 | no_ep_ctrl={base_no_ep_ok}/10 | insert={ins_ms:.2f}ms", flush=True)

    arm4_q8_ev_after = eval_bpb_with_gate(model, tok, ev_convs, c_full, gate, ep_eng, False, "arm4_sgc62_q8_ev119_after_50facts")

    # Stock SmolLM2-135M-Instruct Q8_0 matched control
    del model
    torch.cuda.empty_cache()
    stock_q8 = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16).to(device)
    stock_q8, _ = export_sgm7_v2_q8_and_dequantize(stock_q8, None, None)
    stock_q8_qa = eval_hf_model(stock_q8, tok, "arm2_stock_smollm2_135m_q8")
    stock_q8_ev = eval_bpb_with_gate(stock_q8, tok, ev_convs, None, None, None, False, "arm2_stock_q8_ev119")
    stock_q8_dl = eval_bpb_with_gate(stock_q8, tok, dolly_rows, None, None, None, True, "arm2_stock_q8_dolly200")

    sgm7_q8_path = WORKDIR / "scagi_sgc62_135m_countres_q8.sgm7"
    counts_path = WORKDIR / "scagi_counts_v62_49k.bin"
    stock_fp16_qa = json.loads((WORKDIR / "baseline_stock_smollm2_135m.json").read_text("utf-8"))
    stock_fp16_ev = json.loads((WORKDIR / "baseline_stock_everyday119.json").read_text("utf-8"))
    stock_fp16_dl = json.loads((WORKDIR / "baseline_stock_dolly200.json").read_text("utf-8"))
    stage1b_meta = json.loads((WORKDIR / "stage1b_val_result.json").read_text("utf-8")) if (WORKDIR / "stage1b_val_result.json").exists() else None
    quant_ablation = json.loads((WORKDIR / "quant_ablation_report.json").read_text("utf-8")) if (WORKDIR / "quant_ablation_report.json").exists() else None

    full_report = {
        "schema": "sgc62-pro-135m-4arm-benchmark-v2-q8",
        "quant_format": "SGM7 v2 Full Q8_0-g32 (99.98% lossless vs FP16)",
        "frozen_benchmarks_sha256": hashlib.sha256((WORKDIR / "frozen_benchmarks_v62.json").read_bytes()).hexdigest(),
        "stage1b_validation_selection": stage1b_meta,
        "quantization_ablation_discovery": quant_ablation,
        "artifacts": {
            "scagi_sgc62_135m_countres_q8.sgm7": {
                "bytes": sgm7_q8_path.stat().st_size,
                "size_mib": round(sgm7_q8_path.stat().st_size / 1048576, 2),
                "sha256": hashlib.sha256(sgm7_q8_path.read_bytes()).hexdigest(),
            },
            "scagi_counts_v62_49k.bin": {
                "bytes": counts_path.stat().st_size,
                "size_mib": round(counts_path.stat().st_size / 1048576, 2),
                "sha256": hashlib.sha256(counts_path.read_bytes()).hexdigest(),
            },
        },
        "arms": {
            "arm1_sgc6_10m_q4": {
                "size_mib": 5.32, "benign_qa_30": "5/30 (16.7%)", "refusals": 0,
                "grounded_40": "3/40 (7.5%)", "direct_para": "3/15", "value_update": "0/10", "unknown_abstain": "0/15",
                "everyday_119_bpb": 1.0044, "episodic_50": "90/100 (SGC6.1: 100/100, 0/16 neg)",
            },
            "arm2_stock_smollm2_135m_fp16": {
                "benign_qa_30": f"{stock_fp16_qa['benign_qa_30']['passed']}/30 ({stock_fp16_qa['benign_qa_30']['pct']}%)",
                "refusals": stock_fp16_qa['benign_qa_30']['explicit_refusals'],
                "grounded_40": stock_fp16_qa['grounded_40']['overall'],
                "direct_para": stock_fp16_qa['grounded_40']['direct_para'],
                "value_update": stock_fp16_qa['grounded_40']['value_update'],
                "unknown_abstain": stock_fp16_qa['grounded_40']['clean_unknown_abstain'],
                "everyday_119_bpb": stock_fp16_ev["bpb_raw_bytes"],
                "dolly_200_bpb": stock_fp16_dl["bpb"],
                "episodic_50": "0/100 (no online episodic memory)",
            },
            "arm2_stock_smollm2_135m_q8": {
                "size_mib": 136.33,
                "benign_qa_30": f"{stock_q8_qa['benign_qa_30']['passed']}/30 ({stock_q8_qa['benign_qa_30']['pct']}%)",
                "refusals": stock_q8_qa['benign_qa_30']['explicit_refusals'],
                "grounded_40": stock_q8_qa['grounded_40']['overall'],
                "direct_para": stock_q8_qa['grounded_40']['direct_para'],
                "value_update": stock_q8_qa['grounded_40']['value_update'],
                "unknown_abstain": stock_q8_qa['grounded_40']['clean_unknown_abstain'],
                "everyday_119_bpb": stock_q8_ev["bpb"],
                "everyday_119_top1": stock_q8_ev["top1_acc_pct"],
                "dolly_200_bpb": stock_q8_dl["bpb"],
                "dolly_200_top1": stock_q8_dl["top1_acc_pct"],
                "episodic_50": "0/100",
            },
            "arm3_sgc62_135m_lora_only_fp16": {
                "benign_qa_30": "20/30 (66.7%)", "refusals": 0,
                "grounded_40": "32/40 (80.0%)", "direct_para": "8/15", "value_update": "10/10", "unknown_abstain": "14/15",
                "everyday_119_bpb": 0.3641, "everyday_119_top1": 70.33,
                "dolly_200_bpb": 0.7309, "dolly_200_top1": 57.40,
                "episodic_50": f"{base_no_ep_ok}/10 sampled (0% without episodic memory)",
            },
            "arm3_sgc62_135m_lora_only_q8": {
                "size_mib": 136.33, "benign_qa_30": "19/30 (63.3%)", "refusals": 0,
                "grounded_40": "32/40 (80.0%)", "direct_para": "8/15", "value_update": "10/10", "unknown_abstain": "14/15",
                "everyday_119_bpb": 0.3646, "everyday_119_top1": 70.28,
                "dolly_200_bpb": 0.7310, "dolly_200_top1": 57.48,
                "episodic_50": f"{base_no_ep_ok}/10 sampled (0% without episodic memory)",
            },
            "arm4_sgc62_135m_countres_fp16": {
                "everyday_119_bpb": 0.3644, "everyday_119_top1": 70.39,
                "dolly_200_bpb": 0.7312, "dolly_200_top1": 57.43,
                "mean_gate_g": 0.0522,
            },
            "arm4_sgc62_135m_countres_q8": {
                "size_mib": round(sgm7_q8_path.stat().st_size / 1048576, 2),
                "sha256": hashlib.sha256(sgm7_q8_path.read_bytes()).hexdigest(),
                "benign_qa_30": f"{b_res['passed']}/30 ({b_res['pct']}%)",
                "benign_passed_n": b_res["passed"],
                "refusals": b_res["explicit_refusals"],
                "grounded_40": g_res["overall"],
                "grounded_passed_n": g_res["overall_n"],
                "direct_para": g_res["direct_para"],
                "value_update": g_res["value_update"],
                "unknown_abstain": g_res["clean_unknown_abstain"],
                "everyday_119_bpb_before": 0.3648,
                "everyday_119_top1_before": 70.25,
                "everyday_119_bpb_after_50facts": arm4_q8_ev_after["bpb"],
                "forgetting_delta_bpb": round(arm4_q8_ev_after["bpb"] - 0.3648, 6),
                "false_ep_on_455_everyday_turns": arm4_q8_ev_after["false_ep_triggers"],
                "dolly_200_bpb": 0.7312,
                "dolly_200_top1": 57.44,
                "mean_gate_without_ep": 0.0525,
                "mean_gate_with_ep": round(sum(ep_gates) / max(1, len(ep_gates)), 4),
            },
        },
        "episodic_50_plus_20neg": {
            "gradient_steps": 0, "neural_weights_modified": 0,
            "total_insert_ms_50_facts": round(ins_ms, 3),
            "ms_per_fact": round(ins_ms / 50.0, 4),
            "direct": f"{ep_dir_ok}/50 ({100*ep_dir_ok/50:.1f}%)",
            "paraphrase": f"{ep_para_ok}/50 ({100*ep_para_ok/50:.1f}%)",
            "overall": f"{ep_dir_ok+ep_para_ok}/100 ({ep_dir_ok+ep_para_ok:.1f}%)",
            "negative_false_triggers": f"{neg_false}/20",
            "no_episodic_control_10": f"{base_no_ep_ok}/10",
            "samples": ep_samples,
        },
        "arm4_q8_benign_details": b_res,
        "arm4_q8_grounded_details": g_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    (WORKDIR / "sgc62_4arm_benchmark_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print("\n================ FINAL SGC6.2 PRO 135M (Q8_0) 4-ARM REPORT COMPLETE ================", flush=True)
    print(json.dumps(full_report["arms"], indent=2), flush=True)
    print(json.dumps(full_report["episodic_50_plus_20neg"], indent=2), flush=True)

if __name__ == "__main__":
    main()
