#!/usr/bin/env python3
import json, pathlib, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WORKDIR = pathlib.Path("/workspace/agy-sgc62-135m-20261225")
STAGE1_DIR = WORKDIR / "checkpoints" / "sgc62_stage1_merged_fp16"
sys.path.insert(0, str(WORKDIR))
from stage2_countres_and_export import quantize_q4_0_g32, eval_bpb_with_gate, generate_countres, StaticCounts49k, CountResidualGate
from eval_suite import eval_hf_model

def quantize_q8_0_g32(w_f32: np.ndarray):
    R, C = w_f32.shape
    nb = C // 32
    w = w_f32.reshape(R * nb, 32)
    amax = np.max(np.abs(w), axis=1)
    sc16 = (amax / 127.0).astype(np.float16)
    sc32 = sc16.astype(np.float32)
    inv = np.where(sc32 > 0, 1.0 / sc32, 0.0)[:, None]
    q = np.clip(np.round(w * inv), -127, 127).astype(np.int8)
    deq = (q.astype(np.float32) * sc32[:, None]).reshape(R, C)
    return sc16.view(np.uint16), q, deq

def apply_quant(base_sd, mode: str):
    out = {}
    tot_bytes = 0
    for k, v in base_sd.items():
        if k == "lm_head.weight":
            continue
        arr = v.float().cpu().numpy()
        if arr.ndim == 2 and arr.shape[1] % 32 == 0:
            use_q8 = (
                mode == "full_q8"
                or (mode == "q8_emb_q4_layers" and "embed_tokens" in k)
                or (mode == "q8_emb_down_q4_rest" and ("embed_tokens" in k or "down_proj" in k or "o_proj" in k or "layers.0." in k or "layers.29." in k))
            )
            if use_q8:
                sc, q, deq = quantize_q8_0_g32(arr)
                tot_bytes += sc.nbytes + q.nbytes
            else:
                sc, q, deq = quantize_q4_0_g32(arr)
                tot_bytes += sc.nbytes + q.nbytes
            out[k] = torch.from_numpy(deq).to(v.dtype)
        else:
            out[k] = v.clone()
            tot_bytes += arr.size * 4
    out["lm_head.weight"] = out["model.embed_tokens.weight"]
    return out, tot_bytes

def main():
    rep = json.loads((WORKDIR / "sgc62_4arm_benchmark_report.json").read_text())
    print("=== PRIOR 4-ARM REPORT SUMMARY ===")
    print(json.dumps(rep["arms"], indent=2))
    print("EPISODIC_50:", json.dumps({k: v for k, v in rep["episodic_50_plus_20neg"].items() if k != "samples"}, indent=2))

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(STAGE1_DIR))
    ev_convs = json.loads((WORKDIR / "everyday_test_119.json").read_text("utf-8"))
    dolly_rows = json.loads((WORKDIR / "dolly_val_200.json").read_text("utf-8"))
    model = AutoModelForCausalLM.from_pretrained(str(STAGE1_DIR), dtype=torch.float16).to(device)
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print("\n=== QUANTIZATION ABLATION (EXACT SGC6.2-135M WEIGHTS) ===", flush=True)
    for mode in ["q8_emb_q4_layers", "q8_emb_down_q4_rest", "full_q8"]:
        q_sd, nbytes = apply_quant(base_sd, mode)
        model.load_state_dict(q_sd, strict=True)
        ev = eval_bpb_with_gate(model, tok, ev_convs, None, None, None, False, f"{mode}_ev119")
        dl = eval_bpb_with_gate(model, tok, dolly_rows, None, None, None, True, f"{mode}_dolly200")
        qa = eval_hf_model(model, tok, mode)
        print(f">>> [{mode}] size={nbytes/1048576:.2f} MiB | ev_bpb={ev['bpb']} | dl_bpb={dl['bpb']} | BENIGN={qa['benign_qa_30']['passed']}/30 | GROUNDED={qa['grounded_40']['overall']} (dp={qa['grounded_40']['direct_para']}, upd={qa['grounded_40']['value_update']}, abs={qa['grounded_40']['clean_unknown_abstain']})", flush=True)

if __name__ == "__main__":
    main()
