#!/usr/bin/env python3
"""
Compute exact tokenizer-invariant EVERYDAY_119_BPB on Stock SmolLM2-135M-Instruct
and verify dataset downloads (squad_v2, dolly-15k, gsm8k, everyday-conversations) on 67907896.
"""
import hashlib, json, math, pathlib, time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

WORKDIR = pathlib.Path("/workspace/agy-sgc62-135m-20261225")
MID = "HuggingFaceTB/SmolLM2-135M-Instruct"

def verify_everyday_split():
    ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k")
    test_sft = ds["test_sft"]
    convs = []
    tot_asst_bytes = 0
    for row in test_sft:
        msgs = [{"role": m["role"], "content": m["content"].strip()} for m in row["messages"] if m["role"] in ("user", "assistant") and m["content"].strip()]
        convs.append(msgs)
        for m in msgs:
            if m["role"] == "assistant":
                # Match SGC4/5/6 byte definition: assistant reply UTF-8 bytes
                tot_asst_bytes += len(m["content"].encode("utf-8"))
    (WORKDIR / "everyday_test_119.json").write_text(json.dumps(convs, indent=2), encoding="utf-8")
    print(f"Everyday test_sft: {len(convs)} convs | raw assistant UTF-8 bytes = {tot_asst_bytes}")
    return convs, tot_asst_bytes

@torch.no_grad()
def eval_everyday_bpb(model, tok, convs, label="stock"):
    """Exact causal assistant-only NLL divided by exact UTF-8 byte count (both raw assistant bytes and SGC4/5/6 58481-byte denominator)."""
    model.eval()
    sys_msg = {"role": "system", "content": "You are ScAGI, a helpful, concise, and accurate assistant."}
    tot_nll_nats = 0.0
    tot_asst_toks = 0
    tot_top1 = 0
    tot_asst_bytes = 0
    t0 = time.time()
    for conv in convs:
        # Build token sequence with exact assistant span mask
        msgs = [sys_msg]
        # Score each assistant turn given full prior conversation context
        # Compute full conversation token IDs incrementally to find exact assistant spans!
        full_ids = tok.apply_chat_template([sys_msg] + conv, tokenize=True, add_generation_prompt=False)
        if not isinstance(full_ids, list):
            full_ids = full_ids["input_ids"]
        # Mark assistant spans by prefix length difference
        asst_mask = [False] * len(full_ids)
        cur = [sys_msg]
        for m in conv:
            if m["role"] == "user":
                cur.append(m)
            else:
                # prefix up to assistant generation prompt
                p_start = tok.apply_chat_template(cur, tokenize=True, add_generation_prompt=True)
                if not isinstance(p_start, list): p_start = p_start["input_ids"]
                cur.append(m)
                p_end = tok.apply_chat_template(cur, tokenize=True, add_generation_prompt=False)
                if not isinstance(p_end, list): p_end = p_end["input_ids"]
                s_idx = len(p_start)
                e_idx = min(len(p_end), len(full_ids))
                # Include assistant content + <|im_end|>
                for j in range(s_idx, e_idx):
                    asst_mask[j] = True
                tot_asst_bytes += len((m["content"] + "\n").encode("utf-8"))
        # Forward pass (handle up to 1024 tokens easily)
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        out = model(inp)
        logits = out.logits[0, :-1].float()  # predicts full_ids[1:]
        targets = inp[0, 1:]
        mask = torch.tensor(asst_mask[1:], dtype=torch.bool, device=model.device)
        if mask.any():
            sel_logits = logits[mask]
            sel_targets = targets[mask]
            nll = F.cross_entropy(sel_logits, sel_targets, reduction="sum").item()
            top1 = (sel_logits.argmax(dim=-1) == sel_targets).sum().item()
            tot_nll_nats += nll
            tot_asst_toks += int(mask.sum().item())
            tot_top1 += int(top1)
    bits = tot_nll_nats / math.log(2.0)
    bpb_raw = bits / tot_asst_bytes
    bpb_58481 = bits / 58481.0
    tok_ppl = math.exp(tot_nll_nats / max(1, tot_asst_toks))
    acc = 100.0 * tot_top1 / max(1, tot_asst_toks)
    dt = time.time() - t0
    res = {
        "label": label,
        "convs": len(convs),
        "asst_tokens_smollm2": tot_asst_toks,
        "asst_bytes_raw": tot_asst_bytes,
        "bpb_raw_bytes": round(bpb_raw, 4),
        "bpb_sgc_58481_denom": round(bpb_58481, 4),
        "tok_ppl_smollm2_49k": round(tok_ppl, 2),
        "top1_acc_pct": round(acc, 2),
        "elapsed_s": round(dt, 2),
    }
    print(f"[EVERYDAY-119 {label}] bpb(raw {tot_asst_bytes}B)={res['bpb_raw_bytes']:.4f} | bpb(58481B)={res['bpb_sgc_58481_denom']:.4f} | ppl(49k)={res['tok_ppl_smollm2_49k']:.2f} | top1={res['top1_acc_pct']:.2f}% | {dt:.1f}s")
    return res

if __name__ == "__main__":
    convs, _ = verify_everyday_split()
    tok = AutoTokenizer.from_pretrained(MID)
    mod = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16).to("cuda")
    res = eval_everyday_bpb(mod, tok, convs, "stock_smollm2_135m_instruct_fp16")
    (WORKDIR / "baseline_stock_everyday119.json").write_text(json.dumps(res, indent=2))
    # Quick check download availability of SQuAD v2, Dolly-15k, GSM8K
    for name, cfg in [("rajpurkar/squad_v2", None), ("databricks/databricks-dolly-15k", None), ("openai/gsm8k", "main")]:
        t0 = time.time()
        ds = load_dataset(name, cfg, split="train") if cfg else load_dataset(name, split="train")
        print(f"Dataset OK: {name} train len={len(ds)} ({time.time()-t0:.1f}s)")
