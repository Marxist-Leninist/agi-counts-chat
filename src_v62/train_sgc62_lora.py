#!/usr/bin/env python3
"""
SGC6.2-135M Stage-1 LoRA Fine-Tuning + Arm 3 (LoRA-Only) Complete Held-Out Evaluation
======================================================================================
Trains LoRA (r=16, alpha=32) on Apache-2.0 SmolLM2-135M-Instruct over our 100% zero-leak
dataset (Everyday train + concise Dolly + GSM8K + SQuAD v2 ans/unans + disjoint synthetic
multi-fact binding/update/abstention) with strict assistant-only loss masking.
"""
import json, math, os, pathlib, random, sys, time
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

WORKDIR = pathlib.Path("/workspace/agy-sgc62-135m-20261225")
MID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MAX_LEN = 384
MICRO_BATCH = 4
GRAD_ACCUM = 4
TOTAL_STEPS = 850
WARMUP_STEPS = 60
PEAK_LR = 1.5e-4
MIN_LR = 1.5e-5
SEED = 20261225

sys.path.insert(0, str(WORKDIR))
from eval_suite import eval_hf_model
from check_everyday_and_ds import eval_everyday_bpb

def tokenize_conversations(path: pathlib.Path, tok, max_len: int = MAX_LEN):
    items = []
    skipped = 0
    for line in path.read_text("utf-8").splitlines():
        if not line.strip(): continue
        row = json.loads(line)
        msgs = row["messages"]
        full_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
        if not isinstance(full_ids, list): full_ids = full_ids["input_ids"]
        if len(full_ids) > max_len:
            skipped += 1
            continue
        labels = [-100] * len(full_ids)
        cur = []
        for m in msgs:
            if m["role"] != "assistant":
                cur.append(m)
            else:
                p_start = tok.apply_chat_template(cur, tokenize=True, add_generation_prompt=True)
                if not isinstance(p_start, list): p_start = p_start["input_ids"]
                cur.append(m)
                p_end = tok.apply_chat_template(cur, tokenize=True, add_generation_prompt=False)
                if not isinstance(p_end, list): p_end = p_end["input_ids"]
                s_idx = len(p_start)
                e_idx = min(len(p_end), len(full_ids))
                for j in range(s_idx, e_idx):
                    labels[j] = full_ids[j]
        if any(x != -100 for x in labels):
            items.append((full_ids, labels))
    return items, skipped

def collate_batch(batch, pad_id: int, device):
    max_t = max(len(x[0]) for x in batch)
    # Round up to multiple of 8 for Tensor Core efficiency
    max_t = ((max_t + 7) // 8) * 8
    B = len(batch)
    ids = torch.full((B, max_t), pad_id, dtype=torch.long)
    attn = torch.zeros((B, max_t), dtype=torch.long)
    labs = torch.full((B, max_t), -100, dtype=torch.long)
    for i, (inp, lab) in enumerate(batch):
        L = len(inp)
        ids[i, :L] = torch.tensor(inp, dtype=torch.long)
        attn[i, :L] = 1
        labs[i, :L] = torch.tensor(lab, dtype=torch.long)
    return ids.to(device), attn.to(device), labs.to(device)

@torch.no_grad()
def eval_val_loss(model, val_items, pad_id, device):
    model.eval()
    tot_loss = 0.0
    tot_toks = 0
    for i in range(0, len(val_items), 8):
        ids, attn, labs = collate_batch(val_items[i:i+8], pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=ids, attention_mask=attn)
            logits = out.logits[:, :-1, :].contiguous().float()
            target = labs[:, 1:].contiguous()
            n_valid = int((target != -100).sum().item())
            if n_valid > 0:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), target.view(-1), ignore_index=-100, reduction="sum")
                tot_loss += float(loss.item())
                tot_toks += n_valid
    return tot_loss / max(1, tot_toks)

@torch.no_grad()
def eval_dolly_bpb(model, tok, dolly_rows, label="model"):
    model.eval()
    tot_nll = 0.0
    tot_toks = 0
    tot_bytes = 0
    tot_top1 = 0
    for r in dolly_rows:
        msgs = r["messages"]
        full_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
        if not isinstance(full_ids, list): full_ids = full_ids["input_ids"]
        p_start = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
        if not isinstance(p_start, list): p_start = p_start["input_ids"]
        s_idx = len(p_start)
        if s_idx >= len(full_ids) or len(full_ids) > 1024: continue
        tot_bytes += len((msgs[-1]["content"] + "\n").encode("utf-8"))
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        out = model(inp)
        logits = out.logits[0, s_idx-1:-1].float()
        targets = inp[0, s_idx:]
        tot_nll += float(F.cross_entropy(logits, targets, reduction="sum").item())
        tot_top1 += int((logits.argmax(dim=-1) == targets).sum().item())
        tot_toks += int(targets.numel())
    bits = tot_nll / math.log(2.0)
    bpb = bits / max(1, tot_bytes)
    ppl = math.exp(tot_nll / max(1, tot_toks))
    acc = 100.0 * tot_top1 / max(1, tot_toks)
    res = {"label": label, "examples": len(dolly_rows), "asst_bytes": tot_bytes, "asst_tokens": tot_toks,
           "bpb": round(bpb, 4), "tok_ppl": round(ppl, 2), "top1_acc_pct": round(acc, 2)}
    print(f"[DOLLY-200 {label}] bpb={res['bpb']:.4f} | ppl={res['tok_ppl']:.2f} | top1={res['top1_acc_pct']:.2f}%")
    return res

def main():
    torch.manual_seed(SEED)
    random.seed(SEED)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    print("Tokenizing train & val splits...", flush=True)
    t0 = time.time()
    train_items, sk_tr = tokenize_conversations(WORKDIR / "train_sgc62_stage1.jsonl", tok)
    val_items, sk_va = tokenize_conversations(WORKDIR / "val_sgc62_stage1.jsonl", tok)
    print(f"Tokenized: train={len(train_items)} (skipped>{MAX_LEN}={sk_tr}), val={len(val_items)} (skipped={sk_va}) in {time.time()-t0:.1f}s", flush=True)

    # First evaluate Stock SmolLM2-135M on non-SmolTalk DOLLY_VAL_200!
    dolly_rows = json.loads((WORKDIR / "dolly_val_200.json").read_text("utf-8"))
    ev_convs = json.loads((WORKDIR / "everyday_test_119.json").read_text("utf-8"))

    base_model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16).to(device)
    stock_dolly = eval_dolly_bpb(base_model, tok, dolly_rows, "stock_smollm2_135m_fp16")
    (WORKDIR / "baseline_stock_dolly200.json").write_text(json.dumps(stock_dolly, indent=2))

    # Configure LoRA r=16 on all 7 linear layers
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lcfg)
    model.print_trainable_parameters()

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=PEAK_LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    def get_lr(step: int) -> float:
        if step < WARMUP_STEPS:
            return PEAK_LR * (step + 1) / WARMUP_STEPS
        prog = (step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS)
        return MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1.0 + math.cos(math.pi * prog))

    v0 = eval_val_loss(model, val_items, pad_id, device)
    print(f"[step 0] val_nll={v0:.4f}", flush=True)
    best_val = v0
    best_dir = WORKDIR / "checkpoints" / "sgc62_lora_best"
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)

    rng = random.Random(SEED)
    order = list(range(len(train_items)))
    rng.shuffle(order)
    cursor = 0
    history = [{"step": 0, "val_nll": round(v0, 4)}]

    t_start = time.time()
    running_loss = 0.0
    running_n = 0

    for step in range(1, TOTAL_STEPS + 1):
        model.train()
        lr = get_lr(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(GRAD_ACCUM):
            if cursor + MICRO_BATCH > len(order):
                rng.shuffle(order)
                cursor = 0
            batch = [train_items[idx] for idx in order[cursor:cursor+MICRO_BATCH]]
            cursor += MICRO_BATCH
            ids, attn, labs = collate_batch(batch, pad_id, device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=ids, attention_mask=attn)
                logits = out.logits[:, :-1, :].contiguous()
                target = labs[:, 1:].contiguous()
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), target.view(-1), ignore_index=-100) / GRAD_ACCUM
            scaler.scale(loss).backward()
            step_loss += float(loss.item())

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()

        running_loss += step_loss
        running_n += 1

        if step % 50 == 0 or step == 1 or step == TOTAL_STEPS:
            avg_l = running_loss / max(1, running_n)
            elapsed = time.time() - t_start
            sps = step / max(1e-6, elapsed)
            eta = (TOTAL_STEPS - step) / max(1e-6, sps)
            vram_mb = torch.cuda.max_memory_allocated() / 1e6
            print(f"[step {step:4d}/{TOTAL_STEPS}] train_loss={avg_l:.4f} lr={lr:.2e} vram={vram_mb:.0f}MB elapsed={elapsed:.0f}s eta={eta:.0f}s", flush=True)
            running_loss, running_n = 0.0, 0

        if step in (200, 400, 600, TOTAL_STEPS):
            vl = eval_val_loss(model, val_items, pad_id, device)
            history.append({"step": step, "val_nll": round(vl, 4), "elapsed_s": round(time.time() - t_start, 1)})
            tag = ""
            if vl < best_val:
                best_val = vl
                model.save_pretrained(best_dir)
                tag = " *BEST*"
            print(f"  >>> [VAL step {step}] val_nll={vl:.4f}{tag}", flush=True)

    train_s = time.time() - t_start
    print(f"\nStage-1 LoRA complete in {train_s:.1f}s (best_val_nll={best_val:.4f}). Merging best checkpoint...", flush=True)

    # Clean merge of best LoRA into fresh FP16 base
    del model, base_model, opt
    torch.cuda.empty_cache()
    fresh = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16).to(device)
    merged = PeftModel.from_pretrained(fresh, str(best_dir)).merge_and_unload()
    merged_dir = WORKDIR / "checkpoints" / "sgc62_stage1_merged_fp16"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    print(f"Saved merged Stage-1 FP16 model to {merged_dir}", flush=True)

    # Run complete Arm 3 (LoRA-Only) held-out evaluation!
    qa_res = eval_hf_model(merged, tok, "arm3_sgc62_135m_lora_only_fp16")
    ev_res = eval_everyday_bpb(merged, tok, ev_convs, "arm3_sgc62_135m_lora_only_fp16")
    dl_res = eval_dolly_bpb(merged, tok, dolly_rows, "arm3_sgc62_135m_lora_only_fp16")

    report = {
        "arm": "arm3_sgc62_135m_lora_only_fp16",
        "train_seconds": round(train_s, 1),
        "total_steps": TOTAL_STEPS,
        "best_val_nll": round(best_val, 4),
        "val_history": history,
        "qa_and_grounded": qa_res,
        "everyday_119": ev_res,
        "dolly_200": dl_res,
        "stock_dolly_200": stock_dolly,
    }
    (WORKDIR / "arm3_lora_only_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== ARM 3 COMPLETE ===")
    print(f"  BENIGN_QA_30 : {qa_res['benign_qa_30']['passed']}/30 ({qa_res['benign_qa_30']['pct']}%) | refusals={qa_res['benign_qa_30']['explicit_refusals']}")
    print(f"  GROUNDED_40  : {qa_res['grounded_40']['overall']} | direct+para={qa_res['grounded_40']['direct_para']} | update={qa_res['grounded_40']['value_update']} | abstain={qa_res['grounded_40']['clean_unknown_abstain']}")
    print(f"  EVERYDAY_119 : bpb={ev_res['bpb_raw_bytes']:.4f} | top1={ev_res['top1_acc_pct']:.2f}%")
    print(f"  DOLLY_200    : bpb={dl_res['bpb']:.4f} vs stock={stock_dolly['bpb']:.4f}")

if __name__ == "__main__":
    main()
