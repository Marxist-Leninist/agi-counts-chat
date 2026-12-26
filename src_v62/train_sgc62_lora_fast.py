#!/usr/bin/env python3
"""
SGC6.2-135M Fast Length-Bucketed Stage-1 LoRA Fine-Tuning + Arm 3 Evaluation
============================================================================
Length-bucketed batching eliminates padding waste (~2.5x fewer padded tokens),
micro_batch=2 + grad_accum=4 (batch=8), 750 optimizer steps = 6,000 examples.
"""
import json, math, os, pathlib, random, sys, time
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

WORKDIR = pathlib.Path("/workspace/agy-sgc62-135m-20261225")
MID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MAX_LEN = 320
MICRO_BATCH = 2
GRAD_ACCUM = 4
TOTAL_STEPS = 750
WARMUP_STEPS = 50
PEAK_LR = 1.8e-4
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

def make_bucketed_batches(items, batch_size: int, rng: random.Random):
    idx = list(range(len(items)))
    idx.sort(key=lambda i: len(items[i][0]) + rng.randint(-12, 12))
    batches = [idx[k:k+batch_size] for k in range(0, len(idx) - batch_size + 1, batch_size)]
    rng.shuffle(batches)
    return batches

def collate_batch(batch, pad_id: int, device):
    max_t = max(len(x[0]) for x in batch)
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


def masked_lm_loss(model, ids, attn, labs, reduction="mean"):
    # Compute lm_head ONLY on valid assistant tokens (target != -100) -> 6x less VRAM, 4x faster, mathematically identical!
    # Unwrap PeftModel -> LlamaForCausalLM -> (.model + .lm_head)
    inner = model.base_model.model if hasattr(model, "base_model") else model
    h = inner.model(input_ids=ids, attention_mask=attn).last_hidden_state
    h_shift = h[:, :-1, :]
    t_shift = labs[:, 1:]
    mask = (t_shift != -100)
    n_valid = int(mask.sum().item())
    if n_valid == 0:
        return h.sum() * 0.0, 0
    h_sel = h_shift[mask]
    t_sel = t_shift[mask]
    logits_sel = inner.lm_head(h_sel).float()
    loss = F.cross_entropy(logits_sel, t_sel, reduction=reduction)
    return loss, n_valid

@torch.no_grad()
def eval_val_loss(model, val_items, pad_id, device):
    model.eval()
    tot_loss, tot_toks = 0.0, 0
    s_val = sorted(val_items, key=lambda x: len(x[0]))
    for i in range(0, len(s_val), 4):
        ids, attn, labs = collate_batch(s_val[i:i+4], pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss, n_valid = masked_lm_loss(model, ids, attn, labs, reduction="sum")
            if n_valid > 0:
                tot_loss += float(loss.item())
                tot_toks += n_valid
    return tot_loss / max(1, tot_toks)

@torch.no_grad()
def eval_dolly_bpb(model, tok, dolly_rows, label="model"):
    model.eval()
    tot_nll, tot_toks, tot_bytes, tot_top1 = 0.0, 0, 0, 0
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
    res = {"label": label, "examples": len(dolly_rows), "asst_bytes": tot_bytes, "asst_tokens": tot_toks,
           "bpb": round(bits / max(1, tot_bytes), 4),
           "tok_ppl": round(math.exp(tot_nll / max(1, tot_toks)), 2),
           "top1_acc_pct": round(100.0 * tot_top1 / max(1, tot_toks), 2)}
    print(f"[DOLLY-200 {label}] bpb={res['bpb']:.4f} | ppl={res['tok_ppl']:.2f} | top1={res['top1_acc_pct']:.2f}%", flush=True)
    return res

def main():
    torch.manual_seed(SEED)
    random.seed(SEED)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    t0 = time.time()
    train_items, sk_tr = tokenize_conversations(WORKDIR / "train_sgc62_stage1.jsonl", tok)
    val_items, sk_va = tokenize_conversations(WORKDIR / "val_sgc62_stage1.jsonl", tok)
    avg_len = sum(len(x[0]) for x in train_items) / max(1, len(train_items))
    print(f"FAST_BUCKETED Tokenized: train={len(train_items)} (avg_len={avg_len:.1f}, skipped>{MAX_LEN}={sk_tr}), val={len(val_items)} in {time.time()-t0:.1f}s", flush=True)

    dolly_rows = json.loads((WORKDIR / "dolly_val_200.json").read_text("utf-8"))
    ev_convs = json.loads((WORKDIR / "everyday_test_119.json").read_text("utf-8"))
    stock_dolly = json.loads((WORKDIR / "baseline_stock_dolly200.json").read_text("utf-8"))

    base_model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16).to(device)
    base_model.config.use_cache = False
    # Masked lm_head fits easily in ~1.2GB without checkpointing!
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
    batches = make_bucketed_batches(train_items, MICRO_BATCH, rng)
    b_cur = 0
    history = [{"step": 0, "val_nll": round(v0, 4)}]

    t_start = time.time()
    running_loss, running_n = 0.0, 0

    for step in range(1, TOTAL_STEPS + 1):
        model.train()
        lr = get_lr(step - 1)
        for pg in opt.param_groups: pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(GRAD_ACCUM):
            if b_cur >= len(batches):
                batches = make_bucketed_batches(train_items, MICRO_BATCH, rng)
                b_cur = 0
            batch = [train_items[idx] for idx in batches[b_cur]]
            b_cur += 1
            ids, attn, labs = collate_batch(batch, pad_id, device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss_raw, _ = masked_lm_loss(model, ids, attn, labs, reduction="mean")
                loss = loss_raw / GRAD_ACCUM
            scaler.scale(loss).backward()
            step_loss += float(loss.item())

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()

        running_loss += step_loss
        running_n += 1

        if step in (1, 10, 25) or step % 50 == 0 or step == TOTAL_STEPS:
            avg_l = running_loss / max(1, running_n)
            elapsed = time.time() - t_start
            sps = step / max(1e-6, elapsed)
            eta = (TOTAL_STEPS - step) / max(1e-6, sps)
            vram_mb = torch.cuda.max_memory_allocated() / 1e6
            print(f"[step {step:4d}/{TOTAL_STEPS}] train_loss={avg_l:.4f} lr={lr:.2e} vram={vram_mb:.0f}MB elapsed={elapsed:.0f}s eta={eta:.0f}s", flush=True)
            running_loss, running_n = 0.0, 0

        if step in (150, 350, 550, TOTAL_STEPS):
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

    del model, base_model, opt
    torch.cuda.empty_cache()
    fresh = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16).to(device)
    merged = PeftModel.from_pretrained(fresh, str(best_dir)).merge_and_unload()
    merged_dir = WORKDIR / "checkpoints" / "sgc62_stage1_merged_fp16"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    print(f"Saved merged Stage-1 FP16 model to {merged_dir}", flush=True)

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
