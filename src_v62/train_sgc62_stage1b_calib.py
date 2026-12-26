#!/usr/bin/env python3
"""
SGC6.2-135M Stage-1b Balanced Calibration (150 steps, ~6 min on GTX 1650)
==========================================================================
Fixes the validation-observed over-abstention (val_sq_ans dropped 16/40 -> 7/40
when training had 40% abstentions!) by continuing gently from sgc62_lora_best
(lr=6e-5 cosine, 150 steps) on a balanced zero-leak mix:
  - 45% Answerable Reading (SQuAD v2 ans + disjoint syn_bind + syn_update)
  - 15% Unanswerable Abstention (SQuAD v2 unans + disjoint syn_abstain)
  - 40% General Chat / World Knowledge / Coding / Math (Everyday train + Dolly + GSM8K)
Accepts the calibrated adapter ONLY if validation composite on val_sgc62_stage1.jsonl
beats Stage-1's 0.6321 (ZERO test contact during selection!).
"""
import json, math, pathlib, random, re, sys, time
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

WORKDIR = pathlib.Path("/workspace/agy-sgc62-135m-20261225")
MID = "HuggingFaceTB/SmolLM2-135M-Instruct"
LORA_IN = WORKDIR / "checkpoints" / "sgc62_lora_best"
LORA_OUT = WORKDIR / "checkpoints" / "sgc62_lora_calib"
ABSTAIN_RE = re.compile(r"not stated|not mentioned|not provided|not specified|no information|does not (say|state|mention|specify)|cannot be determined", re.I)

sys.path.insert(0, str(WORKDIR))
from train_sgc62_lora_fast import tokenize_conversations, collate_batch, masked_lm_loss, make_bucketed_batches

def main():
    torch.manual_seed(20261226)
    random.seed(20261226)
    rng = random.Random(20261226)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Print prior episodic summary cleanly
    rep = json.loads((WORKDIR / "sgc62_4arm_benchmark_report.json").read_text())
    print("PRIOR_Q4_EPISODIC_50:", json.dumps({k: v for k, v in rep["episodic_50_plus_20neg"].items() if k != "samples"}), flush=True)

    # Re-balance strictly from leak-verified train_sgc62_stage1.jsonl!
    raw_tr = [json.loads(l) for l in (WORKDIR / "train_sgc62_stage1.jsonl").read_text("utf-8").splitlines() if l.strip()]
    by_tag = {}
    for r in raw_tr:
        by_tag.setdefault(r["tag"], []).append(r)
    for v in by_tag.values(): rng.shuffle(v)

    # Target ~2,400 balanced calibration examples (150 steps * batch 8 = 1,200 ex passes)
    # 45% answerable grounded (squad2_ans + syn_bind + syn_update), 15% abstain, 40% general QA/chat
    calib_rows = []
    calib_rows.extend(by_tag.get("squad2_ans", [])[:550])
    calib_rows.extend(by_tag.get("syn_bind", [])[:350])
    calib_rows.extend(by_tag.get("syn_update", [])[:250])
    calib_rows.extend(by_tag.get("squad2_unans", [])[:200])
    calib_rows.extend(by_tag.get("syn_abstain", [])[:160])
    calib_rows.extend(by_tag.get("dolly_chat", [])[:450])
    calib_rows.extend(by_tag.get("dolly_ctx", [])[:150])
    calib_rows.extend(by_tag.get("everyday_train", [])[:350])
    calib_rows.extend(by_tag.get("gsm8k_concise", [])[:150])
    rng.shuffle(calib_rows)
    calib_path = WORKDIR / "train_sgc62_stage1b_calib.jsonl"
    calib_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in calib_rows) + "\n", encoding="utf-8")

    train_items, _ = tokenize_conversations(calib_path, tok, max_len=320)
    print(f"Stage-1b balanced calibration pool: {len(train_items)} examples (zero-leak subset of train_sgc62_stage1)", flush=True)

    base = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16).to(device)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(LORA_IN), is_trainable=True)
    trainable = [p for p in model.parameters() if p.requires_grad]

    STEPS = 160
    MICRO = 2
    ACCUM = 4
    PEAK_LR = 6.0e-5
    MIN_LR = 5.0e-6
    opt = torch.optim.AdamW(trainable, lr=PEAK_LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    batches = make_bucketed_batches(train_items, MICRO, rng)
    b_cur = 0
    t0 = time.time()
    rloss, rn = 0.0, 0
    for step in range(1, STEPS + 1):
        model.train()
        prog = (step - 1) / max(1, STEPS - 1)
        lr = MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups: pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(ACCUM):
            if b_cur >= len(batches):
                batches = make_bucketed_batches(train_items, MICRO, rng)
                b_cur = 0
            batch = [train_items[i] for i in batches[b_cur]]
            b_cur += 1
            ids, attn, labs = collate_batch(batch, pad_id, device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                l_raw, _ = masked_lm_loss(model, ids, attn, labs, reduction="mean")
                loss = l_raw / ACCUM
            scaler.scale(loss).backward()
            sl += float(loss.item())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        rloss += sl; rn += 1
        if step in (1, 40, 80, 120, STEPS):
            print(f"[Stage-1b step {step:3d}/{STEPS}] loss={rloss/rn:.4f} lr={lr:.2e} elapsed={time.time()-t0:.0f}s", flush=True)
            rloss, rn = 0.0, 0

    LORA_OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(LORA_OUT)

    # Validate STRICTLY on val_sgc62_stage1.jsonl (exact same val composite as WiSE-FT sweep!)
    model.eval()
    val_rows = [json.loads(l) for l in (WORKDIR / "val_sgc62_stage1.jsonl").read_text("utf-8").splitlines() if l.strip()]
    val_ev = [r for r in val_rows if r["tag"] == "everyday_train"][:50]
    val_sq_a = [r for r in val_rows if r["tag"] == "val_squad2_ans"][:40]
    val_sq_u = [r for r in val_rows if r["tag"] == "val_squad2_unans"][:40]
    val_syn = [r for r in val_rows if r["tag"].startswith("syn_")][:60]

    @torch.no_grad()
    def gen_one(msgs, max_new=32):
        enc = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        plen = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][plen:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def eval_ev_nll():
        tot_nll, tot_tok = 0.0, 0
        inner = model.base_model.model
        for r in val_ev:
            msgs = r["messages"]
            full = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
            if not isinstance(full, list): full = full["input_ids"]
            ps = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
            if not isinstance(ps, list): ps = ps["input_ids"]
            s_i = len(ps)
            if s_i >= len(full) or len(full) > 512: continue
            inp = torch.tensor([full], dtype=torch.long, device=device)
            h = inner.model(inp).last_hidden_state[0, s_i-1:-1]
            lg = inner.lm_head(h).float()
            tg = inp[0, s_i:]
            tot_nll += float(F.cross_entropy(lg, tg, reduction="sum").item())
            tot_tok += int(tg.numel())
        return tot_nll / max(1, tot_tok)

    ev_nll = eval_ev_nll()
    sq_a_ok = sum(1 for r in val_sq_a if r["messages"][-1]["content"].lower() in (rep := gen_one(r["messages"], 28)).lower() and not ABSTAIN_RE.search(rep))
    sq_u_ok = sum(1 for r in val_sq_u if ABSTAIN_RE.search(gen_one(r["messages"], 20)))
    syn_ok = 0
    for r in val_syn:
        rep = gen_one(r["messages"], 24)
        exp = r["messages"][-1]["content"]
        if "not stated" in exp.lower():
            if ABSTAIN_RE.search(rep): syn_ok += 1
        else:
            if exp.lower() in rep.lower() and not ABSTAIN_RE.search(rep): syn_ok += 1
    comp = (sq_a_ok/len(val_sq_a) + sq_u_ok/len(val_sq_u) + syn_ok/len(val_syn)) / 3.0 - 0.15 * max(0.0, ev_nll - 0.90)
    print(f"\n[STAGE-1B VAL] ev_nll={ev_nll:.4f} | sq_ans={sq_a_ok}/40 (was 7/40!) | sq_unans={sq_u_ok}/40 | syn={syn_ok}/60 | comp={comp:.4f} (was 0.6321)", flush=True)

    accepted = comp > 0.6321
    if accepted:
        del model, base, opt
        torch.cuda.empty_cache()
        fresh = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16).to(device)
        merged = PeftModel.from_pretrained(fresh, str(LORA_OUT)).merge_and_unload()
        merged_dir = WORKDIR / "checkpoints" / "sgc62_stage1_merged_fp16"
        merged.save_pretrained(merged_dir)
        tok.save_pretrained(merged_dir)
        print("ACCEPTED Stage-1b calibrated weights -> updated checkpoints/sgc62_stage1_merged_fp16!", flush=True)
    else:
        print("KEPT Stage-1 weights (Stage-1b val composite did not exceed 0.6321).", flush=True)

    (WORKDIR / "stage1b_val_result.json").write_text(json.dumps({
        "accepted": accepted, "ev_nll": round(ev_nll, 4),
        "val_sq_ans": f"{sq_a_ok}/40", "val_sq_unans": f"{sq_u_ok}/40",
        "val_syn": f"{syn_ok}/60", "val_composite": round(comp, 4), "prev_composite": 0.6321
    }, indent=2))

if __name__ == "__main__":
    main()
