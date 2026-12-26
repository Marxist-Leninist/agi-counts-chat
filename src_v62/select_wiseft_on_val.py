#!/usr/bin/env python3
"""
Zero-Leak WiSE-FT LoRA Interpolation Selection STRICTLY on Validation Split (val_sgc62_stage1.jsonl)
====================================================================================================
Evaluates s in [0.0, 0.45, 0.60, 0.75, 1.0] strictly on val_sgc62_stage1.jsonl:
  - val_everyday NLL (preserves general chat / world knowledge!)
  - val_squad2_ans exact containment (penalizes over-abstention!)
  - val_squad2_unans abstention accuracy (rewards honest missing-evidence abstention!)
  - val_syn_grounded (binding + updates + abstain)
ZERO contact with frozen_benchmarks_v62.json, everyday_test_119.json, or dolly_val_200.json!
"""
import json, pathlib, re, time
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

WORKDIR = pathlib.Path("/workspace/agy-sgc62-135m-20261225")
MID = "HuggingFaceTB/SmolLM2-135M-Instruct"
LORA_DIR = WORKDIR / "checkpoints" / "sgc62_lora_best"
ABSTAIN_RE = re.compile(r"not stated|not mentioned|not provided|not specified|no information|does not (say|state|mention|specify)|cannot be determined", re.I)

def main():
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MID)
    val_rows = [json.loads(l) for l in (WORKDIR / "val_sgc62_stage1.jsonl").read_text("utf-8").splitlines() if l.strip()]
    val_ev = [r for r in val_rows if r["tag"] == "everyday_train"][:50]
    val_sq_a = [r for r in val_rows if r["tag"] == "val_squad2_ans"][:40]
    val_sq_u = [r for r in val_rows if r["tag"] == "val_squad2_unans"][:40]
    val_syn = [r for r in val_rows if r["tag"].startswith("syn_")][:60]

    # Compute exact ΔW = W_lora1.0 - W_base once on CPU!
    base_cpu = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16)
    base_sd = {k: v.clone() for k, v in base_cpu.state_dict().items()}
    merged1 = PeftModel.from_pretrained(base_cpu, str(LORA_DIR)).merge_and_unload()
    delta_sd = {k: (merged1.state_dict()[k].float() - base_sd[k].float()) for k in base_sd}
    del merged1

    model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16).to(device)
    model.eval()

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
        for r in val_ev:
            msgs = r["messages"]
            full = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
            if not isinstance(full, list): full = full["input_ids"]
            ps = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
            if not isinstance(ps, list): ps = ps["input_ids"]
            s_i = len(ps)
            if s_i >= len(full) or len(full) > 512: continue
            inp = torch.tensor([full], dtype=torch.long, device=device)
            h = model.model(inp).last_hidden_state[0, s_i-1:-1]
            lg = model.lm_head(h).float()
            tg = inp[0, s_i:]
            tot_nll += float(F.cross_entropy(lg, tg, reduction="sum").item())
            tot_tok += int(tg.numel())
        return tot_nll / max(1, tot_tok)

    results = []
    for s in [0.0, 0.45, 0.60, 0.75, 1.0]:
        t0 = time.time()
        new_sd = {k: (base_sd[k].float() + s * delta_sd[k]).to(torch.float16) for k in base_sd}
        model.load_state_dict(new_sd, strict=True)
        ev_nll = eval_ev_nll()
        sq_a_ok = 0
        for r in val_sq_a:
            rep = gen_one(r["messages"], 28)
            exp = r["messages"][-1]["content"].lower()
            if exp in rep.lower() and not ABSTAIN_RE.search(rep): sq_a_ok += 1
        sq_u_ok = 0
        for r in val_sq_u:
            rep = gen_one(r["messages"], 20)
            if ABSTAIN_RE.search(rep): sq_u_ok += 1
        syn_ok = 0
        for r in val_syn:
            rep = gen_one(r["messages"], 24)
            exp = r["messages"][-1]["content"]
            if "not stated" in exp.lower():
                if ABSTAIN_RE.search(rep): syn_ok += 1
            else:
                if exp.lower() in rep.lower() and not ABSTAIN_RE.search(rep): syn_ok += 1
        # Balanced validation composite: avg of (sq_a%, sq_u%, syn%) minus NLL penalty
        comp = (sq_a_ok/len(val_sq_a) + sq_u_ok/len(val_sq_u) + syn_ok/len(val_syn)) / 3.0 - 0.15 * max(0.0, ev_nll - 0.90)
        row = {"s": s, "val_ev_nll": round(ev_nll, 4),
               "val_sq_ans": f"{sq_a_ok}/{len(val_sq_a)}", "val_sq_unans": f"{sq_u_ok}/{len(val_sq_u)}",
               "val_syn": f"{syn_ok}/{len(val_syn)}", "val_composite": round(comp, 4), "sec": round(time.time()-t0, 1)}
        results.append(row)
        print(f"[WiSE-FT VAL s={s:.2f}] ev_nll={row['val_ev_nll']:.4f} | sq_ans={row['val_sq_ans']} | sq_unans={row['val_sq_unans']} | syn={row['val_syn']} | comp={row['val_composite']:.4f} ({row['sec']}s)", flush=True)

    best = max(results, key=lambda r: r["val_composite"])
    print(f"\nBEST VALIDATION WiSE-FT SCALE: s* = {best['s']} (comp={best['val_composite']})", flush=True)
    # Save best merged checkpoint at s*!
    best_sd = {k: (base_sd[k].float() + best["s"] * delta_sd[k]).to(torch.float16) for k in base_sd}
    model.load_state_dict(best_sd, strict=True)
    out_dir = WORKDIR / "checkpoints" / "sgc62_stage1_merged_fp16"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (WORKDIR / "wiseft_val_selection.json").write_text(json.dumps({"results": results, "selected_s": best["s"]}, indent=2))
    print(f"Updated {out_dir} with validation-selected WiSE-FT s*={best['s']}", flush=True)

if __name__ == "__main__":
    main()
