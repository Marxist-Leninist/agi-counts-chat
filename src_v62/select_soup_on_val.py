#!/usr/bin/env python3
"""Zero-Leak Model Soup (Linear Mode Connectivity) strictly on val_sgc62_stage1.jsonl."""
import json, pathlib, re, time
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

WORKDIR = pathlib.Path("/workspace/agy-sgc62-135m-20261225")
MID = "HuggingFaceTB/SmolLM2-135M-Instruct"
ABSTAIN_RE = re.compile(r"not stated|not mentioned|not provided|not specified|no information|does not (say|state|mention|specify)|cannot be determined", re.I)

def main():
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MID)
    val_rows = [json.loads(l) for l in (WORKDIR / "val_sgc62_stage1.jsonl").read_text("utf-8").splitlines() if l.strip()]
    val_ev = [r for r in val_rows if r["tag"] == "everyday_train"][:50]
    val_sq_a = [r for r in val_rows if r["tag"] == "val_squad2_ans"][:40]
    val_sq_u = [r for r in val_rows if r["tag"] == "val_squad2_unans"][:40]
    val_syn = [r for r in val_rows if r["tag"].startswith("syn_")][:60]

    print("Loading Stage-1a (lora_best) and Stage-1b (lora_calib) for zero-leak Model Soup...", flush=True)
    m1a = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16), str(WORKDIR / "checkpoints" / "sgc62_lora_best")).merge_and_unload()
    sd_1a = {k: v.float().cpu() for k, v in m1a.state_dict().items()}
    del m1a
    m1b = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16), str(WORKDIR / "checkpoints" / "sgc62_lora_calib")).merge_and_unload()
    sd_1b = {k: v.float().cpu() for k, v in m1b.state_dict().items()}
    del m1b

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
    for alpha in [0.0, 0.25, 0.45, 0.65]:
        t0 = time.time()
        new_sd = {k: ((1.0 - alpha) * sd_1a[k] + alpha * sd_1b[k]).to(torch.float16) for k in sd_1a}
        model.load_state_dict(new_sd, strict=True)
        ev_nll = eval_ev_nll()
        sq_a_ok = sum(1 for r in val_sq_a if (lambda rep: r["messages"][-1]["content"].lower() in rep.lower() and not ABSTAIN_RE.search(rep))(gen_one(r["messages"], 28)))
        sq_u_ok = sum(1 for r in val_sq_u if ABSTAIN_RE.search(gen_one(r["messages"], 20)))
        syn_ok = 0
        for r in val_syn:
            rep = gen_one(r["messages"], 24)
            exp = r["messages"][-1]["content"]
            if "not stated" in exp.lower():
                if ABSTAIN_RE.search(rep): syn_ok += 1
            elif exp.lower() in rep.lower() and not ABSTAIN_RE.search(rep):
                syn_ok += 1
        comp = (sq_a_ok/len(val_sq_a) + sq_u_ok/len(val_sq_u) + syn_ok/len(val_syn)) / 3.0 - 0.15 * max(0.0, ev_nll - 0.90)
        row = {"alpha_stage1b": alpha, "val_ev_nll": round(ev_nll, 4),
               "val_sq_ans": f"{sq_a_ok}/{len(val_sq_a)}", "val_sq_unans": f"{sq_u_ok}/{len(val_sq_u)}",
               "val_syn": f"{syn_ok}/{len(val_syn)}", "val_composite": round(comp, 4), "sec": round(time.time()-t0, 1)}
        results.append(row)
        print(f"[Model Soup VAL alpha={alpha:.2f}] ev_nll={row['val_ev_nll']:.4f} | sq_ans={row['val_sq_ans']} | sq_unans={row['val_sq_unans']} | syn={row['val_syn']} | comp={row['val_composite']:.4f} ({row['sec']}s)", flush=True)

    best = max(results, key=lambda r: r["val_composite"])
    a_star = best["alpha_stage1b"]
    print(f"\nBEST VALIDATION SOUP: alpha* = {a_star} (comp={best['val_composite']})", flush=True)
    best_sd = {k: ((1.0 - a_star) * sd_1a[k] + a_star * sd_1b[k]).to(torch.float16) for k in sd_1a}
    model.load_state_dict(best_sd, strict=True)
    out_dir = WORKDIR / "checkpoints" / "sgc62_stage1_merged_fp16"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (WORKDIR / "stage1b_val_result.json").write_text(json.dumps({
        "selection_method": "zero_leak_validation_model_soup_stage1a_stage1b",
        "selected_alpha_stage1b": a_star,
        "selected_row": best,
        "sweep": results,
    }, indent=2))
    print(f"Saved validation-optimal soup (alpha*={a_star}) to {out_dir}", flush=True)

if __name__ == "__main__":
    main()
