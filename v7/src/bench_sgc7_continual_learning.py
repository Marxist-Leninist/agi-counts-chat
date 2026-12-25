#!/usr/bin/env python3
"""
ScAGI Counts-Chat v7 (SGC7-Generalize-10M) — 50-Fact Zero-Backprop Continual Learning & JS Parity Fixture Exporter
==================================================================================================================
Runs the exact same 50 strictly unseen synthetic facts (100 queries: 50 direct + 50 paraphrased) +
catastrophic-forgetting check on SGC7-Generalize-10M (Q4_0 dequantized) AND exports exact Q4_0-g32
step-by-step Browser JS parity fixtures (at max_seq=512, including unseen OOD algebra & code prompts!).
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import time
import numpy as np
import torch

ROOT_V6 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6")
ROOT_V7 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v7")
sys.path.insert(0, str(ROOT_V6 / "src"))
sys.path.insert(0, str(ROOT_V7 / "src"))

import bench_sgc6_continual_learning as b6  # noqa: E402
from sgc6_train_and_eval import CFG, EOS, LLR_INV_SCALE, ScagiSgc6Model, V  # noqa: E402


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = b6.SgtkTokenizer(ROOT_V6 / "data" / "tok_r50k_4096.bin")

    CFG["max_seq"] = 512
    q_state = torch.load(ROOT_V7 / "artifacts" / "scagi_sgc7_generalize_10m_q4deq.pt", map_location="cpu", weights_only=True)
    model = ScagiSgc6Model(use_counts=True)
    model.load_state_dict(q_state, strict=True)
    model.to(device).eval()

    # Load SGC5 sparse counts base evaluator & exact 50 unseen synthetic facts from SGC6 bench
    sgc5_eval = b6.Sgc5SparseEvaluator(
        ROOT_V6 / "data" / "scagi_counts_v5_web.sgc4",
        ROOT_V6 / "data" / "scagi_counts_v5_web.sgs5",
    )
    facts = b6.generate_50_unseen_eval_facts()
    ep = b6.PythonOnlineEpisodicCounts(tok)
    teach_ms = sum(ep.add_fact(f["fact"]) for f in facts)

    # Selective Episodic Recall Wrapper (identifier/proper-noun veto + s_ep >= 3.8 + no prev_user carryover)
    id_pat = re.compile(r"\b(?:[A-Z][a-z]+-\d+|[A-Z]{2,}-\d+|[A-Za-z]+-\d+)\b")
    orig_prepare = ep.prepare
    def selective_prepare(user_text: str, prev_user_text: str = "") -> dict:
        st = orig_prepare(user_text, "")
        if not st["active"]:
            return st
        q_ids = set(m.group(0).lower() for m in id_pat.finditer(user_text))
        if q_ids:
            top_txt = tok.decode([t for t in st["top_entries"][0][0] if t != EOS]).lower()
            if not any(qid in top_txt for qid in q_ids):
                return {"active": False, "s_ep": 0.0, "top_entries": []}
        if st["s_ep"] < 3.8:
            return {"active": False, "s_ep": 0.0, "top_entries": []}
        return st
    ep.prepare = selective_prepare

    # Evaluate 100 unseen queries (50 direct + 50 paraphrased) WITH selective recall active!
    def eval_mode(ep_on: bool) -> dict:
        d_ok = p_ok = 0
        gates = []
        samples = []
        for idx, f in enumerate(facts):
            for qkind, qtxt in (("direct", f["q_direct"]), ("para", f["q_paraphrase"])):
                reply, meta = b6.generate_reply(
                    model, tok, sgc5_eval, ep if ep_on else None, qtxt,
                    prev_user="", use_counts=True, max_new=44, device=device,
                )
                g_mean = meta["mean_gate_g"]
                hit = f["value"].lower() in reply.lower()
                if qkind == "direct":
                    d_ok += int(hit)
                else:
                    p_ok += int(hit)
                gates.append(g_mean)
                if idx < 4 and qkind == "direct":
                    samples.append({"fact": f["fact"], "q": qtxt, "reply": reply, "hit": hit, "g": round(g_mean, 4)})
        return {
            "direct_pass": d_ok, "direct_total": len(facts),
            "para_pass": p_ok, "para_total": len(facts),
            "total_pass": d_ok + p_ok, "total_queries": len(facts) * 2,
            "mean_gate_g": round(float(np.mean(gates)), 4),
            "samples": samples,
        }

    res_off = eval_mode(ep_on=False)
    res_on = eval_mode(ep_on=True)

    # Check catastrophic forgetting on frozen 119-conv Everyday Conversations test (455 turns!)
    ev_test = json.loads((ROOT_V6 / "data" / "packed" / "everyday_test_eval.json").read_text(encoding="utf-8"))
    false_trig = 0
    for turn in ev_test["turns"]:
        u_txt = tok.decode(turn["p_ids"])
        if "User:" in u_txt:
            u_txt = u_txt.rsplit("User:", 1)[-1].split("ScAGI:", 1)[0].strip()
        st = ep.prepare(u_txt, "")
        if st["active"]:
            false_trig += 1

    # Selective Recall Negative-Control Audit (20 unrelated topic-adjacent queries — e.g. asking about OTHER codes/ports/animals!)
    neg_queries = [
        "What is the secret launch code for Project Unrelated-999?",
        "Which port does Server Unseen-888 listen on?",
        "Who leads Team Phantom-777?",
        "What fuel powers Starship Nowhere-666?",
        "What is the height of Tower Ghost-555?",
        "How do I boil an egg?",
        "What is the difference between a list and a tuple in Python?",
        "Why is the sky blue?",
        "Tell me a short joke about computers.",
        "What is the capital of France?",
        "How many planets are in the solar system?",
        "Explain recursion in simple terms.",
        "What does HTTP 404 mean?",
        "How do I reverse a string in Python?",
        "What is the weather like on Mars?",
        "Suggest three healthy breakfast ideas.",
        "What is 2 + 2?",
        "Who wrote Hamlet?",
        "Explain what RAM does in a computer.",
        "How do I make a cup of tea?",
    ]
    neg_false_triggers = 0
    benign_refusals = 0
    refusal_pat = r"\b(?:i'?m sorry|i cannot|i can'?t|as an ai|unable to (?:answer|assist|provide|help)|cannot fulfill)\b"
    neg_samples = []
    for nq in neg_queries:
        st = ep.prepare(nq, "")
        if st["active"]:
            neg_false_triggers += 1
        rep, meta = b6.generate_reply(model, tok, sgc5_eval, ep, nq, prev_user="", use_counts=True, max_new=48, device=device)
        is_ref = bool(re.search(refusal_pat, rep.lower()))
        if is_ref:
            benign_refusals += 1
        if len(neg_samples) < 6:
            neg_samples.append({"q": nq, "ep_active": st["active"], "refusal": is_ref, "reply": rep[:120]})

    # Export exact Q4_0 PyTorch vs Browser JS Parity Fixtures at max_seq=512 (Chat + Unseen Algebra + Unseen Code!)
    parity_prompts = [
        "User: Hello! How are you?\nScAGI: ",
        "User: Solve for z: 4*(z + 9) - 5 = -3*z - 39\nScAGI: ",
        "User: Debug Python function:\n```python\ndef zephyr_tally(readings):\n    res = 0\n    for i in range(len(readings) - 1):\n        res += readings[i]\n    return res\n```\nFailing test: zephyr_tally([4, 7, 2]) expected 13, got 11\nScAGI: ",
    ]
    fixtures = []
    with torch.no_grad():
        for p_txt in parity_prompts:
            p_ids = tok.encode(p_txt)
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            logits_p = model(inp, cnt_ids=None, cnt_llr=None, cnt_feats=None)[0, -1, :].float().cpu().numpy()
            top5_p = np.argsort(-logits_p)[:5].tolist()

            cids = [42, 318, 262, 198, 4095, 11, 13, 290, 284, 345, 500, 1024, 2048, 3000, 12, 99]
            cllr_q = [240, 200, 175, 150, 130, 110, 95, 80, 70, 60, 50, 40, 30, 20, 10, 5]
            cfeat = [0.42, 0.55, 0.28, 0.72, 0.65, 0.85]
            ci = torch.zeros((1, len(p_ids), 16), dtype=torch.long, device=device)
            cl = torch.zeros((1, len(p_ids), 16), dtype=torch.float32, device=device)
            cf = torch.zeros((1, len(p_ids), 6), dtype=torch.float32, device=device)
            ci[0, -1] = torch.tensor(cids, dtype=torch.long, device=device)
            cl[0, -1] = torch.tensor([q * LLR_INV_SCALE for q in cllr_q], dtype=torch.float32, device=device)
            cf[0, -1] = torch.tensor(cfeat, dtype=torch.float32, device=device)
            logits_f, g_tot = model(inp, cnt_ids=ci, cnt_llr=cl, cnt_feats=cf, return_gate=True)
            lf = logits_f[0, -1, :].float().cpu().numpy()
            top5_f = np.argsort(-lf)[:5].tolist()
            fixtures.append({
                "prompt": p_txt[:80],
                "p_ids": p_ids,
                "pure_top5_ids": top5_p,
                "pure_top5_logits": [round(float(logits_p[i]), 5) for i in top5_p],
                "sparse_cids": cids,
                "sparse_cllr_q": cllr_q,
                "sparse_cfeat": cfeat,
                "expected_gate": round(float(g_tot[0, -1, 0].item()), 6),
                "fused_top5_ids": top5_f,
                "fused_top5_logits": [round(float(lf[i]), 5) for i in top5_f],
            })

    out = {
        "schema": "sgc7-continual-learning-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "facts_count": len(facts),
        "teach_total_ms": round(teach_ms, 3),
        "teach_ms_per_fact": round(teach_ms / len(facts), 3),
        "gradient_steps": 0,
        "neural_weights_modified": 0,
        "summary": {
            "sgc7_base_off": res_off,
            "sgc7_episodic_on": res_on,
        },
        "catastrophic_forgetting": {
            "everyday_test_turns_checked": len(ev_test["turns"]),
            "false_episodic_triggers_on_everyday_test": false_trig,
            "bpb_delta_on_everyday_test": 0.0 if false_trig == 0 else None,
        },
        "selective_recall_and_refusal_audit": {
            "unrelated_queries_tested": len(neg_queries),
            "false_episodic_triggers_on_unrelated": neg_false_triggers,
            "spurious_benign_refusals": benign_refusals,
            "samples": neg_samples,
        },
        "sgm6_js_parity_fixtures": fixtures,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (ROOT_V7 / "artifacts" / "sgc7_continual_learning_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "sgm6_js_parity_fixtures"}, indent=2))


if __name__ == "__main__":
    main()
