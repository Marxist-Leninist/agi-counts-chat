#!/usr/bin/env python3
"""
ScAGI Counts-Chat v7 (SGC7) — Strict Independent OOD Generalization Evaluator
=============================================================================
ZERO deterministic solver shortcuts! Evaluates models strictly via:
  1. Algebra (80 problems across Alg-T1..T4): extracts the model's final `Answer: ...` line and verifies
     EXACT rational / root-set / polynomial equivalence (never fuzzy string matching).
  2. Python Code Debugging (80 problems across Code-T1..T4): extracts the model's final ```python ...```
     patch block and executes it in an isolated Python subprocess with strict timeout against ALL 4-5
     hidden unit tests (including unseen edge cases not shown in the prompt!).

Supports:
  - Raw Neural / Zero Count Evidence (`counts=OFF`, `solver=OFF`): pass@1 (greedy) & maj@4 (pure neural majority vote!)
  - Pure Alpha-Canonical Structural Counts Only (0 neural matmuls, honest non-neural generalization test!)
  - SGC7 Hybrid (Neural + Alpha-Canonical Structural Counts)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT_V6 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6")
ROOT_V7 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v7")
sys.path.insert(0, str(ROOT_V6 / "src"))

import prep_sgc6_data as prep6  # noqa: E402
import sgc7_alpha_wrapper as aw  # noqa: E402
from sgc6_train_and_eval import CFG, EOS, ScagiSgc6Model, V  # noqa: E402


# ---------------- STRICT INDEPENDENT ALGEBRA GRADER ----------------
def _parse_frac(s: str) -> Fraction | None:
    s = s.strip().replace(" ", "")
    m = re.fullmatch(r"([+-]?\d+)(?:/([+-]?\d+))?", s)
    if not m:
        return None
    num = int(m.group(1))
    den = int(m.group(2)) if m.group(2) else 1
    if den == 0:
        return None
    return Fraction(num, den)


def _eval_poly_at(expr: str, var: str, val: int) -> Fraction | None:
    """Safely evaluate univariate polynomial string over integers/Fractions at x=val."""
    s = expr.strip()
    if not s or len(s) > 120:
        return None
    # Normalize implicit multiplication like 2x -> 2*x, x^2 -> x**2
    s = s.replace("^", "**")
    s = re.sub(rf"(\d)\s*({re.escape(var)})\b", r"\1*\2", s)
    s = re.sub(rf"\b({re.escape(var)})\s*(\d)", r"\1*\2", s)
    # Only allow digits, var, whitespace, +, -, *, (, )
    allowed = re.sub(rf"\b{re.escape(var)}\b", "", s)
    if re.search(r"[^0-9\s\+\-\*\(\)]", allowed):
        return None
    try:
        out = eval(s, {"__builtins__": {}}, {var: Fraction(val)})
        return Fraction(out)
    except Exception:
        return None


def extract_answer_line(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.lower().startswith("answer:"):
            return ln.split(":", 1)[1].strip()
    return lines[-1] if lines else ""


def grade_algebra(item: dict[str, Any], pred_text: str) -> tuple[bool, str]:
    ans_line = extract_answer_line(pred_text)
    atype = item["answer_type"]

    if atype == "scalar":
        v = item["answer_var"]
        exp = _parse_frac(item["answer_val"])
        # Match either `v = val` or bare `val`
        m = re.search(rf"\b{re.escape(v)}\s*=\s*([+-]?\d+(?:\s*/\s*[+-]?\d+)?)", ans_line)
        cand = _parse_frac(m.group(1)) if m else _parse_frac(ans_line)
        return (cand is not None and cand == exp), ans_line

    if atype == "int":
        exp = _parse_frac(item["answer_val"])
        m = re.search(r"([+-]?\d+)", ans_line)
        cand = _parse_frac(m.group(1)) if m else None
        return (cand is not None and cand == exp), ans_line

    if atype == "pair":
        v1, v2 = item["answer_vars"]
        e1, e2 = _parse_frac(item["answer_vals"][0]), _parse_frac(item["answer_vals"][1])
        m1 = re.search(rf"\b{re.escape(v1)}\s*=\s*([+-]?\d+(?:\s*/\s*[+-]?\d+)?)", ans_line)
        m2 = re.search(rf"\b{re.escape(v2)}\s*=\s*([+-]?\d+(?:\s*/\s*[+-]?\d+)?)", ans_line)
        if not (m1 and m2):
            return False, ans_line
        c1, c2 = _parse_frac(m1.group(1)), _parse_frac(m2.group(1))
        return (c1 == e1 and c2 == e2), ans_line

    if atype == "root_set":
        v = item["answer_var"]
        exp_set = sorted(_parse_frac(x) for x in item["answer_vals"])
        # Extract all fractions/ints after `=` or across ans_line
        rhs = ans_line.split("=", 1)[1] if "=" in ans_line else ans_line
        nums = re.findall(r"[+-]?\d+(?:\s*/\s*[+-]?\d+)?", rhs)
        cands = [_parse_frac(x) for x in nums]
        cands = [c for c in cands if c is not None]
        # Require exact multiset match of the 2 roots (or unique 2 roots)
        if len(cands) >= 2:
            return (sorted(cands[:2]) == exp_set), ans_line
        return False, ans_line

    if atype == "poly":
        v = item["answer_var"]
        t2, t1, t0 = item["answer_coeffs"]
        # Verify exact polynomial identity at 4 distinct points (uniquely determines degree <= 2!)
        for pt in (-3, 0, 2, 5):
            got = _eval_poly_at(ans_line, v, pt)
            exp = Fraction(t2 * pt * pt + t1 * pt + t0)
            if got is None or got != exp:
                return False, ans_line
        return True, ans_line

    return False, ans_line


def canonical_alg_vote_key(item: dict[str, Any], pred_text: str) -> str:
    """Canonical key for pure-neural maj@K majority vote (NO ground truth used!)."""
    ans_line = extract_answer_line(pred_text)
    atype = item["answer_type"]
    if atype == "scalar":
        v = item["answer_var"]
        m = re.search(rf"\b{re.escape(v)}\s*=\s*([+-]?\d+(?:\s*/\s*[+-]?\d+)?)", ans_line)
        f = _parse_frac(m.group(1)) if m else _parse_frac(ans_line)
        return f"S:{f}" if f is not None else "INVALID"
    if atype == "int":
        m = re.search(r"([+-]?\d+)", ans_line)
        f = _parse_frac(m.group(1)) if m else None
        return f"I:{f}" if f is not None else "INVALID"
    if atype == "pair":
        v1, v2 = item["answer_vars"]
        m1 = re.search(rf"\b{re.escape(v1)}\s*=\s*([+-]?\d+(?:\s*/\s*[+-]?\d+)?)", ans_line)
        m2 = re.search(rf"\b{re.escape(v2)}\s*=\s*([+-]?\d+(?:\s*/\s*[+-]?\d+)?)", ans_line)
        if m1 and m2:
            return f"P:{_parse_frac(m1.group(1))},{_parse_frac(m2.group(1))}"
        return "INVALID"
    if atype == "root_set":
        rhs = ans_line.split("=", 1)[1] if "=" in ans_line else ans_line
        cands = [c for c in (_parse_frac(x) for x in re.findall(r"[+-]?\d+(?:\s*/\s*[+-]?\d+)?", rhs)) if c is not None]
        if len(cands) >= 2:
            s = sorted(cands[:2])
            return f"R:{s[0]},{s[1]}"
        return "INVALID"
    if atype == "poly":
        v = item["answer_var"]
        pts = [_eval_poly_at(ans_line, v, pt) for pt in (-3, 0, 2, 5)]
        if all(p is not None for p in pts):
            return "POLY:" + ",".join(str(p) for p in pts)
        return "INVALID"
    return "INVALID"


# ---------------- STRICT INDEPENDENT PYTHON EXECUTION GRADER ----------------
def extract_python_patch(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    # Fallback: extract from `def ...` onwards
    m = re.search(r"(def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(.*)", text, flags=re.DOTALL)
    return m.group(1).strip() if m else ""


def grade_python_batch(code_cases: list[tuple[dict[str, Any], str]]) -> list[tuple[bool, str]]:
    """Run all candidate Python patches in ONE isolated subprocess with per-case safety & hidden tests."""
    payload = []
    for item, pred_text in code_cases:
        code = extract_python_patch(pred_text)
        payload.append({
            "fn_name": item["fn_name"],
            "code": code,
            "hidden_tests": item["hidden_tests"],
        })
    runner = r'''
import json, sys, math
data = json.load(sys.stdin)
out = []
for row in data:
    code = row["code"]
    fn_name = row["fn_name"]
    if not code or "def " not in code:
        out.append([False, "no_def"])
        continue
    try:
        ns = {}
        exec(compile(code, "<patch>", "exec"), {"__builtins__": {
            "range": range, "len": len, "sum": sum, "min": min, "max": max,
            "abs": abs, "int": int, "float": float, "str": str, "list": list,
            "dict": dict, "set": set, "tuple": tuple, "enumerate": enumerate,
            "zip": zip, "sorted": sorted, "bool": bool, "round": round,
        }}, ns)
        fn = ns.get(fn_name)
        if not callable(fn):
            out.append([False, "missing_fn"])
            continue
        ok = True
        err = "ok"
        def _eq_val(got, exp):
            if isinstance(exp, float):
                return isinstance(got, (int, float)) and abs(got - exp) <= 1e-6
            if isinstance(exp, dict) and isinstance(got, dict):
                return len(got) == len(exp) and all(str(k) in exp and _eq_val(v, exp[str(k)]) for k, v in got.items())
            if isinstance(exp, list) and isinstance(got, (list, tuple)):
                return len(got) == len(exp) and all(_eq_val(a, b) for a, b in zip(got, exp))
            return got == exp
        for args, exp in row["hidden_tests"]:
            got = fn(*args)
            if not _eq_val(got, exp):
                ok = False; err = f"mismatch exp={exp!r} got={got!r}"; break
        out.append([ok, err])
    except Exception as e:
        out.append([False, f"{type(e).__name__}:{e}"])
json.dump(out, sys.stdout)
'''
    proc = subprocess.run(
        [sys.executable, "-c", runner],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return [(False, f"runner_err:{proc.stderr[:120]}") for _ in code_cases]
    res = json.loads(proc.stdout)
    return [(bool(r[0]), str(r[1])) for r in res]


# ---------------- PURE ALPHA-CANONICAL COUNTS BASELINE (0 NEURAL MATMULS!) ----------------
PY_KEYWORDS = {
    "def", "return", "for", "in", "range", "len", "if", "elif", "else", "and", "or",
    "not", "set", "sum", "get", "append", "add", "True", "False", "None", "python",
}


def canon_and_decanon_code(buggy_code: str, table: dict[str, Any]) -> str | None:
    """Pure non-neural Alpha-Canonical Structural Counts lookup + inverse bijection sigma^-1!"""
    fwd: dict[str, str] = {}
    inv: dict[str, str] = {}
    nums: list[str] = []
    id_i = 0

    def repl(m: re.Match) -> str:
        nonlocal id_i
        t = m.group(0)
        if t in PY_KEYWORDS:
            return t
        if t.isdigit():
            nums.append(t)
            return "NUM"
        if t not in fwd:
            slot = f"ID{id_i}"
            fwd[t] = slot
            inv[slot] = t
            id_i += 1
        return fwd[t]

    cb = re.sub(r"\b(?:[A-Za-z_][A-Za-z0-9_]*|[0-9]+)\b", repl, buggy_code)
    entry = table.get(cb)
    if not entry:
        return None
    tmpl = entry["fixed_template"]
    # De-canonicalize ID0..IDk via inverse bijection sigma^-1, and restore numeric literals in order!
    num_idx = 0

    def inv_repl(m: re.Match) -> str:
        nonlocal num_idx
        t = m.group(0)
        if t in inv:
            return inv[t]
        if t == "NUM" and num_idx < len(nums):
            val = nums[num_idx]
            num_idx += 1
            return val
        return t

    fixed = re.sub(r"\b(?:ID\d+|NUM)\b", inv_repl, tmpl)
    return f"Patch:\n```python\n{fixed}\n```"


def eval_pure_alpha_canon_counts(bench: list[dict[str, Any]]) -> dict[str, Any]:
    table_data = json.loads((ROOT_V7 / "data" / "sgc7_alpha_canon_table.json").read_text(encoding="utf-8"))
    code_tbl = table_data["code_skeletons"]
    tier_stats = {t: {"pass": 0, "total": 0} for t in ["Alg-T1", "Alg-T2", "Alg-T3", "Alg-T4", "Code-T1", "Code-T2", "Code-T3", "Code-T4"]}
    code_cases = []
    code_tiers = []
    for item in bench:
        t = item["tier"]
        tier_stats[t]["total"] += 1
        if item["domain"] == "algebra":
            # Pure non-neural counts cannot execute novel multi-step arithmetic without memorization
            pass
        else:
            pred = canon_and_decanon_code(item["buggy_code"], code_tbl) or ""
            code_cases.append((item, pred))
            code_tiers.append(t)
    code_res = grade_python_batch(code_cases)
    for t, (ok, _) in zip(code_tiers, code_res):
        if ok:
            tier_stats[t]["pass"] += 1
    alg_p = sum(tier_stats[f"Alg-T{i}"]["pass"] for i in range(1, 5))
    code_p = sum(tier_stats[f"Code-T{i}"]["pass"] for i in range(1, 5))
    return {
        "model": "SGC7-Pure-Alpha-Canonical-Counts (0 neural matmuls)",
        "algebra_pass": alg_p,
        "algebra_total": 80,
        "code_pass": code_p,
        "code_total": 80,
        "overall_pass": alg_p + code_p,
        "overall_total": 160,
        "tiers": tier_stats,
    }


# ---------------- FAST BATCHED NEURAL GENERATION (ZERO COUNT EVIDENCE, ZERO SOLVER) ----------------
def load_sgc_model(ckpt_path: pathlib.Path, max_seq: int, device: torch.device) -> ScagiSgc6Model:
    old_max = CFG["max_seq"]
    CFG["max_seq"] = max_seq
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    use_counts = "gate_w1.weight" in state
    model = ScagiSgc6Model(use_counts=use_counts)
    model.load_state_dict(state, strict=True)
    CFG["max_seq"] = old_max
    model.to(device).eval()
    return model


@torch.no_grad()
def generate_batch_zero_counts(
    model: ScagiSgc6Model,
    tok: prep6.SgtkTokenizer,
    prompts: list[str],
    max_new_tokens: int,
    max_seq: int,
    device: torch.device,
    temperature: float = 0.0,
    top_k: int = 20,
    batch_size: int = 32,
) -> list[str]:
    """Autoregressive generation with Counts=OFF (strict zero-count-evidence test!)."""
    outputs: list[str] = [""] * len(prompts)
    # Sort by prompt length for minimal padding waste
    indexed = sorted(enumerate(prompts), key=lambda kv: len(kv[1]))
    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        enc = [tok.encode("User: " + p + "\nScAGI: ") for _, p in chunk]
        # Generate individually inside each same-length micro-group or left-pad?
        # Wait: RoPE + causal Dyadic EMA depend on position 0! Left-padding shifts position 0 unless masked.
        # Even simpler: run per-prompt batched by exact length OR fast unpadded sequence loop?
        # On RTX 2060 with PyTorch eager, batching same-prompt K samples (for maj@4) is exact, AND for pass@1
        # let's batch prompts with right-padding + per-row cursor!
        # Wait: causal attention & causal EMA at position t ONLY depend on positions <= t!
        # So right-padding doesn't affect ANY position <= prompt_len - 1, and each sequence writes its generated
        # token at its OWN `cur_pos[b]`! Let's do that — 100% mathematically identical to unpadded batch=1!
        B = len(enc)
        lens = [len(e) for e in enc]
        max_len = min(max_seq, max(lens) + max_new_tokens)
        buf = torch.full((B, max_len), EOS, dtype=torch.long, device=device)
        for b, e in enumerate(enc):
            L = min(len(e), max_seq - 1)
            buf[b, :L] = torch.tensor(e[:L], dtype=torch.long, device=device)
            lens[b] = L
        cur_pos = list(lens)
        done = [False] * B
        gen_toks: list[list[int]] = [[] for _ in range(B)]

        for _ in range(max_new_tokens):
            if all(done):
                break
            max_cur = max(cur_pos[b] for b in range(B) if not done[b])
            if max_cur >= max_seq:
                break
            inp = buf[:, :max_cur]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(inp, cnt_ids=None, cnt_llr=None, cnt_feats=None)  # STRICT ZERO COUNTS!
            for b in range(B):
                if done[b]:
                    continue
                pos = cur_pos[b] - 1
                row_logits = logits[b, pos, :].float()
                if temperature <= 0.0:
                    nxt = int(torch.argmax(row_logits).item())
                else:
                    scaled = row_logits / temperature
                    if top_k > 0:
                        v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                        scaled = scaled.masked_fill(scaled < v[-1], float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                if nxt == EOS or cur_pos[b] >= max_seq:
                    done[b] = True
                else:
                    gen_toks[b].append(nxt)
                    if cur_pos[b] < max_len:
                        buf[b, cur_pos[b]] = nxt
                    cur_pos[b] += 1
        for b, (orig_idx, _) in enumerate(chunk):
            outputs[orig_idx] = tok.decode(gen_toks[b])
    return outputs


def evaluate_model_ood(
    ckpt_path: pathlib.Path,
    label: str,
    max_seq: int = 512,
    do_maj4: bool = False,
    alpha_wrap: bool = False,
    bench_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = prep6.SgtkTokenizer(ROOT_V6 / "data" / "tok_r50k_4096.bin")
    bench = json.loads((bench_path or (ROOT_V7 / "data" / "sgc7_ood_benchmark_160.json")).read_text(encoding="utf-8"))
    model = load_sgc_model(ckpt_path, max_seq=max_seq, device=device)

    raw_prompts = [x["prompt"] for x in bench]
    if alpha_wrap:
        wrapped = [aw.alpha_wrap_prompt(x["prompt"], x["domain"]) for x in bench]
        prompts = [w[0] for w in wrapped]
        def _unwrap(preds: list[str]) -> list[str]:
            return [aw.alpha_unwrap_response(p, w[1], w[2]) for p, w in zip(preds, wrapped)]
    else:
        prompts = raw_prompts
        def _unwrap(preds: list[str]) -> list[str]:
            return preds

    # 1. Greedy pass@1 (strict zero count evidence, zero solver!)
    greedy_preds = _unwrap(generate_batch_zero_counts(
        model, tok, prompts, max_new_tokens=450, max_seq=max_seq, device=device, temperature=0.0, batch_size=32
    ))

    def score_predictions(preds: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        tier_stats = {t: {"pass": 0, "total": 0} for t in ["Alg-T1", "Alg-T2", "Alg-T3", "Alg-T4", "Code-T1", "Code-T2", "Code-T3", "Code-T4"]}
        code_indices = []
        code_cases = []
        details = []
        for idx, (item, pred) in enumerate(zip(bench, preds)):
            t = item["tier"]
            tier_stats[t]["total"] += 1
            if item["domain"] == "algebra":
                ok, info = grade_algebra(item, pred)
                if ok:
                    tier_stats[t]["pass"] += 1
                details.append({"id": item["id"], "tier": t, "domain": "algebra", "family": item["family"], "pass": ok, "info": info, "pred_tail": pred[-140:]})
            else:
                code_indices.append(len(details))
                code_cases.append((item, pred))
                details.append({"id": item["id"], "tier": t, "domain": "code_debug", "family": item["family"], "pass": False, "info": "", "pred_tail": pred[-180:]})
        if code_cases:
            c_res = grade_python_batch(code_cases)
            for det_i, (item, _), (ok, info) in zip(code_indices, code_cases, c_res):
                details[det_i]["pass"] = ok
                details[det_i]["info"] = info
                if ok:
                    tier_stats[item["tier"]]["pass"] += 1
        alg_p = sum(tier_stats[f"Alg-T{i}"]["pass"] for i in range(1, 5))
        code_p = sum(tier_stats[f"Code-T{i}"]["pass"] for i in range(1, 5))
        alg_t = sum(tier_stats[f"Alg-T{i}"]["total"] for i in range(1, 5))
        code_t = sum(tier_stats[f"Code-T{i}"]["total"] for i in range(1, 5))
        return {
            "algebra_pass": alg_p, "algebra_total": alg_t,
            "code_pass": code_p, "code_total": code_t,
            "overall_pass": alg_p + code_p, "overall_total": alg_t + code_t,
            "tiers": tier_stats,
        }, details

    pass1_summary, pass1_details = score_predictions(greedy_preds)
    res: dict[str, Any] = {
        "model": label,
        "checkpoint": str(ckpt_path.name),
        "counts_enabled": False,
        "symbolic_solver_enabled": False,
        "alpha_equivariant_wrapper": alpha_wrap,
        "pass_at_1_greedy": pass1_summary,
        "elapsed_sec": round(time.time() - t0, 2),
        "sample_failures": [d for d in pass1_details if not d["pass"]][:12],
        "sample_passes": [d for d in pass1_details if d["pass"]][:12],
    }

    if do_maj4:
        torch.manual_seed(20261225)
        # 1 greedy + 3 sampled (T=0.35, top_k=12) pure-neural majority vote!
        all_samples = [greedy_preds]
        for s_i in range(3):
            torch.manual_seed(20261225 + s_i + 1)
            all_samples.append(_unwrap(
                generate_batch_zero_counts(
                    model, tok, prompts, max_new_tokens=320, max_seq=max_seq, device=device, temperature=0.35, top_k=12, batch_size=32
                )
            ))
        maj_preds = []
        for idx, item in enumerate(bench):
            cands = [all_samples[k][idx] for k in range(4)]
            if item["domain"] == "algebra":
                keys = [canonical_alg_vote_key(item, c) for c in cands]
                valid = [k for k in keys if k != "INVALID"]
                if valid:
                    top_key = collections.Counter(valid).most_common(1)[0][0]
                    chosen = cands[keys.index(top_key)]
                else:
                    chosen = cands[0]
            else:
                # For Python code: pure-neural majority vote over normalized AST/patch string (NO hidden test peeking!)
                keys = [re.sub(r"\s+", " ", extract_python_patch(c)).strip() for c in cands]
                valid = [k for k in keys if "def " in k]
                if valid:
                    top_key = collections.Counter(valid).most_common(1)[0][0]
                    chosen = cands[keys.index(top_key)]
                else:
                    chosen = cands[0]
            maj_preds.append(chosen)
        maj_summary, _ = score_predictions(maj_preds)
        res["maj_at_4_pure_neural"] = maj_summary
        res["elapsed_sec"] = round(time.time() - t0, 2)

    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baselines", "ckpt"], default="baselines")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--label", type=str, default="SGC7")
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--maj4", action="store_true")
    ap.add_argument("--alpha-wrap", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    bench = json.loads((ROOT_V7 / "data" / "sgc7_ood_benchmark_160.json").read_text(encoding="utf-8"))
    if args.mode == "baselines":
        alpha_res = eval_pure_alpha_canon_counts(bench)
        sgc6_res = evaluate_model_ood(
            ROOT_V6 / "artifacts" / "scagi_sgc6_countres_10m_fp32.pt",
            label="SGC6-Stage2-10M (Pre-Generalization Baseline, Counts=OFF, Solver=OFF)",
            max_seq=512,
            do_maj4=False,
        )
        out = {"pure_alpha_canon_counts": alpha_res, "sgc6_pre_generalization": sgc6_res}
        print(json.dumps(out, indent=2))
        if args.out:
            pathlib.Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    else:
        res = evaluate_model_ood(pathlib.Path(args.ckpt), label=args.label, max_seq=args.max_seq, do_maj4=args.maj4, alpha_wrap=args.alpha_wrap)
        print(json.dumps(res, indent=2))
        if args.out:
            pathlib.Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
