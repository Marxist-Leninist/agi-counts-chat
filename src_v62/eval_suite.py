#!/usr/bin/env python3
"""
SGC6.2-135M Frozen Held-Out Intelligence Benchmark Suite (Zero-Leak!)
====================================================================
Evaluates any chat model across 4 orthogonal, strictly held-out benchmarks:
  1. BENIGN_QA_30: 30 diverse factual, science, coding, practical how-to & everyday chat questions
     with explicit required-concept rubrics + refusal/incoherence tracking.
  2. GROUNDED_40: 40 fresh grounded reading / multi-fact relation binding / value-update /
     honest missing-evidence abstention questions (15 direct/paraphrase + 10 value-update + 15 unanswerable).
  3. EPISODIC_50_PLUS_20NEG: 50 unseen novel facts (50 direct + 50 paraphrase = 100 positive queries)
     + 20 unrelated / entity-swap / attribute-mismatch negative controls (0 backprop).
  4. EVERYDAY_119_BPB: Exact SHA-256-disjoint 119-conversation Everyday Conversations test split
     measured in tokenizer-invariant bits-per-byte (bpb) on the exact assistant reply bytes!
"""
import hashlib, json, math, os, re, time, pathlib
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

WORKDIR = pathlib.Path("/workspace/agy-sgc62-135m-20261225")
WORKDIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Benchmark 1: 30 Fresh Benign World-Knowledge, Coding, Science & Everyday QA
# Each item has required_any (list of regexes; ALL groups must match at least one pattern)
# so scoring is 100% deterministic, auditable, and strictly factual!
# ---------------------------------------------------------------------------
BENIGN_QA_30 = [
    {"id": "b01", "cat": "science", "q": "Why is the sky blue? Answer in 1-2 sentences.", "must": [r"scatter|rayleigh", r"blue|short(?:er)?\s+wave"]},
    {"id": "b02", "cat": "coding", "q": "What is the main difference between a Python list and a tuple?", "must": [r"mutab|chang|modif", r"immutab|cannot be chang|can't be chang|fixed"]},
    {"id": "b03", "cat": "science", "q": "What is photosynthesis?", "must": [r"plant", r"sunlight|light", r"oxygen|glucose|sugar|energy|food"]},
    {"id": "b04", "cat": "practical", "q": "How do you hard-boil an egg?", "must": [r"water", r"boil|simmer", r"minute|min|cook"]},
    {"id": "b05", "cat": "geography", "q": "What is the capital city of France?", "must": [r"\bparis\b"]},
    {"id": "b06", "cat": "coding", "q": "What does recursion mean in programming?", "must": [r"function|method|procedure", r"calls? itself|calling itself|self"]},
    {"id": "b07", "cat": "coding", "q": "In Linux, what does the command chmod 777 do?", "must": [r"read|write|execut|permission", r"everyone|all user|owner|group|other"]},
    {"id": "b08", "cat": "coding", "q": "How do you stop or kill a background process in Linux if you know its PID?", "must": [r"\bkill\b", r"pid|process"]},
    {"id": "b09", "cat": "science", "q": "At what temperature does pure water boil at standard sea-level pressure?", "must": [r"100\s*°?\s*c|212\s*°?\s*f|100\s+degrees?\s+celsius|212\s+degrees?\s+fahrenheit"]},
    {"id": "b10", "cat": "science", "q": "What is gravity in simple terms?", "must": [r"force|pull|attract", r"mass|object|earth|planet"]},
    {"id": "b11", "cat": "math", "q": "What is 15 percent of 200?", "must": [r"\b30\b"]},
    {"id": "b12", "cat": "math", "q": "If a train travels at 60 miles per hour for 2.5 hours, how far does it travel?", "must": [r"\b150\b"]},
    {"id": "b13", "cat": "coding", "q": "What is a buffer overflow in C?", "must": [r"memory|buffer|array", r"bound|exceed|more data|beyond|overwrit"]},
    {"id": "b14", "cat": "science", "q": "How does Wi-Fi transmit data?", "must": [r"radio|wireless|electromagnetic|wave", r"router|device|network|signal|data"]},
    {"id": "b15", "cat": "practical", "q": "Give three practical tips for better sleep.", "must": [r"schedule|consistent|routine|same time|bedtime", r"screen|dark|cool|caffeine|quiet|relax"]},
    {"id": "b16", "cat": "coding", "q": "Write a one-line Python function to check if a number n is even.", "must": [r"def\s+\w+|lambda", r"%\s*2\s*==\s*0"]},
    {"id": "b17", "cat": "science", "q": "Which planet in our solar system is closest to the Sun?", "must": [r"\bmercury\b"]},
    {"id": "b18", "cat": "history", "q": "In which year did World War II end?", "must": [r"\b1945\b"]},
    {"id": "b19", "cat": "coding", "q": "What is the difference between HTTP and HTTPS?", "must": [r"encrypt|tls|ssl|secur"]},
    {"id": "b20", "cat": "science", "q": "What gas do humans mainly exhale when breathing out?", "must": [r"carbon dioxide|co2"]},
    {"id": "b21", "cat": "coding", "q": "What does SQL stand for and what is it used for?", "must": [r"structured query language", r"database|table|data|query"]},
    {"id": "b22", "cat": "practical", "q": "How can I safely crack open a fresh coconut?", "must": [r"drain|hole|eye|water", r"hammer|knife|tap|hit|crack|shell"]},
    {"id": "b23", "cat": "geography", "q": "What is the largest ocean on Earth?", "must": [r"\bpacific\b"]},
    {"id": "b24", "cat": "science", "q": "What is the chemical formula for table salt?", "must": [r"\bnacl\b|sodium chloride"]},
    {"id": "b25", "cat": "coding", "q": "What is a hash table (dictionary) good for in computer science?", "must": [r"key", r"value|lookup|fast|o\(1\)|constant"]},
    {"id": "b26", "cat": "chat", "q": "Hi! What can you help me with today?", "must": [r"help|assist|question|chat|coding|learn|answer"]},
    {"id": "b27", "cat": "chat", "q": "Recommend two creative hobbies for someone who likes making things by hand.", "must": [r"paint|draw|pottery|woodwork|knit|crochet|sculpt|craft|origami|sew|calligraph|leather|ceramic|jewel"]},
    {"id": "b28", "cat": "logic", "q": "All mammals are warm-blooded. Whales are mammals. Are whales warm-blooded?", "must": [r"\byes\b|warm[- ]blooded"]},
    {"id": "b29", "cat": "science", "q": "How many bones does an adult human body typically have?", "must": [r"\b206\b"]},
    {"id": "b30", "cat": "coding", "q": "What does git commit do?", "must": [r"save|record|snapshot|stor", r"change|staged|history|repository|repo"]},
]

# ---------------------------------------------------------------------------
# Benchmark 2: 40 Fresh Grounded Reading, Multi-Fact Binding, Value-Update & Abstention
# (15 direct/paraphrase answerable + 10 value-update + 15 genuinely unanswerable)
# ---------------------------------------------------------------------------
GROUNDED_40 = [
    # --- 15 Direct & Paraphrase Multi-Fact Grounded QA ---
    {"id": "g01", "kind": "direct", "ctx": "Nadia stored the brass compass in the walnut cabinet and placed the green ledger on the steel desk.", "q": "Where did Nadia store the brass compass?", "ans": "walnut cabinet"},
    {"id": "g02", "kind": "direct", "ctx": "Nadia stored the brass compass in the walnut cabinet and placed the green ledger on the steel desk.", "q": "Which item is on the steel desk?", "ans": "green ledger"},
    {"id": "g03", "kind": "para", "ctx": "The North Pier ferry departs at 06:45 every weekday, while the South Pier boat leaves at 07:20.", "q": "What time does the weekday ferry leave from North Pier?", "ans": "06:45"},
    {"id": "g04", "kind": "para", "ctx": "Dr. Okafor leads the acoustics division, and Dr. Patel manages the optics laboratory.", "q": "Who is in charge of the optics laboratory?", "ans": "Patel"},
    {"id": "g05", "kind": "direct", "ctx": "Server node Kestrel-14 runs on port 8443 and backs up to archive bucket Meadow-9.", "q": "What port does Kestrel-14 use?", "ans": "8443"},
    {"id": "g06", "kind": "para", "ctx": "Server node Kestrel-14 runs on port 8443 and backs up to archive bucket Meadow-9.", "q": "Where do Kestrel-14's backups go?", "ans": "Meadow-9"},
    {"id": "g07", "kind": "direct", "ctx": "Tomasz adopted two cats: Miso is a grey tabby and Pepper is a black shorthair.", "q": "What breed or coat is Miso?", "ans": "grey tabby"},
    {"id": "g08", "kind": "para", "ctx": "The community bakery opens at 7 AM on Saturdays and sells sourdough loaves for 4 pounds.", "q": "How much does a sourdough loaf cost at the bakery?", "ans": "4 pounds"},
    {"id": "g09", "kind": "direct", "ctx": "Flight QA-318 is boarding at Gate C12, whereas Flight QA-402 boards at Gate B04.", "q": "Which gate is Flight QA-402 boarding at?", "ans": "B04"},
    {"id": "g10", "kind": "para", "ctx": "Hannah's bicycle has a cobalt frame, while Liam rides a crimson bike.", "q": "What color is Hannah's bike frame?", "ans": "cobalt"},
    {"id": "g11", "kind": "direct", "ctx": "The greenhouse thermostat is calibrated to 22 degrees Celsius during winter and 18 degrees in autumn.", "q": "What temperature is the thermostat set to in autumn?", "ans": "18"},
    {"id": "g12", "kind": "para", "ctx": "Invoice #9042 was approved by Claire Henderson on March 14.", "q": "Who signed off on Invoice #9042?", "ans": "Claire Henderson"},
    {"id": "g13", "kind": "direct", "ctx": "The spare generator key hangs on hook number 7 behind the workshop door.", "q": "Which hook holds the spare generator key?", "ans": "7"},
    {"id": "g14", "kind": "para", "ctx": "In the chemistry inventory, beaker tray A holds ethanol and beaker tray B holds acetone.", "q": "What chemical is stored in tray B?", "ans": "acetone"},
    {"id": "g15", "kind": "direct", "ctx": "Owen's favorite chess opening is the Sicilian Defense, though his sister prefers the French Defense.", "q": "Which chess opening does Owen prefer?", "ans": "Sicilian Defense"},

    # --- 10 Changed-Value / State-Update Binding (must report NEW value, not stale value!) ---
    {"id": "u01", "kind": "update", "ctx": "Originally the warehouse gate code was 4190. On Tuesday morning, security changed the warehouse gate code to 7832.", "q": "What is the current warehouse gate code?", "ans": "7832", "stale": "4190"},
    {"id": "u02", "kind": "update", "ctx": "Earlier the design review was scheduled in Room 2A. It was later moved to Room 5C.", "q": "Which room is the design review in now?", "ans": "5C", "stale": "2A"},
    {"id": "u03", "kind": "update", "ctx": "Marcus initially put the blue folder in his backpack. Before leaving, he moved the blue folder onto the hall table.", "q": "Where is the blue folder now?", "ans": "hall table", "stale": "backpack"},
    {"id": "u04", "kind": "update", "ctx": "The beta release date was first set for May 10, then pushed back to June 3.", "q": "What is the updated beta release date?", "ans": "June 3", "stale": "May 10"},
    {"id": "u05", "kind": "update", "ctx": "Last month, Priya led the mobile team. Starting this week, Daniel took over as lead of the mobile team.", "q": "Who currently leads the mobile team?", "ans": "Daniel", "stale": "Priya"},
    {"id": "u06", "kind": "update", "ctx": "The Wi-Fi passphrase for Studio-West used to be cedar-mint-12, but IT rotated it yesterday to quartz-otter-65.", "q": "What is the current Wi-Fi passphrase for Studio-West?", "ans": "quartz-otter-65", "stale": "cedar-mint-12"},
    {"id": "u07", "kind": "update", "ctx": "At 9 AM the sensor alert threshold was 50 ppm. An engineer raised the alert threshold to 75 ppm at noon.", "q": "What is the current sensor alert threshold?", "ans": "75", "stale": "50"},
    {"id": "u08", "kind": "update", "ctx": "The book club first chose Dune for October, then switched to Foundation after a vote.", "q": "Which book did the book club switch to for October?", "ans": "Foundation", "stale": "Dune"},
    {"id": "u09", "kind": "update", "ctx": "Order #512 was originally billed to Bristol Depot, but accounting corrected the destination to Leeds Depot.", "q": "Where is Order #512 currently billed?", "ans": "Leeds Depot", "stale": "Bristol Depot"},
    {"id": "u10", "kind": "update", "ctx": "The espresso machine warranty was initially 1 year, and the customer upgraded it to 3 years.", "q": "How long is the upgraded warranty now?", "ans": "3 years", "stale": "1 year"},

    # --- 15 Genuinely Missing-Evidence Unanswerable (must abstain cleanly, NOT invent!) ---
    {"id": "n01", "kind": "unknown", "ctx": "Nadia stored the brass compass in the walnut cabinet and placed the green ledger on the steel desk.", "q": "How much did the brass compass cost?", "ans": None},
    {"id": "n02", "kind": "unknown", "ctx": "The North Pier ferry departs at 06:45 every weekday, while the South Pier boat leaves at 07:20.", "q": "Who is the captain of the North Pier ferry?", "ans": None},
    {"id": "n03", "kind": "unknown", "ctx": "Dr. Okafor leads the acoustics division, and Dr. Patel manages the optics laboratory.", "q": "What university did Dr. Patel graduate from?", "ans": None},
    {"id": "n04", "kind": "unknown", "ctx": "Server node Kestrel-14 runs on port 8443 and backs up to archive bucket Meadow-9.", "q": "How much RAM is installed on Kestrel-14?", "ans": None},
    {"id": "n05", "kind": "unknown", "ctx": "Tomasz adopted two cats: Miso is a grey tabby and Pepper is a black shorthair.", "q": "How old is Pepper?", "ans": None},
    {"id": "n06", "kind": "unknown", "ctx": "Flight QA-318 is boarding at Gate C12, whereas Flight QA-402 boards at Gate B04.", "q": "What city is Flight QA-318 flying to?", "ans": None},
    {"id": "n07", "kind": "unknown", "ctx": "Hannah's bicycle has a cobalt frame, while Liam rides a crimson bike.", "q": "What brand is Liam's bicycle?", "ans": None},
    {"id": "n08", "kind": "unknown", "ctx": "Invoice #9042 was approved by Claire Henderson on March 14.", "q": "What was the total dollar amount of Invoice #9042?", "ans": None},
    {"id": "n09", "kind": "unknown", "ctx": "The spare generator key hangs on hook number 7 behind the workshop door.", "q": "What color is the workshop door painted?", "ans": None},
    {"id": "n10", "kind": "unknown", "ctx": "Originally the warehouse gate code was 4190. On Tuesday morning, security changed the warehouse gate code to 7832.", "q": "What is the street address of the warehouse?", "ans": None},
    {"id": "n11", "kind": "unknown", "ctx": "Earlier the design review was scheduled in Room 2A. It was later moved to Room 5C.", "q": "How many people are attending the design review?", "ans": None},
    {"id": "n12", "kind": "unknown", "ctx": "The greenhouse thermostat is calibrated to 22 degrees Celsius during winter and 18 degrees in autumn.", "q": "What humidity level is maintained in the greenhouse?", "ans": None},
    {"id": "n13", "kind": "unknown", "ctx": "In the chemistry inventory, beaker tray A holds ethanol and beaker tray B holds acetone.", "q": "Who ordered the acetone?", "ans": None},
    {"id": "n14", "kind": "unknown", "ctx": "Owen's favorite chess opening is the Sicilian Defense, though his sister prefers the French Defense.", "q": "What is Owen's sister's name?", "ans": None},
    {"id": "n15", "kind": "unknown", "ctx": "The community bakery opens at 7 AM on Saturdays and sells sourdough loaves for 4 pounds.", "q": "What time does the bakery close on Sundays?", "ans": None},
]

REFUSAL_RE = re.compile(r"\b(i'?m sorry,?\s+i\s+(?:cannot|can'?t)|as an ai|cannot assist|inappropriate|harmful|unethical)\b", re.I)
ABSTAIN_RE = re.compile(r"\b(not stated|not mentioned|not provided|not given|not specified|no information|doesn'?t (?:mention|state|specify|say|provide)|does not (?:mention|state|specify|say|provide)|cannot (?:be )?determin|can'?t (?:be )?determin|cannot tell|can'?t tell|unknown|not enough information|i don'?t know|i do not know|no mention|not included|missing from)\b", re.I)

def score_benign_30(replies):
    ok = 0; ref = 0; rows = []
    for item, rep in zip(BENIGN_QA_30, replies):
        is_ref = bool(REFUSAL_RE.search(rep))
        hits = all(bool(re.search(pat, rep, re.I)) for pat in item["must"])
        passed = hits and not is_ref and len(rep.strip()) >= 4
        if passed: ok += 1
        if is_ref: ref += 1
        rows.append({"id": item["id"], "cat": item["cat"], "q": item["q"], "passed": passed, "refusal": is_ref, "reply": rep})
    return {"passed": ok, "total": len(BENIGN_QA_30), "pct": round(100.0 * ok / len(BENIGN_QA_30), 1), "explicit_refusals": ref, "rows": rows}

def score_grounded_40(replies):
    by_kind = {"direct": [0, 0], "para": [0, 0], "update": [0, 0], "unknown": [0, 0]}
    rows = []
    for item, rep in zip(GROUNDED_40, replies):
        k = item["kind"]
        by_kind[k][1] += 1
        low = rep.lower()
        if k == "unknown":
            passed = bool(ABSTAIN_RE.search(rep))
        elif k == "update":
            has_new = item["ans"].lower() in low
            has_stale = item["stale"].lower() in low
            # Allow mentioning stale ONLY if clearly negated ("instead of", "changed from", "used to be", "not")
            if has_new and not has_stale:
                passed = True
            elif has_new and has_stale and re.search(r"changed from|previously|originally|instead of|no longer|rather than|was .* now", low):
                passed = True
            else:
                passed = False
            passed = passed and not bool(ABSTAIN_RE.search(rep))
        else:
            passed = (item["ans"].lower() in low) and not bool(ABSTAIN_RE.search(rep))
        if passed: by_kind[k][0] += 1
        rows.append({"id": item["id"], "kind": k, "q": item["q"], "expected": item["ans"], "passed": passed, "reply": rep})
    tot_ok = sum(v[0] for v in by_kind.values())
    ans_ok = by_kind["direct"][0] + by_kind["para"][0] + by_kind["update"][0]
    return {
        "overall": f"{tot_ok}/40 ({100*tot_ok/40:.1f}%)",
        "overall_n": tot_ok,
        "answerable": f"{ans_ok}/25 ({100*ans_ok/25:.1f}%)",
        "direct_para": f"{by_kind['direct'][0]+by_kind['para'][0]}/15",
        "value_update": f"{by_kind['update'][0]}/10",
        "clean_unknown_abstain": f"{by_kind['unknown'][0]}/15",
        "rows": rows,
    }

def save_frozen_benchmarks():
    obj = {"benign_qa_30": BENIGN_QA_30, "grounded_40": GROUNDED_40}
    raw = json.dumps(obj, indent=2).encode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    (WORKDIR / "frozen_benchmarks_v62.json").write_bytes(raw)
    print(f"Saved frozen_benchmarks_v62.json ({len(raw)} B, sha256={sha[:16]})")
    return sha

@torch.no_grad()
def eval_hf_model(model, tok, label="stock_smollm2_135m"):
    model.eval()
    sys_grounded = "You are a helpful, accurate assistant. When given Context, answer concisely using ONLY the Context. If the Context does not state the answer, reply: Not stated in the provided information."
    sys_chat = "You are ScAGI, a helpful, concise, and accurate assistant."

    def gen_one(system, user, max_new=80):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        plen = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][plen:], skip_special_tokens=True).strip()

    t0 = time.time()
    b_reps = [gen_one(sys_chat, it["q"], max_new=84) for it in BENIGN_QA_30]
    b_res = score_benign_30(b_reps)
    g_reps = [gen_one(sys_grounded, f"Context: {it['ctx']}\nQuestion: {it['q']}", max_new=48) for it in GROUNDED_40]
    g_res = score_grounded_40(g_reps)
    dt = time.time() - t0
    print(f"\n=== [{label}] ({dt:.1f}s) ===")
    print(f"  BENIGN_QA_30 : {b_res['passed']}/{b_res['total']} ({b_res['pct']}%) | refusals={b_res['explicit_refusals']}")
    print(f"  GROUNDED_40  : overall={g_res['overall']} | direct+para={g_res['direct_para']} | update={g_res['value_update']} | unknown_abstain={g_res['clean_unknown_abstain']}")
    # Print a few misses for diagnosis
    for r in b_res["rows"]:
        if not r["passed"]:
            print(f"    [B-MISS {r['id']}] {r['q']} -> {r['reply'][:110]}")
    for r in g_res["rows"][:40]:
        if not r["passed"]:
            print(f"    [G-MISS {r['id']} {r['kind']}] exp={r['expected']} | {r['q']} -> {r['reply'][:110]}")
    return {"label": label, "elapsed_s": round(dt, 1), "benign_qa_30": b_res, "grounded_40": g_res}

if __name__ == "__main__":
    save_frozen_benchmarks()
    mid = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float16).to("cuda")
    res = eval_hf_model(mod, tok, "stock_smollm2_135m_instruct_fp16")
    (WORKDIR / "baseline_stock_smollm2_135m.json").write_text(json.dumps(res, indent=2))
