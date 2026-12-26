#!/usr/bin/env python3
"""
SGC6.2-135M Strict Zero-Leak Dataset Builder
=============================================
Builds ~9,600 high-signal, concise, open-license training examples + validation splits
with programmatic ZERO-OVERLAP verification against:
  1. frozen_benchmarks_v62.json (BENIGN_QA_30 + GROUNDED_40, sha256=2dc7d15093f705c5)
  2. everyday_test_119.json     (119 Everyday Conversations held-out test split, 58,481 B)
  3. EPISODIC_50                (50 unseen continual-learning Eval* entities)
  4. dolly_val_200.json         (200 held-out non-SmolTalk Dolly-15k bpb test split)
"""
import hashlib, json, pathlib, random, re
from datasets import load_dataset

WORKDIR = pathlib.Path("/workspace/agy-sgc62-135m-20261225")
SYS_CHAT = "You are ScAGI, a helpful, concise, and accurate assistant."
SYS_GROUNDED = "You are a helpful, accurate assistant. When given Context, answer concisely using ONLY the Context. If the Context does not state the answer, reply: Not stated in the provided information."
ABSTAIN = "Not stated in the provided information."

def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()

def ngrams4(s: str) -> set[str]:
    ws = norm_text(s).split()
    if len(ws) < 4:
        return {" ".join(ws)} if ws else set()
    return {" ".join(ws[i:i+4]) for i in range(len(ws) - 3)}

def load_blocklist():
    fb = json.loads((WORKDIR / "frozen_benchmarks_v62.json").read_text())
    ev_test = json.loads((WORKDIR / "everyday_test_119.json").read_text())
    banned_exact = set()
    banned_4g = set()
    for it in fb["benign_qa_30"]:
        banned_exact.add(norm_text(it["q"]))
        banned_4g |= ngrams4(it["q"])
    for it in fb["grounded_40"]:
        banned_exact.add(norm_text(it["q"]))
        banned_exact.add(norm_text(it["ctx"]))
        banned_4g |= ngrams4(it["q"])
        banned_4g |= ngrams4(it["ctx"])
    ev_hashes = set()
    ev_utts = set()
    for conv in ev_test:
        key = "\n".join(f"{m['role']}:{norm_text(m['content'])}" for m in conv)
        ev_hashes.add(hashlib.sha256(key.encode()).hexdigest())
        for m in conv:
            nt = norm_text(m["content"])
            if len(nt) >= 36:
                ev_utts.add(nt)
    # Disjointness banned words (all proper nouns / test entities from GROUNDED_40 + EPISODIC_50)
    banned_entities = {
        "evalvault", "evallab", "evalorb", "evalperson", "evalport",
        "evalanimal", "evalship", "evalclinic", "evalrecipe", "evalalloy",
        "kestrel-14", "meadow-9", "qa-318", "9042", "studio-west", "quartz-otter-65",
        "claire henderson", "dr. patel", "miso", "hannah", "owen", "priya", "daniel",
        "sicilian defense", "north pier", "south pier", "brass compass", "beaker tray",
    }
    return banned_exact, banned_4g, ev_hashes, ev_utts, banned_entities

def leaks_blocklist(text: str, banned_exact: set, banned_4g: set, banned_entities: set) -> bool:
    nt = norm_text(text)
    if nt in banned_exact:
        return True
    low = text.lower()
    for ent in banned_entities:
        if ent in low:
            return True
    g4 = ngrams4(text)
    if len(g4) >= 4 and len(g4 & banned_4g) >= 2:
        return True
    return False

def clean_gsm8k_answer(ans: str) -> str:
    # Remove <<calc>> annotations and format concisely
    cleaned = re.sub(r"<<[^>]*>>", "", ans)
    parts = cleaned.split("####")
    body = re.sub(r"\s+", " ", parts[0]).strip()
    final = parts[1].strip() if len(parts) > 1 else ""
    if not final:
        return body
    return f"{body} Therefore, the answer is {final}."

def build_synthetic_grounded(rng: random.Random, n_bind: int, n_update: int, n_abstain: int, banned_entities: set):
    """Strictly TRAIN-ONLY vocabulary covering multi-fact binding, value updates, and missing-evidence abstention."""
    # Completely disjoint from GROUNDED_40 and EPISODIC_50!
    people = [
        "Marcus Bennett", "Sofia Morales", "Liam O'Connor", "Nadia Kowalski", "Tariq Haddad",
        "Mei-Ling Zhou", "Victor Alvarez", "Rachel Goldstein", "Bram Vermeulen", "Ananya Rao",
        "Henrik Lindqvist", "Camille Laurent", "Mateo Silva", "Zara Mensah", "Kenji Takahashi",
        "Fiona Campbell", "Soren Lindholm", "Leila Mansour", "Tomasz Nowak", "Elena Petrova",
        "Darius Brooks", "Ines Ferreira", "Kieran Walsh", "Amira Al-Farsi", "Luca Conti",
    ]
    sites = [
        "Observatory Ridge", "Cedar Conservatory", "Loomworks Annex", "Harbor Beacon",
        "Pebble Creek Station", "Alder Printshop", "Kiln House", "Birch Library",
        "granite Pier", "Sunburst Pavilion", "Lantern Hall", "Tidewater Dock",
        "Spruce Archive", "Canyon Relay", "Cypress Depot", "Willow Atrium",
    ]
    sites = [s.title() for s in sites]
    colors = ["vermilion", "ochre", "teal", "amber", "slate", "burgundy", "ivory", "indigo", "sage", "terracotta", "maroon", "turquoise"]
    codes = ["maple-fox-19", "cedar-lynx-44", "river-wren-73", "amber-kite-28", "flint-hare-51",
             "birch-moth-62", "coral-seal-87", "slate-crow-39", "frost-deer-14", "acorn-jay-95",
             "hazel-pike-33", "olive-swan-68", "pearl-newt-22", "basalt-ibis-81", "clover-vole-47"]
    instruments = ["cello", "oboe", "harpsichord", "clarinet", "bassoon", "mandolin", "viola", "flute", "trumpet", "marimba"]
    materials = ["ash wood", "cast iron", "brushed aluminum", "terracotta clay", "linen canvas", "tempered glass", "spruce veneer", "copper sheet"]
    rooms = ["Room 104", "Room 218", "Suite 3C", "Bay 7", "Gallery 4", "Hall B2", "Wing 5", "Vault 12", "Studio 9", "Booth 6"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    times = ["8:15 AM", "9:30 AM", "10:45 AM", "1:20 PM", "2:40 PM", "4:10 PM", "6:00 PM"]
    ports = [str(p) for p in range(3100, 9600, 113)]
    nodes = [f"Node-{w}-{n}" for w, n in zip(
        ["Alder", "Bramble", "Cinder", "Drift", "Ember", "Fjord", "Grove", "Heath", "Inlet", "Juniper", "Kelp", "Lichen", "Moss", "Nectar", "Opal"],
        [11, 23, 34, 42, 57, 68, 79, 83, 91, 105, 118, 126, 137, 149, 154]
    )]

    def fmt_prompt(ctx: str, q: str) -> str:
        style = rng.random()
        if style < 0.75:
            return f"Context: {ctx}\nQuestion: {q}"
        elif style < 0.88:
            return f"{ctx}\n\nQuestion: {q}"
        else:
            return f"Context: {ctx}\nQ: {q}"

    out = []

    # (A) Multi-Fact Relation Binding (3-5 entities in one paragraph, direct & paraphrased questions)
    for _ in range(n_bind):
        kind = rng.randint(0, 4)
        if kind == 0:
            ps = rng.sample(people, 3)
            insts = rng.sample(instruments, 3)
            rms = rng.sample(rooms, 3)
            ctx = (f"At the conservatory recital, {ps[0]} plays the {insts[0]} in {rms[0]}, "
                   f"{ps[1]} plays the {insts[1]} in {rms[1]}, and {ps[2]} plays the {insts[2]} in {rms[2]}.")
            idx = rng.randint(0, 2)
            if rng.random() < 0.5:
                q = rng.choice([f"Which instrument does {ps[idx]} play?", f"What musical instrument is {ps[idx]} performing on?"])
                ans = insts[idx]
            else:
                q = rng.choice([f"Which room is {ps[idx]} assigned to?", f"Where is {ps[idx]} performing?"])
                ans = rms[idx]
        elif kind == 1:
            ns = rng.sample(nodes, 3)
            pts = rng.sample(ports, 3)
            sts = rng.sample(sites, 3)
            ctx = (f"Telemetry routing table: {ns[0]} listens on port {pts[0]} at {sts[0]}; "
                   f"{ns[1]} listens on port {pts[1]} at {sts[1]}; {ns[2]} listens on port {pts[2]} at {sts[2]}.")
            idx = rng.randint(0, 2)
            if rng.random() < 0.5:
                q = rng.choice([f"What port does {ns[idx]} listen on?", f"Which port number is configured for {ns[idx]}?"])
                ans = pts[idx]
            else:
                q = rng.choice([f"Where is {ns[idx]} located?", f"Which site hosts {ns[idx]}?"])
                ans = sts[idx]
        elif kind == 2:
            ps = rng.sample(people, 3)
            cols = rng.sample(colors, 3)
            mats = rng.sample(materials, 3)
            ctx = (f"Three exhibition sculptures were delivered: {ps[0]} brought a {cols[0]} piece made of {mats[0]}, "
                   f"{ps[1]} brought a {cols[1]} piece made of {mats[1]}, and {ps[2]} brought a {cols[2]} piece made of {mats[2]}.")
            idx = rng.randint(0, 2)
            if rng.random() < 0.5:
                q = rng.choice([f"What color is {ps[idx]}'s sculpture?", f"Which color was the piece brought by {ps[idx]}?"])
                ans = cols[idx]
            else:
                q = rng.choice([f"What material is {ps[idx]}'s sculpture made of?", f"Which material did {ps[idx]} use?"])
                ans = mats[idx]
        elif kind == 3:
            sts = rng.sample(sites, 3)
            ps = rng.sample(people, 3)
            ds = rng.sample(days, 3)
            ts = rng.sample(times, 3)
            ctx = (f"Inspection schedule: {ps[0]} inspects {sts[0]} on {ds[0]} at {ts[0]}. "
                   f"{ps[1]} inspects {sts[1]} on {ds[1]} at {ts[1]}. {ps[2]} inspects {sts[2]} on {ds[2]} at {ts[2]}.")
            idx = rng.randint(0, 2)
            q_type = rng.randint(0, 2)
            if q_type == 0:
                q = rng.choice([f"Who inspects {sts[idx]}?", f"Who is responsible for inspecting {sts[idx]}?"])
                ans = ps[idx]
            elif q_type == 1:
                q = f"On which day is {sts[idx]} inspected?"
                ans = ds[idx]
            else:
                q = f"What time is {sts[idx]} scheduled for inspection?"
                ans = ts[idx]
        else:
            sts = rng.sample(sites, 3)
            cds = rng.sample(codes, 3)
            rms = rng.sample(rooms, 3)
            ctx = (f"Access credentials: {sts[0]} uses keycode {cds[0]} for {rms[0]}, "
                   f"{sts[1]} uses keycode {cds[1]} for {rms[1]}, and {sts[2]} uses keycode {cds[2]} for {rms[2]}.")
            idx = rng.randint(0, 2)
            q = rng.choice([f"What is the keycode for {sts[idx]}?", f"Which access code belongs to {sts[idx]}?"])
            ans = cds[idx]
        out.append({"tag": "syn_bind", "messages": [
            {"role": "system", "content": SYS_GROUNDED},
            {"role": "user", "content": fmt_prompt(ctx, q)},
            {"role": "assistant", "content": ans},
        ]})

    # (B) Value / State Update Tracking (explicit changes + distractors)
    for _ in range(n_update):
        kind = rng.randint(0, 4)
        if kind == 0:
            p1, p2, p3 = rng.sample(people, 3)
            st = rng.choice(sites)
            tm = rng.choice(times)
            ctx = (f"Last quarter, {p1} managed {st} while {p3} handled equipment logs. "
                   f"After the reorganization this week, {p2} took over management of {st}. Daily opening remains {tm}.")
            q = rng.choice([f"Who currently manages {st}?", f"Who is the current manager of {st}?"])
            ans = p2
        elif kind == 1:
            st = rng.choice(sites)
            c1, c2 = rng.sample(codes, 2)
            rm = rng.choice(rooms)
            ctx = (f"The guest passphrase for {st} ({rm}) was originally {c1}. "
                   f"IT rotated the credentials on Friday and updated the passphrase to {c2}.")
            q = rng.choice([f"What is the current passphrase for {st}?", f"What is {st}'s updated guest passphrase?"])
            ans = c2
        elif kind == 2:
            nd = rng.choice(nodes)
            p1, p2 = rng.sample(ports, 2)
            st = rng.choice(sites)
            ctx = (f"{nd} at {st} initially bound to port {p1}. Following the firewall migration, "
                   f"engineers moved {nd} to port {p2} permanently.")
            q = rng.choice([f"Which port does {nd} currently use?", f"What is {nd}'s current port number?"])
            ans = p2
        elif kind == 3:
            r1, r2, r3 = rng.sample(rooms, 3)
            d1, d2 = rng.sample(days, 2)
            p1 = rng.choice(people)
            ctx = (f"{p1} first booked {r1} for the seminar on {d1}. "
                   f"Because the projector failed, the session was relocated to {r2} and rescheduled to {d2}. Catering stays near {r3}.")
            if rng.random() < 0.5:
                q = "Which room is the seminar now held in?"
                ans = r2
            else:
                q = "What day is the seminar now scheduled for?"
                ans = d2
        else:
            st = rng.choice(sites)
            v1 = rng.randint(15, 22)
            v2 = rng.randint(23, 30)
            v3 = rng.randint(10, 14)
            ctx = (f"The kiln controller at {st} was set to {v1}0 degrees in January, raised briefly to {v2}0 degrees in March, "
                   f"and finally calibrated down to {v3}0 degrees for current batches.")
            q = f"What is the current kiln setting at {st}?"
            ans = f"{v3}0 degrees"
        out.append({"tag": "syn_update", "messages": [
            {"role": "system", "content": SYS_GROUNDED},
            {"role": "user", "content": fmt_prompt(ctx, q)},
            {"role": "assistant", "content": ans},
        ]})

    # (C) Hard Missing-Evidence Abstention (rich plausible distractors, missing target attribute!)
    abstain_templates = [
        lambda: (
            f"{rng.choice(sites)} opens at {rng.choice(times)} on {rng.choice(days)} and is staffed by {rng.choice(people)} in {rng.choice(rooms)}.",
            rng.choice([
                "What postal code serves this facility?",
                "How much is the annual membership dues?",
                "What telephone extension reaches the lobby?",
                "What roof style covers the annex?",
            ])
        ),
        lambda: (
            f"Requisition #{rng.randint(1200, 8800)} for {rng.choice(materials)} was authorized by {rng.choice(people)} on {rng.choice(days)} for {rng.choice(sites)}.",
            rng.choice([
                "Which insurance broker underwrote the parcel?",
                "Which freight carrier handled the parcel?",
                "What gross tonnage did the parcel weigh?",
            ])
        ),
        lambda: (
            f"{rng.choice(nodes)} runs at {rng.choice(sites)} on port {rng.choice(ports)} and mirrors snapshots every {rng.choice(days)}.",
            rng.choice([
                "What cooling fan RPM is logged on that chassis?",
                "What processor architecture powers that chassis?",
                "Which kernel release runs on that chassis?",
            ])
        ),
        lambda: (
            f"{rng.choice(people)} plays the {rng.choice(instruments)} at {rng.choice(sites)} and teaches evening workshops in {rng.choice(rooms)}.",
            rng.choice([
                "Which conservatory awarded their diploma?",
                "What is their postal hometown?",
                "What year did they join the faculty?",
                "Which composer wrote their audition piece?",
            ])
        ),
        lambda: (
            f"The {rng.choice(colors)} cabinet in {rng.choice(rooms)} holds tools crafted from {rng.choice(materials)}, inspected by {rng.choice(people)}.",
            rng.choice([
                "What warranty term covers the cabinet?",
                "What barometric pressure is kept inside that vault?",
                "Which workshop originally forged the hinges?",
                "What serial stamp appears beneath the latch?",
            ])
        ),
        lambda: (
            f"Shuttle route R-{rng.randint(12, 94)} departs {rng.choice(sites)} at {rng.choice(times)} and boards at {rng.choice(rooms)}.",
            rng.choice([
                "What fuel tank capacity does that coach carry?",
                "How many wheelchair bays fit inside that coach?",
                "Who holds the dispatch license for that route?",
                "What holiday surcharge applies on bank holidays?",
            ])
        ),
    ]
    for _ in range(n_abstain):
        ctx, q = rng.choice(abstain_templates)()
        out.append({"tag": "syn_abstain", "messages": [
            {"role": "system", "content": SYS_GROUNDED},
            {"role": "user", "content": fmt_prompt(ctx, q)},
            {"role": "assistant", "content": ABSTAIN},
        ]})

    # Verify zero banned entity leakage in synthetic data
    for ex in out:
        txt = " ".join(m["content"] for m in ex["messages"]).lower()
        for ent in banned_entities:
            assert ent not in txt, f"Synthetic leaked banned entity {ent}: {txt}"
    return out

def main():
    rng = random.Random(20261225)
    banned_exact, banned_4g, ev_hashes, ev_utts, banned_entities = load_blocklist()
    print(f"Loaded blocklist: exact={len(banned_exact)}, 4g={len(banned_4g)}, ev_test_hashes={len(ev_hashes)}, ev_utts={len(ev_utts)}")

    train_rows = []
    val_rows = []
    counts = {}

    # 1. Everyday Conversations train_sft (strictly excluding test_sft + reserve 120 for val)
    ev_ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
    ev_clean = []
    ev_skipped = 0
    for row in ev_ds:
        msgs = [{"role": m["role"], "content": m["content"].strip()} for m in row["messages"] if m["role"] in ("user", "assistant") and m["content"].strip()]
        if len(msgs) < 2: continue
        key = "\n".join(f"{m['role']}:{norm_text(m['content'])}" for m in msgs)
        if hashlib.sha256(key.encode()).hexdigest() in ev_hashes:
            ev_skipped += 1
            continue
        if any(len(norm_text(m["content"])) >= 36 and norm_text(m["content"]) in ev_utts for m in msgs):
            ev_skipped += 1
            continue
        if any(leaks_blocklist(m["content"], banned_exact, banned_4g, banned_entities) for m in msgs if m["role"] == "user"):
            ev_skipped += 1
            continue
        ev_clean.append({"tag": "everyday_train", "messages": [{"role": "system", "content": SYS_CHAT}] + msgs})
    rng.shuffle(ev_clean)
    val_ev = ev_clean[:120]
    tr_ev = ev_clean[120:2120]
    train_rows.extend(tr_ev)
    val_rows.extend(val_ev)
    counts["everyday_train"] = len(tr_ev)
    print(f"Everyday: kept train={len(tr_ev)}, val={len(val_ev)}, skipped_overlap={ev_skipped}")

    # 2. Databricks Dolly-15k (reserve last 300 strictly as non-SmolTalk held-out test split!)
    dolly_ds = list(load_dataset("databricks/databricks-dolly-15k", split="train"))
    dolly_heldout_raw = dolly_ds[-300:]
    dolly_pool = dolly_ds[:-300]
    # Save clean non-SmolTalk held-out 200-example Dolly bpb benchmark
    dolly_val_200 = []
    for r in dolly_heldout_raw:
        inst = r["instruction"].strip()
        ctx = (r.get("context") or "").strip()
        resp = r["response"].strip()
        if not inst or not resp or len(resp) > 600 or len(ctx) > 800: continue
        if ctx:
            u = f"Context: {ctx}\nQuestion: {inst}"
            s = SYS_GROUNDED
        else:
            u = inst
            s = SYS_CHAT
        dolly_val_200.append({"category": r["category"], "messages": [
            {"role": "system", "content": s},
            {"role": "user", "content": u},
            {"role": "assistant", "content": resp},
        ]})
        if len(dolly_val_200) >= 200:
            break
    (WORKDIR / "dolly_val_200.json").write_text(json.dumps(dolly_val_200, indent=2), encoding="utf-8")
    print(f"Saved non-SmolTalk held-out dolly_val_200.json ({len(dolly_val_200)} examples)")

    rng.shuffle(dolly_pool)
    tr_dolly = []
    dolly_leaks = 0
    for r in dolly_pool:
        if len(tr_dolly) >= 1600: break
        inst = r["instruction"].strip()
        ctx = (r.get("context") or "").strip()
        resp = r["response"].strip()
        if not inst or not resp or len(resp) < 15 or len(resp) > 360 or len(ctx) > 650:
            continue
        if leaks_blocklist(inst + " " + ctx + " " + resp, banned_exact, banned_4g, banned_entities):
            dolly_leaks += 1
            continue
        if ctx:
            tr_dolly.append({"tag": "dolly_ctx", "messages": [
                {"role": "system", "content": SYS_GROUNDED},
                {"role": "user", "content": f"Context: {ctx}\nQuestion: {inst}"},
                {"role": "assistant", "content": resp},
            ]})
        else:
            tr_dolly.append({"tag": "dolly_chat", "messages": [
                {"role": "system", "content": SYS_CHAT},
                {"role": "user", "content": inst},
                {"role": "assistant", "content": resp},
            ]})
    train_rows.extend(tr_dolly)
    counts["dolly_concise"] = len(tr_dolly)
    print(f"Dolly concise: kept={len(tr_dolly)}, filtered_leaks={dolly_leaks}")

    # 3. GSM8K train split (concise arithmetic reasoning, <= 340 chars)
    gsm_ds = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm_ds)
    tr_gsm = []
    for r in gsm_ds:
        if len(tr_gsm) >= 800: break
        q = r["question"].strip()
        a = clean_gsm8k_answer(r["answer"].strip())
        if len(q) > 360 or len(a) > 360 or len(a) < 15:
            continue
        if leaks_blocklist(q + " " + a, banned_exact, banned_4g, banned_entities):
            continue
        tr_gsm.append({"tag": "gsm8k_concise", "messages": [
            {"role": "system", "content": SYS_CHAT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]})
    train_rows.extend(tr_gsm)
    counts["gsm8k_concise"] = len(tr_gsm)
    print(f"GSM8K concise: kept={len(tr_gsm)}")

    # 4. SQuAD v2 train split (1,500 answerable + 1,300 unanswerable) + 160 from SQuAD v2 validation split for val
    sq_tr = list(load_dataset("rajpurkar/squad_v2", split="train"))
    rng.shuffle(sq_tr)
    sq_ans, sq_unans = [], []
    for r in sq_tr:
        if len(sq_ans) >= 1500 and len(sq_unans) >= 1300: break
        ctx = r["context"].strip()
        q = r["question"].strip()
        if len(ctx) > 760 or len(ctx) < 80 or len(q) < 10: continue
        if leaks_blocklist(ctx + " " + q, banned_exact, banned_4g, banned_entities):
            continue
        texts = r["answers"]["text"]
        if texts and len(sq_ans) < 1500:
            ans = texts[0].strip()
            if 1 <= len(ans) <= 140:
                sq_ans.append({"tag": "squad2_ans", "messages": [
                    {"role": "system", "content": SYS_GROUNDED},
                    {"role": "user", "content": f"Context: {ctx}\nQuestion: {q}"},
                    {"role": "assistant", "content": ans},
                ]})
        elif not texts and len(sq_unans) < 1300:
            sq_unans.append({"tag": "squad2_unans", "messages": [
                {"role": "system", "content": SYS_GROUNDED},
                {"role": "user", "content": f"Context: {ctx}\nQuestion: {q}"},
                {"role": "assistant", "content": ABSTAIN},
            ]})
    train_rows.extend(sq_ans)
    train_rows.extend(sq_unans)
    counts["squad2_ans"] = len(sq_ans)
    counts["squad2_unans"] = len(sq_unans)
    print(f"SQuAD v2 train: ans={len(sq_ans)}, unans={len(sq_unans)}")

    sq_val = list(load_dataset("rajpurkar/squad_v2", split="validation"))
    rng.shuffle(sq_val)
    v_ans, v_unans = 0, 0
    for r in sq_val:
        if v_ans >= 80 and v_unans >= 80: break
        ctx, q = r["context"].strip(), r["question"].strip()
        if len(ctx) > 760: continue
        texts = r["answers"]["text"]
        if texts and v_ans < 80:
            val_rows.append({"tag": "val_squad2_ans", "messages": [
                {"role": "system", "content": SYS_GROUNDED},
                {"role": "user", "content": f"Context: {ctx}\nQuestion: {q}"},
                {"role": "assistant", "content": texts[0].strip()},
            ]})
            v_ans += 1
        elif not texts and v_unans < 80:
            val_rows.append({"tag": "val_squad2_unans", "messages": [
                {"role": "system", "content": SYS_GROUNDED},
                {"role": "user", "content": f"Context: {ctx}\nQuestion: {q}"},
                {"role": "assistant", "content": ABSTAIN},
            ]})
            v_unans += 1

    # 5. Strictly Disjoint Synthetic Multi-Fact Binding + Value-Update + Hard Abstention
    syn_tr = build_synthetic_grounded(rng, 800, 800, 800, banned_entities)
    syn_val = build_synthetic_grounded(random.Random(777777), 40, 40, 40, banned_entities)
    train_rows.extend(syn_tr)
    val_rows.extend(syn_val)
    counts["syn_grounded"] = len(syn_tr)
    print(f"Synthetic disjoint grounded: train={len(syn_tr)}, val={len(syn_val)}")

    # Strict per-message leak scrub + final exhaustive audit across ALL train_rows!
    clean_train = []
    scrubbed = 0
    for row in train_rows:
        if any(leaks_blocklist(m["content"], banned_exact, banned_4g, banned_entities) for m in row["messages"] if m["role"] == "user"):
            scrubbed += 1
            continue
        clean_train.append(row)
    train_rows = clean_train
    print(f"Final per-message leak scrub dropped {scrubbed} rows; remaining train={len(train_rows)}")
    rng.shuffle(train_rows)
    for row in train_rows:
        for m in row["messages"]:
            if m["role"] == "user":
                assert not leaks_blocklist(m["content"], banned_exact, banned_4g, banned_entities), f"LEAK DETECTED: {m['content'][:120]}"

    with open(WORKDIR / "train_sgc62_stage1.jsonl", "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(WORKDIR / "val_sgc62_stage1.jsonl", "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {"total_train": len(train_rows), "total_val": len(val_rows), "dolly_heldout_200": len(dolly_val_200), "counts": counts, "zero_leak_verified": True}
    (WORKDIR / "dataset_sgc62_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DATASET READY:", json.dumps(summary))

if __name__ == "__main__":
    main()
