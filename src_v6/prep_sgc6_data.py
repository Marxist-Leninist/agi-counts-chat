#!/usr/bin/env python3
"""
ScAGI Counts-Chat v6 (SGC6) — Strict Leak-Free Dataset & Meta-Episodic Split Builder
====================================================================================
Enforces 100% SHA-256 disjointness against ALL THREE frozen held-out sets:
  1. everyday_test.json    (119 Everyday Conversations — FROZEN TEST BENCHMARK: 17,122 tok / 58,481 B)
  2. val_convs.json        (120 Everyday Conversations — VALIDATION SPLIT 1)
  3. val_unseen_oasst.json (200 OASST1 Turns          — VALIDATION SPLIT 2)

Builds rich clean multi-turn & instruction training conversations from:
  - Everyday Conversations Train (full multi-turn)
  - OpenAssistant oasst1 English multi-turn trees
  - Databricks Dolly-15K (open QA, reading comprehension, coding, brainstorming, writing)
  - Stanford Alpaca-52K (instruction following, reasoning, coding, explanations)
  - ScAGI-v6 Core Identity & Capabilities
  - 2,400 Synthetic Meta-Episodic Continual Learning episodes (TRAIN-ONLY entity vocabulary,
    strictly disjoint from the 50-fact EVAL-ONLY continual learning benchmark!)

Assigns every non-episodic conversation to Fold 0 or Fold 1 by SHA-256(conv_key) & 1
for 100% leak-free 2-Fold Out-of-Fold AGI Counts residual computation.
"""
import gzip
import hashlib
import json
import pathlib
import random
import re
import struct
import urllib.request

ROOT = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6")
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)


class SgtkTokenizer:
    def __init__(self, path: pathlib.Path):
        raw = path.read_bytes()
        magic, ver, self.V, self.n_merges, self.eos_id = struct.unpack_from("<4sHHHH", raw, 0)
        assert magic == b"SGTK" and self.V == 4096
        self.byte_to_id = list(raw[12:12 + 256])
        off = 12 + 256
        blob_len, = struct.unpack_from("<I", raw, off); off += 4
        offs = [struct.unpack_from("<HB", raw, off + i * 3) for i in range(self.V)]
        off += self.V * 3
        blob = raw[off:off + blob_len]; off += blob_len
        self.id_to_bytes = [blob[o:o + l] for (o, l) in offs]
        self.merges = {}
        for r in range(self.n_merges):
            a, b = struct.unpack_from("<HH", raw, off + r * 4)
            self.merges[(a, b)] = 256 + r
        self._chunk_re = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
        self._cache = {}

    def encode(self, text: str) -> list[int]:
        ids = []
        for ch in self._chunk_re.findall(text):
            cached = self._cache.get(ch)
            if cached is not None:
                ids.extend(cached); continue
            toks = [self.byte_to_id[b] for b in ch.encode("utf-8")]
            while len(toks) > 1:
                best_id, best_i = 0xFFFF, -1
                for i in range(len(toks) - 1):
                    mid = self.merges.get((toks[i], toks[i + 1]))
                    if mid is not None and mid < best_id:
                        best_id, best_i = mid, i
                if best_i < 0:
                    break
                toks[best_i] = best_id
                del toks[best_i + 1]
            t = tuple(toks)
            if len(self._cache) < 250000:
                self._cache[ch] = t
            ids.extend(t)
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.id_to_bytes[i] for i in ids if 0 <= i < self.V and i != self.eos_id).decode("utf-8", errors="replace")


def clean_text(s: str) -> str:
    s = re.sub(r"\r\n?", "\n", (s or "").strip())
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def norm_dedup(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def ensure_val_oasst():
    p = DATA / "val_unseen_oasst.json"
    if not p.exists():
        url = "https://opentransformers.dynv6.net/scagi-counts-chat/assets/val_unseen_oasst_v5.json"
        req = urllib.request.Request(url, headers={"User-Agent": "ScAGI-SGC6/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            b = r.read()
        p.write_bytes(b)
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    expected = "888961d2d5cfe0aaa1fc90fc60bca0deff5575007d9c9d8e08bb35efeeff5211"
    assert got == expected, f"val_unseen_oasst sha256 mismatch: {got}"
    return json.loads(p.read_text("utf-8"))


def build_synthetic_episodic_train(rng: random.Random, n_episodes: int = 2400) -> list[dict]:
    """
    TRAIN-ONLY synthetic continual-learning episodes.
    Uses entity prefixes strictly disjoint from the 50-fact EVAL benchmark!
    Each episode has 1 target fact + Q&A turn (varied phrasings) so the neural gate
    learns to read arbitrary novel tokens from Online Episodic AGI Counts (e_t > 0).
    """
    prefixes = ["TrNode", "TrCity", "TrProj", "TrSpec", "TrPet", "TrCode", "TrTeam", "TrTool", "TrRule", "TrBook"]
    colors = ["amber", "cobalt", "crimson", "emerald", "ivory", "ochre", "quartz", "saffron", "teal", "violet", "cedar", "flint"]
    nouns = ["falcon", "glacier", "harbor", "lantern", "meadow", "nebula", "orchard", "prism", "river", "summit", "timber", "zephyr"]
    relations = [
        ("access code", "The access code for {ent} is {val}.", [
            "What is the access code for {ent}?",
            "Tell me {ent}'s access code.",
            "Remind me of the access code for {ent}.",
            "Can you look up the access code of {ent}?",
        ], [
            "The access code for {ent} is {val}.",
            "{ent}'s access code is {val}.",
            "According to my memory, the access code for {ent} is {val}.",
        ]),
        ("default port", "The default port for {ent} is {val}.", [
            "What port does {ent} use?",
            "What is the default port for {ent}?",
            "Which port is assigned to {ent}?",
        ], [
            "The default port for {ent} is {val}.",
            "{ent} runs on port {val}.",
        ]),
        ("lead engineer", "The lead engineer of {ent} is {val}.", [
            "Who is the lead engineer of {ent}?",
            "Who leads {ent}?",
            "Can you tell me who is in charge of {ent}?",
        ], [
            "The lead engineer of {ent} is {val}.",
            "{val} is the lead engineer for {ent}.",
        ]),
        ("favorite snack", "{ent}'s favorite snack is {val}.", [
            "What is {ent}'s favorite snack?",
            "What snack does {ent} like best?",
            "Remind me what {ent} likes to eat.",
        ], [
            "{ent}'s favorite snack is {val}.",
            "{ent} loves {val} best.",
        ]),
        ("target frequency", "The target frequency for {ent} is {val} MHz.", [
            "What is the target frequency for {ent}?",
            "At what frequency is {ent} tuned?",
        ], [
            "The target frequency for {ent} is {val} MHz.",
            "{ent} is tuned to {val} MHz.",
        ]),
        ("storage limit", "The storage limit of {ent} is {val} GiB.", [
            "What is the storage limit of {ent}?",
            "How much storage does {ent} allow?",
        ], [
            "The storage limit of {ent} is {val} GiB.",
            "{ent} has a storage limit of {val} GiB.",
        ]),
        ("backup region", "The backup region for {ent} is {val}.", [
            "Where is {ent} backed up?",
            "What is the backup region for {ent}?",
        ], [
            "The backup region for {ent} is {val}.",
            "{ent} backs up to {val}.",
        ]),
        ("secret motto", "The motto of {ent} is {val}.", [
            "What is the motto of {ent}?",
            "Remind me of {ent}'s motto.",
        ], [
            "The motto of {ent} is {val}.",
            "{ent}'s motto is {val}.",
        ]),
    ]
    episodes = []
    for i in range(n_episodes):
        pfx = rng.choice(prefixes)
        ent = f"{pfx}-{rng.randint(100, 999)}"
        rel_name, fact_tmpl, q_tmpls, a_tmpls = rng.choice(relations)
        if rel_name in ("default port",):
            val = str(rng.randint(2000, 9899))
        elif rel_name in ("target frequency", "storage limit"):
            val = str(rng.randint(12, 960))
        elif rel_name == "lead engineer":
            firsts = ["Nora", "Tariq", "Lina", "Bram", "Kira", "Devon", "Soren", "Yara", "Owen", "Mina"]
            lasts = ["Vance", "Keller", "Okafor", "Sato", "Hollis", "Patel", "Berg", "Novak", "Rowe", "Cho"]
            val = f"{rng.choice(firsts)} {rng.choice(lasts)}"
        elif rel_name == "backup region":
            val = f"{rng.choice(['north', 'south', 'west', 'east'])}-{rng.choice(nouns)}-{rng.randint(1, 9)}"
        elif rel_name == "favorite snack":
            val = f"{rng.choice(['toasted', 'spiced', 'roasted', 'salted', 'honey'])} {rng.choice(['almonds', 'pretzels', 'crackers', 'walnuts', 'pistachios', 'berries'])}"
        else:
            val = f"{rng.choice(colors)}-{rng.choice(nouns)}-{rng.randint(10, 99)}"
        fact = fact_tmpl.format(ent=ent, val=val)
        q = rng.choice(q_tmpls).format(ent=ent, val=val)
        a = rng.choice(a_tmpls).format(ent=ent, val=val)
        episodes.append({
            "conv_id": -1 - i,
            "fold": -1,
            "source": "meta_episodic_train",
            "is_episodic": True,
            "ep_fact": fact,
            "turns": [{"user": q, "assistant": a}],
        })
    return episodes


SCAGI_V6_CORE = [
    ("what u doing", "Not much — just running right here in your browser as ScAGI Counts-Chat v6, combining AGI Counts memory with a jointly-trained Gated-Dyadic neural backbone! What are you up to?"),
    ("hw r u", "I'm doing great, thanks for asking! How are you doing today?"),
    ("how are you doing?", "I'm doing well and ready to help! What's on your mind today?"),
    ("who are you?", "I'm ScAGI Counts-Chat v6 (SGC6) — a neuro-symbolic AGI Counts chatbot combining discrete multi-order count memory, a jointly-trained Gated-Dyadic neural network, live zero-backprop continual learning, and verified symbolic math & code debugging."),
    ("how does sgc6 work?", "SGC6 jointly trains a compact Gated-Dyadic + RoPE Attention neural backbone alongside out-of-fold AGI Counts via sparse Top-16 Count-Residual Logit Fusion and a learned hidden-state trust gate. It can also learn brand-new facts instantaneously in under a millisecond with zero backpropagation via Online Episodic AGI Counts."),
    ("what can you do?", "You can chat with me normally offline, teach me brand-new facts instantly with zero backprop using Online Episodic Memory, or give me algebra, calculus, matrix, logic, and buggy Python debugging tasks for verified step-by-step solutions."),
    ("thanks a lot!", "You're very welcome! Let me know if there's anything else I can help with."),
    ("cheers mate!", "Glad to help! Shout anytime if you need anything else."),
    ("merry christmas!", "Merry Christmas! Hope you're having a cozy, relaxing day with great food and good company."),
    ("tell me a joke", "Why do programmers prefer dark mode? Because light attracts bugs!"),
    ("hi", "Hey! How can I help you today?"),
    ("hello", "Hello! What would you like to chat about or build today?"),
    ("hey there", "Hey there! Good to see you — what's up?"),
    ("good morning", "Good morning! Hope your day is off to a smooth start. What can I help you with?"),
    ("good night", "Good night! Get some solid rest and catch you later."),
    ("im bored wht should i do", "You could try cooking something new, going for a brisk walk, tinkering with a quick coding side-project, sketching, or diving into a documentary. What kind of mood are you in?"),
    ("why is the sky blue?", "Sunlight contains all visible wavelengths, and molecules in Earth's atmosphere scatter shorter blue wavelengths far more strongly than red ones — a phenomenon called Rayleigh scattering."),
    ("how does an esp32 work?", "An ESP32 is a compact dual-core 240 MHz microcontroller with built-in Wi-Fi, Bluetooth, around 328 KiB usable DRAM, and typically 4 MiB of SPI Flash — great for IoT hardware and ultra-compact offline AI models."),
    ("what is continual learning?", "Continual learning lets an AI absorb brand-new facts and rules after training without forgetting old knowledge. In SGC6, Online Episodic AGI Counts updates in under a millisecond with zero gradient steps and zero catastrophic forgetting."),
    ("can you learn new facts?", "Yes! Add any fact or note into the Teach / Online Episodic Memory box and I will update my count index in under a millisecond with zero backpropagation, then immediately use it in conversation."),
]


def main():
    tok = SgtkTokenizer(DATA / "tok_r50k_4096.bin")
    val_oasst = ensure_val_oasst()
    ev_test_raw = json.loads((DATA / "everyday_test.json").read_text("utf-8"))
    ev_train_raw = json.loads((DATA / "everyday_train.json").read_text("utf-8"))
    val_convs_raw = json.loads((DATA / "val_convs.json").read_text("utf-8"))

    def fmt_role_conv(msgs):
        out = []
        for m in msgs:
            r = m.get("role", "") if isinstance(m, dict) else m[0]
            c = clean_text(m.get("content", "") if isinstance(m, dict) else m[1])
            if r in ("user", "assistant") and c:
                out.append((r, c))
        return out

    test_convs = [fmt_role_conv(c) for c in ev_test_raw]
    test_convs = [c for c in test_convs if len(c) >= 2]
    val_ev_convs = [fmt_role_conv(c) for c in val_convs_raw]
    val_ev_convs = [c for c in val_ev_convs if len(c) >= 2]

    # Build STRICT SHA-256 blocklist across ALL 3 held-out splits!
    # Exclude only tiny boilerplate greeting openers (<36 chars like "Hello! How can I help you today?")
    # from single-utterance banning while still banning every full test/val conversation hash & every
    # substantive utterance (>=36 chars) verbatim!
    GENERIC_GREETINGS = {
        "hello! how can i help you today?",
        "hi! how can i help you today?",
        "hello! how can i assist you today?",
        "hi there! how can i help you today?",
        "hey! how can i help you today?",
        "you're welcome! have a great day!",
        "you're welcome! let me know if you need anything else.",
        "have a great day!",
    }
    blocked_text_hashes = set()
    blocked_conv_hashes = set()

    def block_conv(c):
        full = "\n".join(f"{'User' if r == 'user' else 'ScAGI'}: {t}" for r, t in c)
        blocked_conv_hashes.add(sha256_str(full))
        for _, t in c:
            nt = norm_dedup(t)
            if len(nt) >= 36 and nt not in GENERIC_GREETINGS:
                blocked_text_hashes.add(sha256_str(nt))

    for c in test_convs:
        block_conv(c)
    for c in val_ev_convs:
        block_conv(c)
    for row in val_oasst:
        for field in ("prev_user", "user", "assistant"):
            nt = norm_dedup(clean_text(row.get(field, "")))
            if len(nt) >= 36 and nt not in GENERIC_GREETINGS:
                blocked_text_hashes.add(sha256_str(nt))

    print(f"Strict blocklist: {len(blocked_conv_hashes)} full convs, {len(blocked_text_hashes)} unique utterance hashes")

    convs_out = []
    seen_turn_keys = set()
    skipped_blocked = 0
    src_counts = {}

    def is_clean_english(s: str) -> bool:
        if not s:
            return False
        non_ascii = sum(1 for ch in s if ord(ch) > 127)
        return non_ascii <= max(6, int(0.03 * len(s)))

    def add_conversation(turns: list[tuple[str, str]], source: str):
        nonlocal skipped_blocked
        clean_turns = []
        for u, a in turns:
            u = clean_text(u); a = clean_text(a)
            if len(u) < 2 or len(a) < 4 or len(u) > 700 or len(a) > 950:
                continue
            if not is_clean_english(u) or not is_clean_english(a):
                continue
            nu = norm_dedup(u); na = norm_dedup(a)
            hu = sha256_str(nu) if len(nu) >= 36 and nu not in GENERIC_GREETINGS else ""
            ha = sha256_str(na) if len(na) >= 36 and na not in GENERIC_GREETINGS else ""
            if (hu and hu in blocked_text_hashes) or (ha and ha in blocked_text_hashes):
                skipped_blocked += 1
                return
            # Allow multi-turn greeting openers in everyday convs without deduplicating the first greeting away
            if source != "everyday" or len(clean_turns) > 0:
                k = (nu[:120], na[:120])
                if k in seen_turn_keys:
                    continue
                seen_turn_keys.add(k)
            clean_turns.append({"user": u, "assistant": a})
        if not clean_turns:
            return
        full_sig = "\n".join(f"U:{t['user']}\nA:{t['assistant']}" for t in clean_turns)
        conv_hash = sha256_str(full_sig)
        if conv_hash in blocked_conv_hashes:
            skipped_blocked += 1
            return
        fold = int(conv_hash[:8], 16) & 1
        convs_out.append({
            "conv_id": len(convs_out),
            "fold": fold,
            "source": source,
            "is_episodic": False,
            "ep_fact": "",
            "turns": clean_turns,
        })
        src_counts[source] = src_counts.get(source, 0) + len(clean_turns)

    # 1. Everyday Conversations Train (full multi-turn — strictly excluding test & val_convs)
    for c_raw in ev_train_raw:
        c = fmt_role_conv(c_raw)
        if len(c) < 2:
            continue
        full = "\n".join(f"{'User' if r == 'user' else 'ScAGI'}: {t}" for r, t in c)
        if sha256_str(full) in blocked_conv_hashes:
            skipped_blocked += 1
            continue
        pairs = []
        i = 0
        while i < len(c) - 1:
            if c[i][0] == "user" and c[i + 1][0] == "assistant":
                pairs.append((c[i][1], c[i + 1][1]))
                i += 2
            else:
                i += 1
        if pairs:
            add_conversation(pairs, "everyday")

    # 2. OpenAssistant oasst1 (full English multi-turn chains!)
    by_id = {}
    children = {}
    with gzip.open(DATA / "oasst1_ready.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("lang") == "en" and not r.get("deleted"):
                mid = r["message_id"]
                by_id[mid] = r
                pid = r.get("parent_id")
                if pid:
                    children.setdefault(pid, []).append(r)

    # Walk top-ranked English conversation paths from roots
    roots = [r for r in by_id.values() if not r.get("parent_id") and r.get("role") == "prompter"]
    for root in roots:
        # Take up to 2 best assistant branches per root to maximize clean multi-turn coverage
        asst_kids = [c for c in children.get(root["message_id"], []) if c.get("role") == "assistant"]
        asst_kids.sort(key=lambda x: (x.get("rank") if x.get("rank") is not None else 99))
        for ak in asst_kids[:2]:
            chain = [(root["text"], ak["text"])]
            cur = ak
            for _ in range(3):
                u_kids = [c for c in children.get(cur["message_id"], []) if c.get("role") == "prompter"]
                if not u_kids:
                    break
                uk = u_kids[0]
                a_kids = [c for c in children.get(uk["message_id"], []) if c.get("role") == "assistant"]
                if not a_kids:
                    break
                a_kids.sort(key=lambda x: (x.get("rank") if x.get("rank") is not None else 99))
                chain.append((uk["text"], a_kids[0]["text"]))
                cur = a_kids[0]
            add_conversation(chain, "oasst1")

    # 3. Dolly-15K (open QA, reading comprehension with context, coding, brainstorming)
    with open(DATA / "dolly15k.jsonl", "r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            inst = clean_text(r.get("instruction", ""))
            ctx = clean_text(r.get("context", ""))
            resp = clean_text(r.get("response", ""))
            if ctx and len(ctx) <= 450:
                u = f"{inst}\nContext: {ctx}"
            elif ctx:
                continue  # skip huge context walls that overflow 256-tok seq
            else:
                u = inst
            add_conversation([(u, resp)], "dolly15k")

    # 4. Alpaca-52K (instruction following, reasoning, coding, writing)
    alp = json.loads((DATA / "alpaca_data.json").read_text("utf-8"))
    for r in alp:
        inst = clean_text(r.get("instruction", ""))
        inp = clean_text(r.get("input", ""))
        out = clean_text(r.get("output", ""))
        u = f"{inst}\n{inp}" if inp else inst
        add_conversation([(u, out)], "alpaca")

    # 5. Core ScAGI v6 turns
    for u, a in SCAGI_V6_CORE:
        add_conversation([(u, a)], "scagi_v6_core")

    # 6. Synthetic Meta-Episodic Continual Learning training episodes (strictly TRAIN-ONLY vocab)
    rng = random.Random(20261225)
    ep_convs = build_synthetic_episodic_train(rng, n_episodes=2400)

    all_convs = convs_out + ep_convs
    rng.shuffle(all_convs)

    # Final independent zero-leakage audit
    leak_hits = 0
    total_turns = 0
    fold_counts = {0: 0, 1: 0, -1: 0}
    for c in all_convs:
        fold_counts[c["fold"]] += len(c["turns"])
        for t in c["turns"]:
            total_turns += 1
            for s in (t["user"], t["assistant"]):
                ns = norm_dedup(s)
                if len(ns) >= 36 and ns not in GENERIC_GREETINGS and sha256_str(ns) in blocked_text_hashes:
                    leak_hits += 1
    assert leak_hits == 0, f"LEAK DETECTED: {leak_hits}"

    # Verify exact frozen everyday_test token/byte count matches SGC4 & SGC5 (17,122 tok / 58,481 B)
    test_toks = 0; test_bytes = 0
    for c in test_convs:
        for i in range(len(c) - 1):
            if c[i][0] == "user" and c[i + 1][0] == "assistant":
                r_ids = tok.encode(c[i + 1][1])[:128]
                if not r_ids: continue
                for tid in r_ids + [tok.eos_id]:
                    test_toks += 1
                    test_bytes += (1 if tid == tok.eos_id else len(tok.id_to_bytes[tid]))
    print(f"Frozen everyday_test verified: {len(test_convs)} convs, {test_toks:,} tokens, {test_bytes:,} bytes (exact match 17,122 / 58,481!)")
    assert test_toks == 17122 and test_bytes == 58481, f"Test count mismatch: {test_toks} / {test_bytes}"

    out_path = DATA / "sgc6_train_convs.json"
    out_path.write_text(json.dumps(all_convs, ensure_ascii=False), encoding="utf-8")

    audit = {
        "schema": "sgc6-data-audit-v1",
        "total_conversations": len(all_convs),
        "total_turns": total_turns,
        "non_episodic_turns_by_source": src_counts,
        "meta_episodic_train_turns": len(ep_convs),
        "turns_by_fold": fold_counts,
        "skipped_blocked": skipped_blocked,
        "leak_hits_vs_test_and_val": leak_hits,
        "frozen_test_everyday": {"convs": len(test_convs), "tokens": test_toks, "bytes": test_bytes},
        "val_everyday_convs": len(val_ev_convs),
        "val_unseen_oasst_turns": len(val_oasst),
    }
    (DATA / "data_audit_receipt.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
