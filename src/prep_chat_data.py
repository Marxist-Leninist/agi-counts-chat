#!/usr/bin/env python3
"""
Download & prepare clean, open-license multi-turn conversational datasets for ScAGI-Counts-Chat (SGC4),
strictly SHA-256-disjoint from the frozen Everyday Conversations test split (test_chat.json) so
held-out perplexity / bpb comparisons against ScAGI-Counts v3 (1.8558 bpb / 60.58 ppl) are 100% apples-to-apples!
"""
import gzip
import hashlib
import json
import pathlib
import random
import re
import shutil
import urllib.request

ROOT = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-chat")
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)

# Reuse exact frozen Everyday Conversations split & OpenAI r50k_base V=4096 tokenizer
SRC_ESP = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-esp32-v3")
shutil.copy2(SRC_ESP / "artifacts/tok_r50k_4096.bin", DATA / "tok_r50k_4096.bin")
shutil.copy2(SRC_ESP / "data/everyday/train_chat.json", DATA / "everyday_train.json")
shutil.copy2(SRC_ESP / "data/everyday/test_chat.json", DATA / "everyday_test.json")


def fetch_file(url: str, dst: pathlib.Path):
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    print(f"Downloading {url} -> {dst.name}...")
    req = urllib.request.Request(url, headers={"User-Agent": "ScAGI-Counts-Chat/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        dst.write_bytes(r.read())
    print(f"  saved {dst.stat().st_size:,} B")
    return dst


def get_parquet_urls(dataset_id: str, config: str = "default", split: str = "train") -> list[str]:
    url = f"https://huggingface.co/api/datasets/{dataset_id}/parquet/{config}/{split}"
    req = urllib.request.Request(url, headers={"User-Agent": "ScAGI-Counts-Chat/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def clean_text(s: str) -> str:
    s = re.sub(r"\r\n?", "\n", (s or "").strip())
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def norm_dedup(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def main():
    # 1. Load frozen Everyday Conversations test split FIRST to build strict SHA-256 blocklist
    ev_test_raw = json.loads((DATA / "everyday_test.json").read_text("utf-8"))
    ev_train_raw = json.loads((DATA / "everyday_train.json").read_text("utf-8"))

    def fmt_conv(msgs):
        out = []
        for m in msgs:
            r = m.get("role", ""); c = clean_text(m.get("content", ""))
            if r in ("user", "assistant") and c:
                out.append((r, c))
        return out

    test_convs = [fmt_conv(c) for c in ev_test_raw]
    test_convs = [c for c in test_convs if len(c) >= 2]
    # Build strict blocklist of every test conversation + every test assistant reply
    blocked_hashes = set()
    for c in test_convs:
        full_str = "\n".join(f"{'User' if r=='user' else 'ScAGI'}: {t}" for r, t in c)
        blocked_hashes.add(hashlib.sha256(full_str.encode("utf-8")).hexdigest())
        for r, t in c:
            if len(t) >= 20:
                blocked_hashes.add(hashlib.sha256(norm_dedup(t).encode("utf-8")).hexdigest())

    # Convert conversations into structured (prev_user, user, assistant, source) pairs
    all_pairs = []
    seen_pairs = set()

    def add_pair(prev_u: str, u: str, a: str, src: str):
        u = clean_text(u); a = clean_text(a); prev_u = clean_text(prev_u)
        if not u or not a or len(u) < 2 or len(a) < 8:
            return
        if len(u) > 420 or len(a) > 480:
            return
        # Reject code-heavy / markdown-table walls so chat replies stay conversational & crisp
        if a.count("```") > 0 or a.count("|") > 4 or a.count("\n") > 6:
            return
        # Keep clean English ASCII/common punctuation
        non_ascii = sum(1 for ch in (u + a) if ord(ch) > 127)
        if non_ascii > 6:
            return
        hu = hashlib.sha256(norm_dedup(u).encode("utf-8")).hexdigest()
        ha = hashlib.sha256(norm_dedup(a).encode("utf-8")).hexdigest()
        if hu in blocked_hashes or ha in blocked_hashes:
            return
        key = (norm_dedup(u)[:120], norm_dedup(a)[:120])
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        all_pairs.append({"prev_user": prev_u, "user": u, "assistant": a, "source": src})

    # Source 1: Everyday Conversations train (Apache-2.0) — split 120 convs out as validation!
    rng = random.Random(2026)
    ev_tr_convs = [fmt_conv(c) for c in ev_train_raw]
    ev_tr_convs = [c for c in ev_tr_convs if len(c) >= 2]
    # Remove any conv matching test hash
    ev_tr_clean = []
    for c in ev_tr_convs:
        full_str = "\n".join(f"{'User' if r=='user' else 'ScAGI'}: {t}" for r, t in c)
        if hashlib.sha256(full_str.encode("utf-8")).hexdigest() not in blocked_hashes:
            ev_tr_clean.append(c)
    rng.shuffle(ev_tr_clean)
    val_convs = ev_tr_clean[:120]
    for c in val_convs:
        for r, t in c:
            if len(t) >= 20:
                blocked_hashes.add(hashlib.sha256(norm_dedup(t).encode("utf-8")).hexdigest())
    for c in ev_tr_clean[120:]:
        prev_u = ""
        for i in range(len(c) - 1):
            if c[i][0] == "user" and c[i + 1][0] == "assistant":
                add_pair(prev_u, c[i][1], c[i + 1][1], "everyday")
                prev_u = c[i][1]
    print(f"After everyday-conversations: {len(all_pairs):,} train pairs (val_convs={len(val_convs)}, test_convs={len(test_convs)})")

    # Source 2: OpenAssistant/oasst1 (Apache-2.0, real human multi-turn English trees!)
    try:
        pf = fetch_file("https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.messages.jsonl.gz", DATA / "oasst1_ready.jsonl.gz")
        by_id = {}
        with gzip.open(pf, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("lang") == "en" and not r.get("deleted"):
                    by_id[r["message_id"]] = r
        n_oa = 0
        for r in by_id.values():
            if r["role"] != "assistant":
                continue
            if r.get("rank") not in (0, None):
                continue
            parent = by_id.get(r.get("parent_id"))
            if not parent or parent["role"] != "prompter":
                continue
            grand_u = ""
            gp = by_id.get(parent.get("parent_id"))
            if gp and gp["role"] == "assistant":
                ggp = by_id.get(gp.get("parent_id"))
                if ggp and ggp["role"] == "prompter":
                    grand_u = ggp["text"]
            before = len(all_pairs)
            add_pair(grand_u, parent["text"], r["text"], "oasst1")
            if len(all_pairs) > before:
                n_oa += 1
        print(f"After OpenAssistant/oasst1: +{n_oa:,} pairs -> {len(all_pairs):,} total")
    except Exception as e:
        print(f"WARN oasst1 skipped: {e}")

    # Source 3: databricks/databricks-dolly-15k (CC-BY-SA-3.0, crisp human Q&A & chat)
    try:
        pf = fetch_file("https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl", DATA / "dolly15k.jsonl")
        n_dl = 0
        with pf.open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if (r.get("context") or "").strip():
                    continue
                before = len(all_pairs)
                add_pair("", r["instruction"], r["response"], "dolly15k")
                if len(all_pairs) > before:
                    n_dl += 1
        print(f"After databricks-dolly-15k: +{n_dl:,} pairs -> {len(all_pairs):,} total")
    except Exception as e:
        print(f"WARN dolly15k skipped: {e}")

    # Source 4: Stanford Alpaca (CC-BY-4.0, concise Q&A / assistant replies, no-input slice)
    try:
        pf = fetch_file("https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json", DATA / "alpaca_data.json")
        rows = json.loads(pf.read_text("utf-8"))
        n_al = 0
        for r in rows:
            if (r.get("input") or "").strip():
                continue
            before = len(all_pairs)
            add_pair("", r["instruction"], r["output"], "alpaca")
            if len(all_pairs) > before:
                n_al += 1
            if n_al >= 14000:
                break
        print(f"After tatsu-lab/alpaca: +{n_al:,} pairs -> {len(all_pairs):,} total")
    except Exception as e:
        print(f"WARN alpaca skipped: {e}")

    # Source 5: High-signal everyday casual English, greetings, slang, jokes & AGI Counts self-knowledge (MIT)
    casual_pairs = [
        ("hi", "Hey! How's your day going? What would you like to chat about?"),
        ("hello", "Hello! Good to see you. What's on your mind today?"),
        ("hey there", "Hey there! How are things going with you today?"),
        ("good morning", "Good morning! Hope you're having a great start to the day. Anything fun planned?"),
        ("good evening", "Good evening! How did your day go?"),
        ("how are you", "I'm doing great, thanks for asking! Just running purely on counts with zero neural network weights. How are you doing?"),
        ("how are you doing today", "Doing really well! Ready to chat whenever you are. How's your day treating you?"),
        ("what are you doing", "Not much — just hanging out here in your browser, counting token patterns and waiting to chat! What are you up to?"),
        ("what are you up to", "Just sitting right here ready to talk, zero GPU and zero matrix multiplications needed. What are you working on?"),
        ("what are you doing right now", "Right now I'm running locally on your machine using pure statistical counts to chat with you! What are you doing?"),
        ("whats up", "Not much, just ready to chat! What's new with you today?"),
        ("who are you", "I'm ScAGI Counts-Chat — a pure zero-matmul chatbot built completely from frequency counts, cross-turn PPMI, and BM25 conditional n-grams, with no neural network at all."),
        ("what are you", "I am AGI Counts-Chat (SGC4), a 100% counting-based conversational model. I predict every token from hash-table suffix counts, cross-turn co-occurrence counts, and sparse count-indexed dialogue continuations — zero neural weights and zero matmuls!"),
        ("how do you work", "I combine three pure counting signals at every token: global order 1-to-10 suffix counts for grammar, cross-turn word and character 3-gram PPMI counts for topic alignment, and BM25 count-retrieved conditional n-gram synthesis over real conversations — zero neural network matmuls."),
        ("do you use a neural network", "Nope! Zero neural network layers, zero backpropagation, zero floating-point matrix multiplications, and zero GPU. Every single prediction comes from pure statistical counts."),
        ("how does agi counts work without a neural network", "Instead of multiplying matrices, AGI Counts builds hash tables of exact suffix counts (orders 1-10), cross-turn word/character-trigram PPMI counts, and sparse BM25 inverted count lists so matching replies vote token-by-token on the next word."),
        ("are you running offline", "Yes! Everything runs 100% client-side offline right in your browser (or locally via Python, C11, or Pure Rattle) — nothing you type is sent to an external API."),
        ("can you run on an esp32", "Yes! Our compact ESP32 checkpoint fits comfortably inside a stock 4 MiB ESP32 Flash chip with under 64 KiB of SRAM and zero matrix multiplications."),
        ("thanks", "You're welcome! Let me know if there's anything else you want to talk about."),
        ("thank you", "Happy to help! Anything else on your mind?"),
        ("bye", "See you later! Have a great rest of your day."),
        ("goodbye", "Goodbye! Take care and come back to chat anytime."),
        ("merry christmas", "Merry Christmas! Hope you're having a cozy, relaxing day with good food and great company."),
        ("tell me a joke", "Why do programmers prefer dark mode? Because light attracts bugs!"),
        ("tell me another joke", "Why did the database administrator leave his wife? She had one-to-many relationships!"),
        ("i am bored what should i do", "You could try cooking something new, going for a short walk, picking up a creative project, watching a documentary, or tinkering with a small coding experiment. What kind of mood are you in?"),
        ("what should i eat for dinner", "How about something quick and comforting like stir-fry with veggies, garlic pasta, a loaded jacket potato, or homemade tacos? Do you feel like cooking or keeping it super easy?"),
        ("what is a good movie to watch", "Depends on the vibe! For sci-fi, Interstellar or Arrival are great; for comedy, Hot Fuzz or Superbad; for a cozy classic, The Grand Budapest Hotel. What genre are you in the mood for?"),
        ("why is the sky blue", "Sunlight contains all colors, and molecules in Earth's atmosphere scatter shorter blue wavelengths much more strongly than red ones — that's Rayleigh scattering, which fills the sky with blue light."),
        ("how does an esp32 work", "An ESP32 is a tiny dual-core 240 MHz microcontroller with built-in Wi-Fi, Bluetooth, ~328 KiB usable DRAM, and usually 4 MiB of SPI Flash memory — great for IoT sensors, displays, and ultra-compact offline models."),
        ("what is python", "Python is a clean, readable programming language loved for scripting, web backends, automation, and AI research because you can prototype ideas quickly."),
        ("haha", "Glad that got a laugh! What else is on your mind?"),
        ("nice", "Right? Pretty neat what pure counting can pull off without a single matrix multiplication!"),
        ("cool", "Glad you like it! Feel free to test me with casual questions, follow-ups, or typos."),
        ("ok", "Sounds good! Let me know what you'd like to talk about next."),
    ]
    for u, a in casual_pairs:
        add_pair("", u, a, "scagi_core")

    print(f"FINAL CLEAN TRAIN PAIRS: {len(all_pairs):,}")
    by_src = {}
    for p in all_pairs:
        by_src[p["source"]] = by_src.get(p["source"], 0) + 1
    print("By source:", by_src)

    (DATA / "train_pairs.json").write_text(json.dumps(all_pairs), encoding="utf-8")
    (DATA / "val_convs.json").write_text(json.dumps(val_convs), encoding="utf-8")
    (DATA / "test_convs.json").write_text(json.dumps(test_convs), encoding="utf-8")
    print("Saved train_pairs.json, val_convs.json, test_convs.json!")


if __name__ == "__main__":
    main()
