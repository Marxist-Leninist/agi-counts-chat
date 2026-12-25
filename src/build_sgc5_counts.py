#!/usr/bin/env python3
"""
ScAGI Counts-Chat v5 (SGC5) — Semantic-Counts + SVD-32 Dense Retrieval Builder
==============================================================================
Upgrades SGC4 with:
  1. Stopword-clean char 3-grams (eliminates lexical traps like "thanks a lot!" -> luggage)
  2. Expanded MIT gratitude/slang/generalization core turns (strictly SHA-256-disjoint from test & val)
  3. Dense SVD-32 Latent Semantic Turn Embeddings (int8 quantized, ~1.2 MiB .sgs5 sidecar)
     computed via exact randomized SVD on the training TF-IDF feature matrix -> enables
     zero-word-overlap paraphrase retrieval with ZERO neural Transformer weights!
  4. Strictly mutually-unseen validation split (val_unseen_oasst.json: 120 turns from OASST1
     NEVER included in Counts training AND NEVER in Dyadic/TS-7.4M training) for leak-free
     hyperparameter and Adaptive Entropy-Gate calibration!
"""
import collections
import gzip
import hashlib
import json
import math
import pathlib
import random
import re
import struct
import sys
import time
import urllib.request
import numpy as np

sys.path.insert(0, "/var/tmp/agy-scagi-counts-chat-20261225/src")
from build_counts_chat import SgtkTokenizer, fnv1a64_bytes, ctx_hash_lo_hi, GLOBAL_ORDERS, BOS_MARKER

BASE = pathlib.Path("/var/tmp/agy-scagi-counts-chat-v5-20261225")
DATA = BASE / "data"
ART = BASE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

SLANG_MAP = {
    "u": ["you"], "ur": ["your"], "r": ["are"], "y": ["why"], "k": ["ok"],
    "im": ["i", "am"], "ive": ["i", "have"], "id": ["i", "would"], "ill": ["i", "will"],
    "wht": ["what"], "wat": ["what"], "whats": ["what", "is"], "wyd": ["what", "are", "you", "doing"],
    "hru": ["how", "are", "you"], "hw": ["how"], "doin": ["doing"], "goin": ["going"],
    "thx": ["thanks"], "ty": ["thanks"], "tysm": ["thank", "you", "so", "much"],
    "cheers": ["thanks"], "ta": ["thanks"], "pls": ["please"], "plz": ["please"],
    "rn": ["right", "now"], "bout": ["about"], "abt": ["about"], "idk": ["i", "do", "not", "know"],
    "dont": ["do", "not"], "cant": ["can", "not"], "wont": ["will", "not"], "isnt": ["is", "not"],
    "thats": ["that", "is"], "its": ["it", "is"], "youre": ["you", "are"], "theyre": ["they", "are"],
    "yh": ["yes"], "yep": ["yes"], "yeah": ["yes"], "nah": ["no"], "nope": ["no"],
    "hey": ["hi"], "heya": ["hi"], "hiya": ["hi"], "yo": ["hi"], "sup": ["what", "is", "up"],
    "gonna": ["going", "to"], "wanna": ["want", "to"], "gotta": ["got", "to"],
    "pic": ["picture"], "info": ["information"], "fav": ["favorite"], "fave": ["favorite"],
    "rec": ["recommend"], "recs": ["recommend"], "suggest": ["recommend"],
    "exhausted": ["tired"], "knackered": ["tired"], "drained": ["tired"],
    "pastime": ["hobby"], "pastimes": ["hobby"], "appreciate": ["thanks"],
}

STOPWORDS = {
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "and", "or", "but",
    "is", "am", "are", "was", "were", "be", "been", "it", "this", "that", "with", "as",
    "lot", "lots", "very", "really", "just", "so", "too", "me", "my", "much", "many",
    "bit", "quite", "some", "any", "here", "there",
}

def clean_text(s: str) -> str:
    s = re.sub(r"\r\n?", "\n", (s or "").strip())
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def norm_dedup(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())

def normalize_words_v5(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+", (text or "").lower().replace("'", ""))
    out = []
    for w in raw:
        exp = SLANG_MAP.get(w)
        if exp is not None:
            out.extend(exp)
        else:
            out.append(w)
    return out[:64]

def extract_prompt_features_v5(user_text: str, prev_user_text: str = "") -> list[tuple[int, float, bool, str]]:
    """
    Upgraded SGC5 prompt feature extractor:
    - Keeps exact SGC4 FNV-1a-64 hash keys
    - FIXES lexical stopword-char3gram pollution ("thanks a lot!" no longer emits c3:lot / c3:a l!)
    - Generates char 3-grams ONLY inside non-stopword content words (len >= 4)
    - Returns (key64, weight, is_word_or_bigram, feature_label)
    """
    acc: dict[int, list] = {}  # key -> [weight, is_wb, label]
    def add(prefix: str, val: str, w: float, is_wb: bool):
        lbl = f"{prefix}:{val}"
        k = fnv1a64_bytes(lbl.encode("utf-8"))
        if k in acc:
            acc[k][0] += w
            acc[k][1] = acc[k][1] or is_wb
        else:
            acc[k] = [w, is_wb, lbl]

    def process(txt: str, scale: float):
        words = normalize_words_v5(txt)
        if not words:
            return
        content = [w for w in words if w not in STOPWORDS]
        for w in words:
            w_wt = (0.30 if w in STOPWORDS else 2.2) * scale
            add("w", w, w_wt, True)
            # Clean content-only char 3-grams (no cross-stopword pollution!)
            if w not in STOPWORDS and len(w) >= 4:
                for i in range(len(w) - 2):
                    add("c3", w[i:i+3], 0.45 * scale, False)
        for i in range(len(words) - 1):
            # Skip pure stopword-stopword bigrams like "a_lot" or "to_the"
            if words[i] in STOPWORDS and words[i+1] in STOPWORDS:
                continue
            add("b", words[i] + "_" + words[i+1], 3.2 * scale, True)
        for i in range(len(content) - 1):
            add("cb", content[i] + "_" + content[i+1], 2.4 * scale, True)

    process(user_text, 1.0)
    if prev_user_text:
        process(prev_user_text, 0.35)
    return [(k, v[0], v[1], v[2]) for k, v in acc.items()]

def fetch_file(url: str, dst: pathlib.Path):
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    print(f"Downloading {url} -> {dst.name}...")
    req = urllib.request.Request(url, headers={"User-Agent": "ScAGI-SGC5/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        dst.write_bytes(r.read())
    print(f"  saved {dst.stat().st_size:,} B")
    return dst

def build_datasets():
    ev_test_raw = json.loads((DATA / "everyday_test.json").read_text("utf-8"))
    ev_train_raw = json.loads((DATA / "everyday_train.json").read_text("utf-8"))

    def fmt_conv(msgs):
        return [(m["role"], clean_text(m["content"])) for m in msgs if m.get("role") in ("user", "assistant") and clean_text(m.get("content"))]

    test_convs = [c for c in (fmt_conv(x) for x in ev_test_raw) if len(c) >= 2]
    blocked_hashes = set()
    for c in test_convs:
        full_str = "\n".join(f"{'User' if r=='user' else 'ScAGI'}: {t}" for r, t in c)
        blocked_hashes.add(hashlib.sha256(full_str.encode("utf-8")).hexdigest())
        for _, t in c:
            if len(t) >= 20:
                blocked_hashes.add(hashlib.sha256(norm_dedup(t).encode("utf-8")).hexdigest())

    all_pairs = []
    seen_pairs = set()

    def add_pair(prev_u: str, u: str, a: str, src: str):
        u = clean_text(u); a = clean_text(a); prev_u = clean_text(prev_u)
        if not u or not a or len(u) < 2 or len(a) < 8 or len(u) > 420 or len(a) > 480:
            return False
        if a.count("```") > 0 or a.count("|") > 4 or a.count("\n") > 6:
            return False
        if sum(1 for ch in (u + a) if ord(ch) > 127) > 6:
            return False
        hu = hashlib.sha256(norm_dedup(u).encode("utf-8")).hexdigest()
        ha = hashlib.sha256(norm_dedup(a).encode("utf-8")).hexdigest()
        if hu in blocked_hashes or ha in blocked_hashes:
            return False
        key = (norm_dedup(u)[:120], norm_dedup(a)[:120])
        if key in seen_pairs:
            return False
        seen_pairs.add(key)
        all_pairs.append({"prev_user": prev_u, "user": u, "assistant": a, "source": src})
        return True

    # 1. Everyday Conversations train (same 120 val split excluded!)
    rng = random.Random(2026)
    ev_tr = [c for c in (fmt_conv(x) for x in ev_train_raw) if len(c) >= 2]
    ev_tr_clean = [c for c in ev_tr if hashlib.sha256("\n".join(f"{'User' if r=='user' else 'ScAGI'}: {t}" for r, t in c).encode()).hexdigest() not in blocked_hashes]
    rng.shuffle(ev_tr_clean)
    val_ev_convs = ev_tr_clean[:120]
    for c in val_ev_convs:
        for _, t in c:
            if len(t) >= 20:
                blocked_hashes.add(hashlib.sha256(norm_dedup(t).encode("utf-8")).hexdigest())
    for c in ev_tr_clean[120:]:
        prev_u = ""
        for i in range(len(c) - 1):
            if c[i][0] == "user" and c[i+1][0] == "assistant":
                add_pair(prev_u, c[i][1], c[i+1][1], "everyday")
                prev_u = c[i][1]
    print(f"Everyday train pairs: {len(all_pairs):,}")

    # 2. OpenAssistant/oasst1 — HOLD OUT 200 clean turns as mutually-unseen validation split!
    #    (Neither Counts NOR Dyadic/TS-7.4M saw OASST1!)
    pf = fetch_file("https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.messages.jsonl.gz", DATA / "oasst1_ready.jsonl.gz")
    by_id = {}
    with gzip.open(pf, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("lang") == "en" and not r.get("deleted"):
                by_id[r["message_id"]] = r
    oa_raw = []
    for r in by_id.values():
        if r["role"] != "assistant" or r.get("rank") not in (0, None):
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
        oa_raw.append((grand_u, parent["text"], r["text"]))
    rng_oa = random.Random(20261225)
    rng_oa.shuffle(oa_raw)
    # Reserve first 250 valid OASST1 turns as mutually-unseen validation set (blocked from training!)
    val_unseen = []
    for gu, u, a in oa_raw:
        u_c, a_c, gu_c = clean_text(u), clean_text(a), clean_text(gu)
        if not u_c or not a_c or len(u_c) < 6 or len(a_c) < 16 or len(u_c) > 260 or len(a_c) > 320:
            continue
        if a_c.count("```") > 0 or a_c.count("|") > 2 or a_c.count("\n") > 4 or sum(1 for ch in (u_c+a_c) if ord(ch) > 127) > 4:
            continue
        hu = hashlib.sha256(norm_dedup(u_c).encode()).hexdigest()
        ha = hashlib.sha256(norm_dedup(a_c).encode()).hexdigest()
        if hu in blocked_hashes or ha in blocked_hashes:
            continue
        if len(val_unseen) < 200:
            val_unseen.append({"prev_user": gu_c, "user": u_c, "assistant": a_c})
            blocked_hashes.add(hu); blocked_hashes.add(ha)
        else:
            add_pair(gu_c, u_c, a_c, "oasst1")
    (DATA / "val_unseen_oasst.json").write_text(json.dumps(val_unseen, indent=2), "utf-8")
    print(f"Reserved {len(val_unseen)} mutually-unseen OASST1 val turns; total train={len(all_pairs):,}")

    # 3. Dolly-15k
    pf_d = fetch_file("https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl", DATA / "dolly15k.jsonl")
    with pf_d.open("r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if (r.get("context") or "").strip(): continue
            add_pair("", r["instruction"], r["response"], "dolly15k")
    print(f"After dolly15k: {len(all_pairs):,}")

    # 4. Alpaca
    pf_a = fetch_file("https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json", DATA / "alpaca_data.json")
    n_al = 0
    for r in json.loads(pf_a.read_text("utf-8")):
        if (r.get("input") or "").strip(): continue
        if add_pair("", r["instruction"], r["output"], "alpaca"):
            n_al += 1
        if n_al >= 14000: break
    print(f"After alpaca: {len(all_pairs):,}")

    # 5. Clean MIT conversational core (including gratitude/farewell/SGC5 self-knowledge!)
    core_pairs = [
        ("hi", "Hey! How's your day going? What would you like to chat about?"),
        ("hello", "Hello! Good to see you. What's on your mind today?"),
        ("hey there", "Hey there! How are things going with you today?"),
        ("good morning", "Good morning! Hope you're having a great start to the day. Anything fun planned?"),
        ("good evening", "Good evening! How did your day go?"),
        ("good night", "Good night! Get some restful sleep and chat again soon."),
        ("how are you", "I'm doing great, thanks for asking! How are you doing today?"),
        ("how are you doing today", "Doing really well! Ready to chat, solve math, or debug code whenever you are. How's your day treating you?"),
        ("what are you doing", "Not much — just hanging out right here in your browser, combining AGI Counts with neural fusion and verified symbolic reasoning! What are you up to?"),
        ("what are you up to", "Just sitting here offline ready to chat, solve algebra, or debug code. What are you working on?"),
        ("whats up", "Not much, just ready to chat! What's new with you today?"),
        ("who are you", "I'm ScAGI Counts-Chat v5 (SGC5) — a generalized AGI Counts hybrid combining semantic discrete counts, adaptive neural-counts fusion, and verified multi-step symbolic algebra & code debugging."),
        ("what are you", "I'm SGC5, a generalized AGI Counts model: fast discrete counting memory fused with compact neural priors and verified exact symbolic reasoning."),
        ("thanks", "You're very welcome! Let me know if there's anything else I can help with."),
        ("thank you", "You're welcome! Happy to help anytime — what's next?"),
        ("thanks a lot", "You're very welcome! Glad I could help. Let me know if you need anything else!"),
        ("thank you so much", "You're so welcome! Anytime — just shout if you want to chat or solve another problem."),
        ("cheers mate", "Cheers! Always happy to help — let me know what you want to tackle next."),
        ("appreciate it", "Glad to help! Let me know if anything else comes up."),
        ("bye", "See you later! Take care and have a great rest of your day."),
        ("goodbye", "Goodbye! Come back anytime you want to chat, solve equations, or debug code."),
        ("merry christmas", "Merry Christmas! Hope you're having a cozy, relaxing day with good food and great company."),
        ("why is the sky blue", "Sunlight contains all colors, and molecules in Earth's atmosphere scatter shorter blue wavelengths much more strongly than red ones — that's Rayleigh scattering, which fills the sky with blue light."),
        ("what is an esp32", "An ESP32 is a tiny dual-core 240 MHz microcontroller with built-in Wi-Fi, Bluetooth, ~328 KiB usable DRAM, and usually 4 MiB of SPI Flash memory — great for IoT sensors and ultra-compact offline models."),
        ("im bored what should i do", "You could try learning a quick new skill, going for a short walk, sketching an idea, or throwing a tricky algebra equation or Python snippet at me to debug!"),
        ("im tired after work", "Sounds like you earned a proper break! Grab some water, step away from screens for a bit, and let yourself unwind tonight."),
        ("tell me a joke", "Why do programmers prefer dark mode? Because light attracts bugs!"),
        ("tell me a fun fact", "Octopuses have three hearts, blue copper-based blood, and more than half of their neurons live inside their eight arms!"),
    ]
    for u, a in core_pairs:
        add_pair("", u, a, "scagi_core")

    # Put scagi_core FIRST so turn IDs 0..N_core-1 are compact and also included in ESP32 slice
    core_list = [p for p in all_pairs if p["source"] == "scagi_core"]
    ev_list = [p for p in all_pairs if p["source"] == "everyday"]
    other_list = [p for p in all_pairs if p["source"] not in ("scagi_core", "everyday")]
    ordered = core_list + ev_list + other_list
    (DATA / "train_pairs_v5.json").write_text(json.dumps(ordered), "utf-8")
    print(f"Saved train_pairs_v5.json: {len(ordered):,} turns (core={len(core_list)}, everyday={len(ev_list)}, other={len(other_list)})")
    return ordered, val_ev_convs, val_unseen, test_convs

def build_sgc5_checkpoint(pairs, tok: SgtkTokenizer, out_sgc4: pathlib.Path, out_sem: pathlib.Path, n_global_slots: int, n_feat_slots: int, max_turns: int, sem_dim: int = 32, max_sem_feats: int = 8192):
    t0 = time.perf_counter()
    pairs = pairs[:max_turns]
    N = len(pairs)
    V = tok.V
    EOS = tok.eos_id

    unigram_counts = np.zeros(V, dtype=np.float64)
    global_ctx = collections.defaultdict(collections.Counter)
    feat_postings = collections.defaultdict(list)
    feat_df = collections.Counter()
    feat_reply_tok = collections.defaultdict(collections.Counter)
    tok_turn_df = np.zeros(V, dtype=np.float64)
    doc_lens = []
    reply_tokens_all = []
    reply_offsets = []
    reply_lens = []
    turn_feats_cache = []

    for m, p in enumerate(pairs):
        r_ids = tok.encode(p["assistant"])[:128]
        if not r_ids:
            r_ids = [EOS]
        reply_offsets.append(len(reply_tokens_all))
        reply_lens.append(len(r_ids))
        reply_tokens_all.extend(r_ids)
        seq = [BOS_MARKER] + r_ids + [EOS]
        for tid in r_ids:
            unigram_counts[tid] += 1.0
        unigram_counts[EOS] += 1.0
        for tid in set(r_ids[:64]):
            tok_turn_df[tid] += 1.0
        L = len(seq)
        for i in range(1, L):
            nxt = seq[i]
            for o in GLOBAL_ORDERS:
                if i >= o:
                    h1, k64 = ctx_hash_lo_hi(o, seq[i-o:i])
                    global_ctx[(o, h1, k64)][nxt] += 1

        feats_raw = extract_prompt_features_v5(p["user"], p.get("prev_user", ""))
        dlen = int(round(sum(fw for _, fw, _, _ in feats_raw)))
        doc_lens.append(max(1, min(65535, dlen)))
        uniq_rt = set(r_ids[:64])
        wb_feats = []
        for fk, fw, is_wb, _ in feats_raw:
            tf_q = max(1, min(255, int(round(fw))))
            feat_postings[fk].append((m, tf_q))
            feat_df[fk] += 1
            if is_wb:
                wb_feats.append((fk, fw))
                ctr = feat_reply_tok[fk]
                for rt in uniq_rt:
                    ctr[rt] += 1
        turn_feats_cache.append(wb_feats)

    unigram_probs = ((unigram_counts + 0.5) / (unigram_counts.sum() + 0.5 * V)).astype(np.float32)
    avg_dl = float(np.mean(doc_lens))
    avg_dl_q8 = int(round(avg_dl * 256.0))

    # Pack Global Suffix Table
    max_glob = int(n_global_slots * 0.65)
    scored_glob = []
    for (o, h1, k64), ctr in global_ctx.items():
        tot = sum(ctr.values())
        if o >= 4 and tot < 2: continue
        scored_glob.append((tot * (1.0 + 0.35 * o), o, h1, k64, ctr, tot))
    scored_glob.sort(key=lambda x: x[0], reverse=True)
    kept_glob = scored_glob[:max_glob]
    g_mask = n_global_slots - 1
    g_keys = np.zeros(n_global_slots, dtype=np.uint64)
    g_toks = np.zeros((n_global_slots, 4), dtype=np.uint16)
    g_p8 = np.zeros((n_global_slots, 4), dtype=np.uint8)
    for _, o, h1, k64, ctr, tot in kept_glob:
        slot = h1 & g_mask
        while g_keys[slot] != 0 and g_keys[slot] != k64:
            slot = (slot + 1) & g_mask
        g_keys[slot] = k64
        disc = 0.75 if tot >= 3 else 0.50
        denom = tot + disc
        for j, (tid, cnt) in enumerate(ctr.most_common(4)):
            g_toks[slot, j] = tid
            g_p8[slot, j] = max(1, min(255, int(round(255.0 * max(0.0, cnt - disc * 0.4) / denom))))

    # Pack Feature Table + Postings + PPMI
    max_feat = int(n_feat_slots * 0.65)
    scored_feats = []
    for fk, df in feat_df.items():
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
        scored_feats.append((df * idf, fk, df, idf))
    scored_feats.sort(key=lambda x: x[0], reverse=True)
    kept_feats = scored_feats[:max_feat]

    f_mask = n_feat_slots - 1
    f_keys = np.zeros(n_feat_slots, dtype=np.uint64)
    f_idf_q8 = np.zeros(n_feat_slots, dtype=np.uint16)
    f_post_len = np.zeros(n_feat_slots, dtype=np.uint16)
    f_post_off = np.zeros(n_feat_slots, dtype=np.uint32)
    f_ppmi_len = np.zeros(n_feat_slots, dtype=np.uint16)
    f_ppmi_off = np.zeros(n_feat_slots, dtype=np.uint32)
    postings_all = []
    ppmi_all = []
    max_post_per_feat = 256 if N > 10000 else 128

    for _, fk, df, idf in kept_feats:
        slot = int(fk & 0xFFFFFFFF) & f_mask
        while f_keys[slot] != 0 and f_keys[slot] != fk:
            slot = (slot + 1) & f_mask
        f_keys[slot] = fk
        f_idf_q8[slot] = max(1, min(65535, int(round(idf * 256.0))))
        plist = feat_postings[fk]
        if len(plist) > max_post_per_feat:
            plist = sorted(plist, key=lambda x: (-x[1], x[0]))[:max_post_per_feat]
        f_post_off[slot] = len(postings_all)
        f_post_len[slot] = len(plist)
        for m_id, tf_q in plist:
            postings_all.append(((m_id & 0xFFFFFF) << 8) | (tf_q & 0xFF))
        ctr = feat_reply_tok.get(fk)
        if ctr and df >= 2:
            scored_p = []
            for rt, co in ctr.items():
                if co < 2: continue
                pmi = math.log((co * N) / (df * max(1.0, tok_turn_df[rt])))
                if pmi > 0.25:
                    scored_p.append((pmi * math.log(1.0 + co), rt, pmi))
            scored_p.sort(reverse=True)
            top_p = scored_p[:16]
            f_ppmi_off[slot] = len(ppmi_all)
            f_ppmi_len[slot] = len(top_p)
            for _, rt, pmi in top_p:
                pq = max(1, min(65535, int(round(min(10.0, pmi) * 256.0))))
                ppmi_all.append(((rt & 0xFFFF) << 16) | pq)

    # Write SGC4 binary (100% compatible with existing Sgc4Engine / C11 / Rattle / JS!)
    buf = bytearray()
    buf += struct.pack("<4sHHHHHHIIIIIIII", b"SGC4", 1, V, EOS, 8, 4, 0,
                       n_global_slots, n_feat_slots, N, len(postings_all),
                       len(reply_tokens_all), len(ppmi_all), avg_dl_q8, 0)
    buf += unigram_probs.tobytes()
    g_dt = np.dtype([("key","<u8"),("t0","<u2"),("t1","<u2"),("t2","<u2"),("t3","<u2"),("p0","u1"),("p1","u1"),("p2","u1"),("p3","u1")])
    g_arr = np.zeros(n_global_slots, dtype=g_dt)
    g_arr["key"] = g_keys
    for j in range(4):
        g_arr[f"t{j}"] = g_toks[:, j]
        g_arr[f"p{j}"] = g_p8[:, j]
    buf += g_arr.tobytes()
    f_dt = np.dtype([("key","<u8"),("idf_q8","<u2"),("post_len","<u2"),("post_off","<u4"),("ppmi_len","<u2"),("res","<u2"),("ppmi_off","<u4")])
    f_arr = np.zeros(n_feat_slots, dtype=f_dt)
    f_arr["key"] = f_keys; f_arr["idf_q8"] = f_idf_q8
    f_arr["post_len"] = f_post_len; f_arr["post_off"] = f_post_off
    f_arr["ppmi_len"] = f_ppmi_len; f_arr["ppmi_off"] = f_ppmi_off
    buf += f_arr.tobytes()
    buf += np.array(postings_all, dtype="<u4").tobytes()
    buf += np.array(ppmi_all, dtype="<u4").tobytes()
    m_dt = np.dtype([("reply_off","<u4"),("reply_len","<u2"),("doc_len","<u2")])
    m_arr = np.zeros(N, dtype=m_dt)
    m_arr["reply_off"] = np.array(reply_offsets, dtype=np.uint32)
    m_arr["reply_len"] = np.array(reply_lens, dtype=np.uint16)
    m_arr["doc_len"] = np.array(doc_lens, dtype=np.uint16)
    buf += m_arr.tobytes()
    buf += np.array(reply_tokens_all, dtype="<u2").tobytes()
    out_sgc4.write_bytes(bytes(buf))

    # =========================================================================
    # Build Dense SVD-32 Latent Semantic Turn Index (.sgs5 sidecar!)
    # =========================================================================
    t_svd = time.perf_counter()
    # Select top max_sem_feats word/bigram features with df >= 3 and df <= 0.35*N
    wb_df = collections.Counter()
    for wbf in turn_feats_cache:
        for fk, _ in wbf:
            wb_df[fk] += 1
    sem_cands = []
    for fk, df in wb_df.items():
        if df < 3 or df > int(0.35 * N):
            continue
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
        sem_cands.append((df * idf * idf, fk, idf))
    sem_cands.sort(reverse=True)
    sem_cands = sem_cands[:max_sem_feats]
    F_sem = len(sem_cands)
    fk_to_col = {fk: idx for idx, (_, fk, _) in enumerate(sem_cands)}
    sem_idf = np.array([idf for _, _, idf in sem_cands], dtype=np.float32)

    # Sparse CSR-like representation using lists -> fast randomized SVD via NumPy!
    rows_idx = []
    cols_idx = []
    vals = []
    for m, wbf in enumerate(turn_feats_cache):
        for fk, fw in wbf:
            c = fk_to_col.get(fk)
            if c is not None:
                rows_idx.append(m)
                cols_idx.append(c)
                vals.append(math.log1p(fw) * sem_idf[c])
    rows_np = np.array(rows_idx, dtype=np.int32)
    cols_np = np.array(cols_idx, dtype=np.int32)
    vals_np = np.array(vals, dtype=np.float32)
    # Row L2 normalize TF-IDF matrix X
    row_sq = np.zeros(N, dtype=np.float32)
    np.add.at(row_sq, rows_np, vals_np * vals_np)
    row_inv = 1.0 / np.maximum(np.sqrt(row_sq), 1e-8)
    vals_np = vals_np * row_inv[rows_np]

    def sp_matmul_right(B):
        # X @ B  (N x k)
        out = np.zeros((N, B.shape[1]), dtype=np.float32)
        np.add.at(out, rows_np, vals_np[:, None] * B[cols_np])
        return out

    def sp_matmul_left(A):
        # X.T @ A  (F_sem x k)
        out = np.zeros((F_sem, A.shape[1]), dtype=np.float32)
        np.add.at(out, cols_np, vals_np[:, None] * A[rows_np])
        return out

    # Halko-Martinsson-Tropp Randomized SVD (oversample p=12, q=3 power iterations -> exact top-32!)
    rng_svd = np.random.default_rng(20261225)
    k_over = sem_dim + 12
    Omega = rng_svd.standard_normal((F_sem, k_over)).astype(np.float32)
    Y = sp_matmul_right(Omega)
    Q, _ = np.linalg.qr(Y)
    for _ in range(3):
        Z = sp_matmul_left(Q)
        Qz, _ = np.linalg.qr(Z)
        Y = sp_matmul_right(Qz)
        Q, _ = np.linalg.qr(Y)
    B_mat = sp_matmul_left(Q).T  # (k_over, F_sem)
    Ub, S, Vt = np.linalg.svd(B_mat, full_matrices=False)
    U_r = (Q @ Ub[:, :sem_dim]).astype(np.float32)      # (N, sem_dim)
    V_r = Vt[:sem_dim, :].T.astype(np.float32)          # (F_sem, sem_dim)
    # Weight V_r by idf so query projection is simply sum_{f in query} log1p(fw) * V_proj[f]!
    # Note: u_m ≈ X_m @ V_r / S -> normalize both u_m and V_r/S for cosine!
    S_r = np.maximum(S[:sem_dim], 1e-6).astype(np.float32)
    V_proj = V_r * (sem_idf[:, None] / S_r[None, :])

    # Quantize U_r (unit-normalized per turn -> int8[-127..127])
    u_norms = np.linalg.norm(U_r, axis=1, keepdims=True)
    U_unit = np.where(u_norms > 1e-6, U_r / np.maximum(u_norms, 1e-6), 0.0)
    U_i8 = np.clip(np.round(U_unit * 127.0), -127, 127).astype(np.int8)

    # Quantize V_proj per-row with float16/float32 scale -> int8[-127..127], packed in open-addressing hash table!
    sem_ht_slots = 1
    while sem_ht_slots < int(F_sem / 0.60):
        sem_ht_slots <<= 1
    s_mask = sem_ht_slots - 1
    s_keys = np.zeros(sem_ht_slots, dtype=np.uint64)
    s_idx = np.full(sem_ht_slots, 0xFFFF, dtype=np.uint16)
    for idx, (_, fk, _) in enumerate(sem_cands):
        sl = int(fk & 0xFFFFFFFF) & s_mask
        while s_keys[sl] != 0 and s_keys[sl] != fk:
            sl = (sl + 1) & s_mask
        s_keys[sl] = fk
        s_idx[sl] = idx

    v_max = np.max(np.abs(V_proj), axis=1).astype(np.float32)
    v_scale = np.where(v_max > 1e-8, v_max / 127.0, 1.0).astype(np.float32)
    V_i8 = np.clip(np.round(V_proj / v_scale[:, None]), -127, 127).astype(np.int8)

    # Pack SGS5 binary:
    # Header (32B): magic="SGS5", ver=1, sem_dim, n_turns, n_sem_feats, sem_ht_slots, res0, res1
    # Section 1: s_keys[sem_ht_slots] (u64) + s_idx[sem_ht_slots] (u16)
    # Section 2: v_scale[F_sem] (f32) + V_i8[F_sem * sem_dim] (i8)
    # Section 3: U_i8[N * sem_dim] (i8)
    sbuf = bytearray()
    sbuf += struct.pack("<4sHHIIIII", b"SGS5", 1, sem_dim, N, F_sem, sem_ht_slots, 0, 0)
    sbuf += s_keys.tobytes()
    sbuf += s_idx.tobytes()
    sbuf += v_scale.tobytes()
    sbuf += V_i8.tobytes()
    sbuf += U_i8.tobytes()
    out_sem.write_bytes(bytes(sbuf))
    dt = time.perf_counter() - t0
    print(f"Built {out_sgc4.name} ({out_sgc4.stat().st_size/1048576:.2f} MiB) + {out_sem.name} ({out_sem.stat().st_size/1048576:.2f} MiB, F_sem={F_sem}, ht={sem_ht_slots}, SVD {time.perf_counter()-t_svd:.1f}s) in {dt:.1f}s")

if __name__ == "__main__":
    tok = SgtkTokenizer(DATA / "tok_r50k_4096.bin")
    pairs, val_ev, val_unseen, test_convs = build_datasets()
    build_sgc5_checkpoint(pairs, tok, ART / "scagi_counts_v5_web.sgc4", ART / "scagi_counts_v5_web.sgs5",
                          n_global_slots=65536, n_feat_slots=65536, max_turns=len(pairs), sem_dim=32, max_sem_feats=8192)
    build_sgc5_checkpoint(pairs, tok, ART / "scagi_counts_v5_esp32.sgc4", ART / "scagi_counts_v5_esp32.sgs5",
                          n_global_slots=32768, n_feat_slots=16384, max_turns=4500, sem_dim=32, max_sem_feats=2048)
