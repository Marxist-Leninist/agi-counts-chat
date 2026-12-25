#!/usr/bin/env python3
"""
ScAGI-Counts-Chat (SGC4) — 100% Pure-Counting, Zero-Matmul Conversational Chatbot Builder & Benchmark
====================================================================================================
ZERO neural networks. ZERO matrix multiplications. ZERO backpropagation. ZERO GPU.
Every parameter in the exported .sgc4 binary is computed strictly from discrete counts:
  1. Unigram prior counts P_uni(y) over OpenAI GPT-2 r50k_base V=4096 (45.3 KiB SGTK)
  2. Global multi-order suffix counts (Orders 1, 2, 3, 4, 5, 6, 8) via dual-FNV-1a-64 open addressing
  3. Cross-turn prompt-feature -> reply-token Positive Pointwise Mutual Information (PPMI) from pure co-occurrence counts
  4. Sparse BM25 inverted count index (normalized words + bigrams + char 3-grams) -> Top-K dynamic conditional
     n-gram continuation counts P_cond(y_t | y_<t, Top-K(Q)) with multi-turn context decay & clean EOS prediction.

Builds BOTH:
  - artifacts/scagi_counts_chat_web.sgc4   (~9-12 MiB, all 30,167 turns, runs 100% offline in browser)
  - artifacts/scagi_counts_chat_esp32.sgc4 (~2.0-2.3 MiB, fits stock 4 MiB ESP32 Flash + <64 KiB DRAM!)
"""
import collections
import hashlib
import json
import math
import pathlib
import re
import struct
import time
import numpy as np

ROOT = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-chat")
DATA = ROOT / "data"
ART = ROOT / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. Exact Shared SGTK OpenAI r50k_base V=4096 Tokenizer
# ============================================================================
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
            if len(self._cache) < 200000:
                self._cache[ch] = t
            ids.extend(t)
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.id_to_bytes[i] for i in ids if 0 <= i < self.V and i != self.eos_id).decode("utf-8", errors="replace")


# ============================================================================
# 2. Exact Shared Deterministic Hash Functions & Prompt Feature Extractor
#    (100% identical logic in Python, Pure Rattle -O3, C11, and Browser JS!)
# ============================================================================
SLANG_MAP = {
    "u": ["you"], "ur": ["your"], "r": ["are"], "y": ["why"], "k": ["ok"],
    "im": ["i", "am"], "ive": ["i", "have"], "id": ["i", "would"], "ill": ["i", "will"],
    "wht": ["what"], "wat": ["what"], "whats": ["what", "is"], "wyd": ["what", "are", "you", "doing"],
    "hru": ["how", "are", "you"], "hw": ["how"], "doin": ["doing"], "goin": ["going"],
    "thx": ["thanks"], "ty": ["thanks"], "pls": ["please"], "plz": ["please"],
    "rn": ["right", "now"], "bout": ["about"], "abt": ["about"], "idk": ["i", "do", "not", "know"],
    "dont": ["do", "not"], "cant": ["can", "not"], "wont": ["will", "not"], "isnt": ["is", "not"],
    "thats": ["that", "is"], "its": ["it", "is"], "youre": ["you", "are"], "theyre": ["they", "are"],
    "yh": ["yes"], "yep": ["yes"], "yeah": ["yes"], "nah": ["no"], "nope": ["no"],
    "hey": ["hi"], "heya": ["hi"], "hiya": ["hi"], "yo": ["hi"], "sup": ["what", "is", "up"],
    "gonna": ["going", "to"], "wanna": ["want", "to"], "gotta": ["got", "to"],
    "pic": ["picture"], "info": ["information"], "fav": ["favorite"], "fave": ["favorite"],
    "rec": ["recommend"], "recs": ["recommend"], "suggest": ["recommend"],
}

STOPWORDS = {
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "and", "or", "but",
    "is", "am", "are", "was", "were", "be", "been", "it", "this", "that", "with", "as",
    "lot", "lots", "very", "really", "just", "so", "too", "me", "my",
}

def fnv1a64_bytes(data: bytes) -> int:
    """Dual 32-bit FNV/Murmur-style 64-bit non-zero hash — exact uint32 math portable to JS/C11/Rattle!"""
    h1 = 2166136261
    h2 = 33554467
    for b in data:
        h1 = ((h1 ^ b) * 16777619) & 0xFFFFFFFF
        h2 = ((h2 ^ (b + 17)) * 2246822519) & 0xFFFFFFFF
    key64 = (h2 << 32) | h1
    return 1 if key64 == 0 else key64


def ctx_hash_lo_hi(order: int, toks: list[int]) -> tuple[int, int]:
    h1 = 2166136261
    h2 = 33554467
    h1 = ((h1 ^ order) * 16777619) & 0xFFFFFFFF
    h2 = ((h2 ^ ((order * 131) & 0xFFFFFFFF)) * 2246822519) & 0xFFFFFFFF
    for t in toks:
        lo_b = t & 0xFF
        hi_b = (t >> 8) & 0xFF
        h1 = ((h1 ^ lo_b) * 16777619) & 0xFFFFFFFF
        h1 = ((h1 ^ hi_b) * 16777619) & 0xFFFFFFFF
        h2 = ((h2 ^ hi_b) * 2246822519) & 0xFFFFFFFF
        h2 = ((h2 ^ lo_b) * 2246822519) & 0xFFFFFFFF
    key64 = (h2 << 32) | h1
    if key64 == 0:
        key64 = 1
    return h1, key64


def normalize_words(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+", (text or "").lower().replace("'", ""))
    out = []
    for w in raw:
        exp = SLANG_MAP.get(w)
        if exp is not None:
            out.extend(exp)
        else:
            out.append(w)
    return out[:64]


def extract_prompt_features_typed(user_text: str, prev_user_text: str = "") -> list[tuple[int, float, bool]]:
    """Same exact features as extract_prompt_features, returning (key64, weight, is_word_or_bigram)."""
    feats: dict[int, list] = {}

    def _add_turn(txt: str, mult: float):
        words = normalize_words(txt)
        if not words:
            return
        for w in words:
            wgt = (1.0 if w in STOPWORDS else 3.0) * mult
            k = fnv1a64_bytes(("w:" + w).encode("ascii"))
            cur = feats.get(k)
            if cur is None: feats[k] = [wgt, True]
            else: cur[0] += wgt; cur[1] = True
            if len(w) >= 4 and w not in STOPWORDS:
                n_tri = min(len(w) - 2, 6)
                for i in range(n_tri):
                    kc = fnv1a64_bytes(("c:" + w[i:i + 3]).encode("ascii"))
                    curc = feats.get(kc)
                    if curc is None: feats[kc] = [0.8 * mult, False]
                    else: curc[0] += 0.8 * mult
        for i in range(len(words) - 1):
            kb = fnv1a64_bytes(("b:" + words[i] + "_" + words[i + 1]).encode("ascii"))
            curb = feats.get(kb)
            if curb is None: feats[kb] = [4.0 * mult, True]
            else: curb[0] += 4.0 * mult; curb[1] = True

    _add_turn(user_text, 1.0)
    if prev_user_text:
        _add_turn(prev_user_text, 0.35)
    return [(k, v[0], v[1]) for k, v in feats.items()]


def extract_prompt_features(user_text: str, prev_user_text: str = "") -> dict[int, float]:
    return {k: w for k, w, _ in extract_prompt_features_typed(user_text, prev_user_text)}


# ============================================================================
# 3. Pure-Count SGC4 Model Builder & Binary Exporter
# ============================================================================
GLOBAL_ORDERS = (1, 2, 3, 4, 5, 6, 8)
GLOBAL_ORDER_W = {8: 1.60, 6: 1.20, 5: 0.90, 4: 0.65, 3: 0.42, 2: 0.22, 1: 0.08}
COND_ORDER_W = {0: 0.06, 1: 0.45, 2: 2.20, 3: 7.50, 4: 18.0, 5: 36.0, 6: 65.0, 7: 110.0, 8: 180.0}
BOS_MARKER = 65535  # Virtual reply-start sentinel for exact t=0 conditional suffix match!


def build_and_export_sgc4(
    pairs: list[dict],
    tok: SgtkTokenizer,
    out_path: pathlib.Path,
    n_global_slots: int,
    n_feat_slots: int,
    max_post_per_feat: int,
    max_ppmi_per_feat: int,
    label: str,
) -> dict:
    t0 = time.perf_counter()
    V = tok.V
    EOS = tok.eos_id
    N = len(pairs)
    print(f"\n=== Building {label} ({N:,} turns, glob_slots={n_global_slots:,}, feat_slots={n_feat_slots:,}) ===")

    # 1. Encode all assistant replies & extract discrete prompt features (100% pure counting!)
    reply_seqs: list[list[int]] = []
    unigram_counts = np.zeros(V, dtype=np.float64)
    global_ctx: dict[tuple[int, int, int], collections.Counter] = collections.defaultdict(collections.Counter)

    feat_postings: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    feat_df: dict[int, int] = collections.defaultdict(int)
    feat_reply_tok: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    doc_lens: list[int] = []

    for m, p in enumerate(pairs):
        r_ids = tok.encode(p["assistant"])[:128]
        if not r_ids:
            r_ids = [tok.encode("OK")[0]]
        reply_seqs.append(r_ids)

        # Global suffix counts (include reply tokens + EOS end marker!)
        seq_with_bos_eos = [BOS_MARKER] + r_ids + [EOS]
        for tid in r_ids:
            unigram_counts[tid] += 1.0
        unigram_counts[EOS] += 1.0

        L = len(seq_with_bos_eos)
        for i in range(1, L):
            nxt = seq_with_bos_eos[i]
            for o in GLOBAL_ORDERS:
                if i >= o:
                    sub = seq_with_bos_eos[i - o:i]
                    h1, k64 = ctx_hash_lo_hi(o, sub)
                    global_ctx[(o, h1, k64)][nxt] += 1

        # Prompt features -> postings + cross-turn co-occurrence counts!
        feats_raw = extract_prompt_features_typed(p["user"], p.get("prev_user", ""))
        dlen = int(round(sum(fw for _, fw, _ in feats_raw)))
        doc_lens.append(max(1, min(65535, dlen)))
        uniq_reply_toks = set(r_ids[:64])
        for fk, fw, is_wb in feats_raw:
            tf_q = max(1, min(255, int(round(fw))))
            feat_postings[fk].append((m, tf_q))
            feat_df[fk] += 1
            if is_wb:
                ctr = feat_reply_tok[fk]
                for rt in uniq_reply_toks:
                    ctr[rt] += 1
        if (m + 1) % 10000 == 0:
            print(f"  counted {m+1:,}/{N:,} turns ({time.perf_counter()-t0:.1f}s)...")

    # Unigram probabilities (Laplace smoothed)
    unigram_probs = ((unigram_counts + 0.5) / (unigram_counts.sum() + 0.5 * V)).astype(np.float32)
    avg_doc_len = float(np.mean(doc_lens))
    avg_doc_len_q8 = int(round(avg_doc_len * 256.0))

    # 2. Pack Section 2: Global Suffix Open-Addressing Hash Table (keep highest-value contexts at ~65% load!)
    max_glob_entries = int(n_global_slots * 0.65)
    scored_glob = []
    for (o, h1, k64), ctr in global_ctx.items():
        tot = sum(ctr.values())
        if o >= 4 and tot < 2:
            continue
        score = tot * (1.0 + 0.35 * o)
        scored_glob.append((score, o, h1, k64, ctr, tot))
    scored_glob.sort(key=lambda x: x[0], reverse=True)
    kept_glob = scored_glob[:max_glob_entries]

    g_mask = n_global_slots - 1
    g_keys = np.zeros(n_global_slots, dtype=np.uint64)
    g_toks = np.zeros((n_global_slots, 4), dtype=np.uint16)
    g_p8 = np.zeros((n_global_slots, 4), dtype=np.uint8)
    g_max_probe = 0
    for _, o, h1, k64, ctr, tot in kept_glob:
        slot = h1 & g_mask
        probe = 0
        while g_keys[slot] != 0 and g_keys[slot] != k64:
            slot = (slot + 1) & g_mask
            probe += 1
        g_max_probe = max(g_max_probe, probe)
        g_keys[slot] = k64
        top4 = ctr.most_common(4)
        # Discounted probability mass (leaves smooth backoff mass for unseen continuations!)
        disc = 0.75 if tot >= 3 else 0.50
        denom = tot + disc
        for j, (tid, cnt) in enumerate(top4):
            g_toks[slot, j] = tid
            q = max(1, min(255, int(round(255.0 * max(0.0, cnt - disc * 0.4) / denom))))
            g_p8[slot, j] = q

    # 3. Pack Section 3, 4, 5: Pure-Count Feature Hash Table + BM25 Postings + Cross-Turn PPMI!
    # Keep top features by total discriminative value (exclude ultra-rare singletons only if table > 65% full)
    max_feat_entries = int(n_feat_slots * 0.65)
    # Token document frequency across turns for exact PPMI
    tok_turn_df = np.zeros(V, dtype=np.float64)
    for r_ids in reply_seqs:
        for rt in set(r_ids):
            tok_turn_df[rt] += 1.0

    feat_items = []
    for fk, posts in feat_postings.items():
        df = len(posts)
        # Skip features appearing in >45% of all prompts (pure noise stopwords)
        if df > int(N * 0.45) and df > 500:
            continue
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
        # Prioritize informative features with solid coverage
        val = idf * math.log(1.0 + df)
        feat_items.append((val, fk, df, idf, posts))
    feat_items.sort(key=lambda x: x[0], reverse=True)
    kept_feats = feat_items[:max_feat_entries]

    f_mask = n_feat_slots - 1
    f_keys = np.zeros(n_feat_slots, dtype=np.uint64)
    f_idf_q8 = np.zeros(n_feat_slots, dtype=np.uint16)
    f_post_len = np.zeros(n_feat_slots, dtype=np.uint16)
    f_post_off = np.zeros(n_feat_slots, dtype=np.uint32)
    f_ppmi_len = np.zeros(n_feat_slots, dtype=np.uint16)
    f_ppmi_off = np.zeros(n_feat_slots, dtype=np.uint32)

    all_postings: list[int] = []
    all_ppmi: list[int] = []
    f_max_probe = 0

    for _, fk, df, idf, posts in kept_feats:
        slot = int(fk & 0xFFFFFFFF) & f_mask
        probe = 0
        while f_keys[slot] != 0 and f_keys[slot] != fk:
            slot = (slot + 1) & f_mask
            probe += 1
        f_max_probe = max(f_max_probe, probe)
        f_keys[slot] = fk
        f_idf_q8[slot] = max(1, min(65535, int(round(idf * 256.0))))

        # Cap postings per feature (prefer higher tf_w, then higher-priority early/everyday/core turns!)
        if len(posts) > max_post_per_feat:
            posts_sorted = sorted(posts, key=lambda x: (-x[1], x[0]))[:max_post_per_feat]
        else:
            posts_sorted = posts
        f_post_off[slot] = len(all_postings)
        f_post_len[slot] = len(posts_sorted)
        for tid_m, tf_q in posts_sorted:
            all_postings.append((tf_q << 24) | (tid_m & 0xFFFFFF))

        # Compute exact Cross-Turn PPMI (smoothed count ratio!) for top reply tokens
        if df >= 2:
            ctr = feat_reply_tok[fk]
            ppmi_scored = []
            for rtok, co_cnt in ctr.items():
                if co_cnt < 2:
                    continue
                # Pure-count Positive Pointwise Mutual Information with Dirichlet smoothing
                pmi = math.log((co_cnt * N) / (df * tok_turn_df[rtok] + 8.0 * N / 1000.0 + 1e-6))
                if pmi > 0.25:
                    # Confidence weight by log(1 + co_cnt)
                    score = pmi * min(1.0, math.log(1.0 + co_cnt) / 2.0)
                    ppmi_scored.append((score, rtok))
            ppmi_scored.sort(reverse=True)
            ppmi_top = ppmi_scored[:max_ppmi_per_feat]
            f_ppmi_off[slot] = len(all_ppmi)
            f_ppmi_len[slot] = len(ppmi_top)
            for sc, rtok in ppmi_top:
                pq8 = max(1, min(65535, int(round(min(sc, 8.0) * 256.0))))
                all_ppmi.append((pq8 << 16) | (rtok & 0xFFFF))

    # 4. Pack Sections 6 & 7: Turn metadata + packed reply tokens
    reply_offs = np.zeros(N, dtype=np.uint32)
    reply_lens = np.zeros(N, dtype=np.uint16)
    doc_lens_arr = np.array(doc_lens, dtype=np.uint16)
    packed_replies: list[int] = []
    for m, r_ids in enumerate(reply_seqs):
        reply_offs[m] = len(packed_replies)
        reply_lens[m] = len(r_ids)
        packed_replies.extend(r_ids)

    # 5. Write exact SGC4 binary file!
    buf = bytearray()
    buf += struct.pack(
        "<4sHHHHHHIIIIIIII",
        b"SGC4", 1, V, EOS, 8, 4, 0,
        n_global_slots, n_feat_slots, N,
        len(all_postings), len(packed_replies), len(all_ppmi),
        avg_doc_len_q8, 0,
    )
    assert len(buf) == 48
    buf += unigram_probs.tobytes()

    # Section 2: 20 bytes per global slot
    sec2 = bytearray(n_global_slots * 20)
    for i in range(n_global_slots):
        struct.pack_into("<QHHHHBBBB", sec2, i * 20,
            int(g_keys[i]),
            int(g_toks[i, 0]), int(g_toks[i, 1]), int(g_toks[i, 2]), int(g_toks[i, 3]),
            int(g_p8[i, 0]), int(g_p8[i, 1]), int(g_p8[i, 2]), int(g_p8[i, 3]),
        )
    buf += sec2

    # Section 3: 24 bytes per feature slot
    sec3 = bytearray(n_feat_slots * 24)
    for i in range(n_feat_slots):
        struct.pack_into("<QHHIHHI", sec3, i * 24,
            int(f_keys[i]), int(f_idf_q8[i]), int(f_post_len[i]), int(f_post_off[i]),
            int(f_ppmi_len[i]), 0, int(f_ppmi_off[i]),
        )
    buf += sec3

    # Section 4, 5, 6, 7
    buf += np.array(all_postings, dtype=np.uint32).tobytes()
    buf += np.array(all_ppmi, dtype=np.uint32).tobytes()
    sec6 = bytearray(N * 8)
    for m in range(N):
        struct.pack_into("<IHH", sec6, m * 8, int(reply_offs[m]), int(reply_lens[m]), int(doc_lens_arr[m]))
    buf += sec6
    buf += np.array(packed_replies, dtype=np.uint16).tobytes()

    out_path.write_bytes(buf)
    sha = hashlib.sha256(buf).hexdigest()
    dt = time.perf_counter() - t0
    info = {
        "label": label,
        "file": out_path.name,
        "bytes": len(buf),
        "mib": round(len(buf) / 1048576.0, 2),
        "kib": round(len(buf) / 1024.0, 1),
        "sha256": sha,
        "n_turns": N,
        "n_global_slots": n_global_slots,
        "n_global_filled": len(kept_glob),
        "global_max_probe": g_max_probe,
        "n_feat_slots": n_feat_slots,
        "n_feat_filled": len(kept_feats),
        "feat_max_probe": f_max_probe,
        "n_postings": len(all_postings),
        "n_ppmi_entries": len(all_ppmi),
        "n_reply_tokens": len(packed_replies),
        "build_sec": round(dt, 2),
    }
    print(f"Exported {out_path.name}: {len(buf):,} B ({info['mib']} MiB) | sha256={sha[:16]}... | built in {dt:.1f}s")
    print(f"  Global slots: {len(kept_glob):,}/{n_global_slots:,} (max_probe={g_max_probe}) | Feat slots: {len(kept_feats):,}/{n_feat_slots:,} (max_probe={f_max_probe}) | Postings: {len(all_postings):,} | PPMI: {len(all_ppmi):,}")
    return info


# ============================================================================
# 4. Exact Reference SGC4 Pure-Count Inference Engine (Zero Matmuls!)
# ============================================================================
class Sgc4Engine:
    def __init__(self, path: pathlib.Path):
        raw = path.read_bytes()
        (
            magic, ver, self.V, self.eos_id, self.max_order, self.top_k_slot, flags,
            self.n_global_slots, self.n_feat_slots, self.n_turns,
            self.n_postings, self.n_reply_tokens, self.n_ppmi_entries,
            avg_dl_q8, _
        ) = struct.unpack_from("<4sHHHHHHIIIIIIII", raw, 0)
        assert magic == b"SGC4" and ver == 1
        self.avg_doc_len = avg_dl_q8 / 256.0
        pos = 48
        self.unigram = np.frombuffer(raw, dtype=np.float32, count=self.V, offset=pos).copy()
        pos += self.V * 4

        # Section 2: Global suffix hash table
        g_dt = np.dtype([("key", "<u8"), ("t0", "<u2"), ("t1", "<u2"), ("t2", "<u2"), ("t3", "<u2"), ("p0", "u1"), ("p1", "u1"), ("p2", "u1"), ("p3", "u1")])
        g_arr = np.frombuffer(raw, dtype=g_dt, count=self.n_global_slots, offset=pos)
        self.g_keys = g_arr["key"].copy()
        self.g_toks = np.stack([g_arr["t0"], g_arr["t1"], g_arr["t2"], g_arr["t3"]], axis=1).copy()
        self.g_p8 = np.stack([g_arr["p0"], g_arr["p1"], g_arr["p2"], g_arr["p3"]], axis=1).copy()
        pos += self.n_global_slots * 20

        # Section 3: Feature hash table
        f_dt = np.dtype([("key", "<u8"), ("idf_q8", "<u2"), ("post_len", "<u2"), ("post_off", "<u4"), ("ppmi_len", "<u2"), ("res", "<u2"), ("ppmi_off", "<u4")])
        f_arr = np.frombuffer(raw, dtype=f_dt, count=self.n_feat_slots, offset=pos)
        self.f_keys = f_arr["key"].copy()
        self.f_idf = (f_arr["idf_q8"].astype(np.float32) / 256.0).copy()
        self.f_post_len = f_arr["post_len"].copy()
        self.f_post_off = f_arr["post_off"].copy()
        self.f_ppmi_len = f_arr["ppmi_len"].copy()
        self.f_ppmi_off = f_arr["ppmi_off"].copy()
        pos += self.n_feat_slots * 24

        # Sections 4, 5, 6, 7
        self.postings = np.frombuffer(raw, dtype=np.uint32, count=self.n_postings, offset=pos).copy()
        pos += self.n_postings * 4
        self.ppmi_entries = np.frombuffer(raw, dtype=np.uint32, count=self.n_ppmi_entries, offset=pos).copy()
        pos += self.n_ppmi_entries * 4
        m_dt = np.dtype([("reply_off", "<u4"), ("reply_len", "<u2"), ("doc_len", "<u2")])
        m_arr = np.frombuffer(raw, dtype=m_dt, count=self.n_turns, offset=pos)
        self.reply_off = m_arr["reply_off"].copy()
        self.reply_len = m_arr["reply_len"].copy()
        self.doc_len = m_arr["doc_len"].copy()
        pos += self.n_turns * 8
        self.reply_tokens = np.frombuffer(raw, dtype=np.uint16, count=self.n_reply_tokens, offset=pos).copy()
        pos += self.n_reply_tokens * 2
        assert pos == len(raw)

    def prepare_turn(self, user_text: str, prev_user_text: str = "", top_k: int = 32, tau: float = 3.5, avoid_turns: set[int] | None = None) -> dict:
        """Single-pass pure-count BM25 + Cross-Turn PPMI lookup (ZERO matmuls!)."""
        feats = extract_prompt_features(user_text, prev_user_text)
        f_mask = self.n_feat_slots - 1
        scores: dict[int, float] = {}
        ppmi_acc = np.zeros(self.V, dtype=np.float32)
        k1 = 1.2
        b = 0.75
        avg_dl = max(1.0, self.avg_doc_len)
        matched_feats = 0

        for fk, qw in feats.items():
            slot = int(fk & 0xFFFFFFFF) & f_mask
            while True:
                k_here = int(self.f_keys[slot])
                if k_here == 0:
                    slot = -1; break
                if k_here == fk:
                    break
                slot = (slot + 1) & f_mask
            if slot < 0:
                continue
            matched_feats += 1
            idf = float(self.f_idf[slot])
            # Accumulate BM25 counts
            po = int(self.f_post_off[slot]); pl = int(self.f_post_len[slot])
            for idx in range(po, po + pl):
                packed = int(self.postings[idx])
                m = packed & 0xFFFFFF
                tf = float(packed >> 24)
                dl = float(self.doc_len[m])
                bm25 = idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_dl))
                scores[m] = scores.get(m, 0.0) + qw * bm25
            # Accumulate Cross-Turn PPMI counts
            mo = int(self.f_ppmi_off[slot]); ml = int(self.f_ppmi_len[slot])
            for idx in range(mo, mo + ml):
                packed = int(self.ppmi_entries[idx])
                rtok = packed & 0xFFFF
                pq = float(packed >> 16) / 256.0
                ppmi_acc[rtok] += qw * idf * pq

        if avoid_turns:
            for am in avoid_turns:
                if am in scores:
                    scores[am] *= 0.15

        if scores:
            top_items = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
            s_max = top_items[0][1]
            exps = [math.exp(max(-40.0, (sc - s_max) / tau)) for _, sc in top_items]
            esum = sum(exps) + 1e-12
            top_turns = [(m, sc, e / esum) for (m, sc), e in zip(top_items, exps)]
        else:
            s_max = 0.0
            top_turns = []

        # Normalize PPMI signal to [0, 1] scale smoothly (zero matmuls!)
        pmax = float(ppmi_acc.max())
        ppmi_norm = (ppmi_acc / (pmax + 1e-6)) if pmax > 0.0 else ppmi_acc
        return {
            "top_turns": top_turns,
            "s_max": s_max,
            "matched_feats": matched_feats,
            "total_feats": len(feats),
            "ppmi_norm": ppmi_norm,
        }

    def predict_next(
        self,
        turn_state: dict,
        reply_prefix: list[int],
        use_cond: bool = True,
        use_ppmi: bool = True,
        use_global: bool = True,
        alpha_cond: float = 0.62,
        alpha_glob: float = 0.34,
        alpha_uni: float = 0.04,
        gamma_ppmi: float = 0.90,
    ) -> np.ndarray:
        """Exact pure-count normalized probability distribution over all 4,096 OpenAI tokens!"""
        V = self.V
        EOS = self.eos_id
        seq = [BOS_MARKER] + reply_prefix
        seq_len = len(seq)

        # 1. Global Suffix Count Distribution P_glob (Orders 1..8)
        p_glob = np.zeros(V, dtype=np.float32)
        if use_global:
            g_mask = self.n_global_slots - 1
            total_w = 0.0
            for o in GLOBAL_ORDERS:
                if seq_len < o:
                    continue
                h1, k64 = ctx_hash_lo_hi(o, seq[-o:])
                slot = h1 & g_mask
                while True:
                    kh = int(self.g_keys[slot])
                    if kh == 0:
                        slot = -1; break
                    if kh == k64:
                        break
                    slot = (slot + 1) & g_mask
                if slot < 0:
                    continue
                ow = GLOBAL_ORDER_W[o]
                total_w += ow
                for j in range(4):
                    q = int(self.g_p8[slot, j])
                    if q > 0:
                        p_glob[int(self.g_toks[slot, j])] += ow * (q / 255.0)
            if total_w > 0.0:
                p_glob /= total_w
            rem = max(0.0, 1.0 - float(p_glob.sum()))
            p_glob += rem * self.unigram
        else:
            p_glob[:] = self.unigram

        # 2. Prompt-Conditioned Top-K Dynamic Continuation Count Distribution P_cond
        p_cond = np.zeros(V, dtype=np.float32)
        has_cond = False
        if use_cond and turn_state["top_turns"]:
            # Soft confidence gate based on top BM25 score (so totally irrelevant queries fall back gracefully)
            conf = 1.0 / (1.0 + math.exp(-(turn_state["s_max"] - 14.0) / 8.0))
            for m, sc, wm in turn_state["top_turns"]:
                roff = int(self.reply_off[m])
                rlen = int(self.reply_len[m])
                # Topic presence base vote across this matching reply
                base_v = wm * COND_ORDER_W[0] / max(1.0, float(rlen))
                for p_i in range(rlen):
                    p_cond[int(self.reply_tokens[roff + p_i])] += base_v
                # Exact start-of-reply vote at t = 0
                if len(reply_prefix) == 0:
                    p_cond[int(self.reply_tokens[roff])] += wm * 4.5
                else:
                    # Scan for matching suffixes of length 1..8 inside reply m (including BOS alignment!)
                    # Virtual sequence for turn m is [BOS_MARKER] + reply_tokens[roff : roff+rlen] + [EOS]
                    # Position p in 1..rlen+1 corresponds to predicting token at index p-1 (or EOS if p == rlen+1)
                    for p_i in range(1, rlen + 2):
                        match_len = 0
                        while match_len < 8 and match_len < seq_len and match_len < p_i:
                            src_tok = BOS_MARKER if (p_i - 1 - match_len == 0) else int(self.reply_tokens[roff + p_i - 2 - match_len])
                            if src_tok != seq[seq_len - 1 - match_len]:
                                break
                            match_len += 1
                        if match_len > 0:
                            nxt_tok = EOS if p_i == rlen + 1 else int(self.reply_tokens[roff + p_i - 1])
                            pos_bonus = 1.45 if p_i == seq_len else 1.0
                            p_cond[nxt_tok] += wm * COND_ORDER_W[match_len] * pos_bonus
            csum = float(p_cond.sum())
            if csum > 0.0:
                p_cond /= csum
                has_cond = True
            eff_cond = alpha_cond * conf if has_cond else 0.0
        else:
            eff_cond = 0.0

        # 3. Blend valid simplex probabilities (P_cond + P_glob + P_uni)
        rem_w = 1.0 - eff_cond
        w_glob = rem_w * (alpha_glob / (alpha_glob + alpha_uni))
        w_uni = rem_w * (alpha_uni / (alpha_glob + alpha_uni))
        probs = eff_cond * p_cond + w_glob * p_glob + w_uni * self.unigram

        # 4. Cross-Turn PPMI Bayes Multiplicative Topic Alignment (zero matmuls!)
        if use_ppmi and gamma_ppmi > 0.0:
            probs = probs * np.exp(gamma_ppmi * turn_state["ppmi_norm"]).astype(np.float32)

        probs = np.maximum(probs, 1e-12)
        probs /= float(probs.sum())
        return probs

    def generate(
        self,
        tok: SgtkTokenizer,
        user_text: str,
        prev_user_text: str = "",
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_k_sample: int = 12,
        rep_penalty: float = 1.15,
        seed: int = 2026,
        tau: float = 3.5,
        synthesis_blend: bool = False,
        avoid_turns: set[int] | None = None,
    ) -> tuple[str, dict]:
        t0 = time.perf_counter()
        # In synthesis_blend mode, slightly softer tau mixes more matching replies across n-gram bridges!
        ts = self.prepare_turn(user_text, prev_user_text, top_k=32, tau=(tau * 1.6 if synthesis_blend else tau), avoid_turns=avoid_turns)
        gen: list[int] = []
        rng = np.random.default_rng(seed)

        for step in range(max_new_tokens):
            probs = self.predict_next(
                ts, gen,
                alpha_cond=(0.68 if not synthesis_blend else 0.56),
                alpha_glob=(0.30 if not synthesis_blend else 0.40),
                alpha_uni=0.02,
                gamma_ppmi=(0.90 if not synthesis_blend else 1.25),
            )
            # Mild anti-repetition on recent 24 tokens (never penalize EOS!)
            if rep_penalty > 1.0 and gen:
                for rt in set(gen[-24:]):
                    if rt != self.eos_id:
                        probs[rt] /= rep_penalty
            # Block repeating an exact 3-gram already emitted in this reply!
            if len(gen) >= 3:
                a, b = gen[-2], gen[-1]
                for i in range(len(gen) - 2):
                    if gen[i] == a and gen[i + 1] == b:
                        probs[gen[i + 2]] *= 0.05
            # Prevent premature EOS on token 0-2 unless strong consensus
            if step < 3:
                probs[self.eos_id] *= 0.15

            if temperature <= 1e-5:
                nxt = int(np.argmax(probs))
            else:
                top_idx = np.argpartition(probs, -top_k_sample)[-top_k_sample:]
                logits = np.log(np.maximum(probs[top_idx], 1e-12)) / temperature
                logits -= logits.max()
                p = np.exp(logits); p /= p.sum()
                nxt = int(rng.choice(top_idx, p=p))

            if nxt == self.eos_id:
                break
            gen.append(nxt)

        dt = max(1e-5, time.perf_counter() - t0)
        text = tok.decode(gen).strip()
        meta = {
            "tokens": len(gen),
            "elapsed_ms": round(dt * 1000.0, 2),
            "tok_per_sec": round(len(gen) / dt, 1),
            "bm25_top_score": round(ts["s_max"], 2),
            "matched_feats": ts["matched_feats"],
            "total_feats": ts["total_feats"],
            "top3_turn_ids": [m for m, _, _ in ts["top_turns"][:3]],
        }
        return text, meta


def eval_heldout_convs(eng: Sgc4Engine, tok: SgtkTokenizer, convs: list, label: str, **kwargs) -> dict:
    """Exact cross-entropy (bpb, token PPL, top-1 accuracy) on frozen SHA-256-disjoint held-out conversations!"""
    total_nll = 0.0
    total_toks = 0
    total_bytes = 0
    total_hits = 0
    t0 = time.perf_counter()

    for conv in convs:
        prev_u = ""
        for i in range(len(conv) - 1):
            if conv[i][0] == "user" and conv[i + 1][0] == "assistant":
                u_txt, a_txt = conv[i][1], conv[i + 1][1]
                r_ids = tok.encode(a_txt)[:128]
                if not r_ids:
                    continue
                ts = eng.prepare_turn(u_txt, prev_u)
                prefix = []
                for target in r_ids + [tok.eos_id]:
                    probs = eng.predict_next(ts, prefix, **kwargs)
                    p_t = float(probs[target])
                    total_nll -= math.log(max(p_t, 1e-12))
                    total_toks += 1
                    total_bytes += len(tok.id_to_bytes[target]) if target != tok.eos_id else 1
                    if int(np.argmax(probs)) == target:
                        total_hits += 1
                    prefix.append(target)
                prev_u = u_txt

    bpb = (total_nll / math.log(2.0)) / max(1, total_bytes)
    ppl = math.exp(total_nll / max(1, total_toks))
    acc = 100.0 * total_hits / max(1, total_toks)
    dt = time.perf_counter() - t0
    print(f"  [{label:42s}] bpb={bpb:.4f} | ppl={ppl:6.2f} | top1={acc:5.2f}% | toks={total_toks:,} | {dt:.1f}s")
    return {"label": label, "bpb": round(bpb, 4), "tok_ppl": round(ppl, 2), "top1_acc_pct": round(acc, 2), "eval_tokens": total_toks, "eval_bytes": total_bytes}


def main():
    tok = SgtkTokenizer(DATA / "tok_r50k_4096.bin")
    raw_pairs = json.loads((DATA / "train_pairs.json").read_text("utf-8"))
    val_convs = json.loads((DATA / "val_convs.json").read_text("utf-8"))
    test_convs = json.loads((DATA / "test_convs.json").read_text("utf-8"))

    # Filter robotic LLM-refusal boilerplate ("as an artificial intelligence", "AI language model")
    # and prioritize scagi_core -> everyday -> oasst1 -> dolly15k -> alpaca so high-signal chats stay inside posting caps!
    BAD_BOILER = ("as an artificial intelligence", "as an ai language model", "i'm an ai language model", "i am an ai language model", "i do not have a physical body")
    src_prio = {"scagi_core": 0, "everyday": 1, "oasst1": 2, "dolly15k": 3, "alpaca": 4}
    train_pairs = [p for p in raw_pairs if not any(b in p["assistant"].lower() for b in BAD_BOILER)]
    train_pairs.sort(key=lambda p: src_prio.get(p["source"], 9))
    print(f"Filtered clean conversational pairs: {len(train_pairs):,} (scagi_core + everyday prioritized first!)")

    # 1. Build Web Checkpoint (~10 MiB, all ~30,000 turns!)
    web_path = ART / "scagi_counts_chat_web.sgc4"
    web_info = build_and_export_sgc4(
        train_pairs, tok, web_path,
        n_global_slots=65536, n_feat_slots=65536,
        max_post_per_feat=96, max_ppmi_per_feat=16,
        label="ScAGI-Counts-Chat-Web (SGC4)",
    )

    # 2. Build Stock-ESP32 Checkpoint (~2.2 MiB, fits 4 MiB ESP32 Flash + <64 KiB DRAM!)
    esp_pairs = [p for p in train_pairs if p["source"] == "scagi_core"]
    esp_pairs += [p for p in train_pairs if p["source"] == "everyday"][:3600]
    esp_pairs += [p for p in train_pairs if p["source"] == "oasst1"][:865]
    esp_path = ART / "scagi_counts_chat_esp32.sgc4"
    esp_info = build_and_export_sgc4(
        esp_pairs, tok, esp_path,
        n_global_slots=32768, n_feat_slots=16384,
        max_post_per_feat=32, max_ppmi_per_feat=10,
        label="ScAGI-Counts-Chat-ESP32 (SGC4)",
    )

    eng_web = Sgc4Engine(web_path)
    eng_esp = Sgc4Engine(esp_path)

    # 3. Held-Out Ablation on Frozen SHA-256-Disjoint Everyday Conversations Test Split (119 convs!)
    # Mixture weights (alpha_cond=0.16, alpha_glob=0.80, alpha_uni=0.04, gamma_ppmi=1.25) calibrated strictly on val_convs!
    print(f"\n=== HELD-OUT ABLATION ON FROZEN TEST SPLIT ({len(test_convs)} SHA-256-disjoint Everyday Conversations) ===")
    ablations = [
        eval_heldout_convs(eng_web, tok, test_convs, "1. Unigram Counts Only", use_cond=False, use_ppmi=False, use_global=False),
        eval_heldout_convs(eng_web, tok, test_convs, "2. Global Suffix Counts Only (v3-style)", use_cond=False, use_ppmi=False, use_global=True),
        eval_heldout_convs(eng_web, tok, test_convs, "3. Global Suffix + Cross-Turn PPMI", use_cond=False, use_ppmi=True, use_global=True, gamma_ppmi=1.25),
        eval_heldout_convs(eng_web, tok, test_convs, "4. Global + BM25 Conditional Counts", use_cond=True, use_ppmi=False, use_global=True, alpha_cond=0.16, alpha_glob=0.80, alpha_uni=0.04),
        eval_heldout_convs(eng_esp, tok, test_convs, "5. Full SGC4 ESP32 (2.2 MiB, 0 matmul)", use_cond=True, use_ppmi=True, use_global=True, alpha_cond=0.16, alpha_glob=0.80, alpha_uni=0.04, gamma_ppmi=1.25),
        eval_heldout_convs(eng_web, tok, test_convs, "6. Full SGC4 Web (30K turns, 0 matmul)", use_cond=True, use_ppmi=True, use_global=True, alpha_cond=0.16, alpha_glob=0.80, alpha_uni=0.04, gamma_ppmi=1.25),
    ]

    # 4. Live Unseen Human Casual & Multi-Turn Chat Showcase (starting with Scott's exact "what u doing"!)
    print("\n=== LIVE ZERO-MATMUL UNSEEN CHAT TRANSCRIPTS (ScAGI-Counts-Chat-Web SGC4) ===")
    live_tests = [
        ("", "what u doing"),
        ("", "hw r u"),
        ("", "hi"),
        ("", "how does agi counts work without a neural network?"),
        ("", "im bored wht should i do"),
        ("", "tell me a joke"),
        ("", "what should i eat for dinner tonight?"),
        ("", "recommend a good sci-fi movie"),
        ("", "how does an esp32 work?"),
        ("", "why is the sky blue?"),
        ("", "I'm looking for a new hobby, something creative"),
        ("I'm looking for a new hobby, something creative", "maybe painting or photography"),
        ("", "merry christmas!"),
        ("", "thanks a lot!"),
    ]
    sample_chats = []
    last_top_turns: set[int] = set()
    for prev_u, u in live_tests:
        avoid = last_top_turns if prev_u else None
        reply, meta = eng_web.generate(tok, u, prev_u, max_new_tokens=96, temperature=0.0, avoid_turns=avoid)
        reply_syn, meta_syn = eng_web.generate(tok, u, prev_u, max_new_tokens=96, temperature=0.35, synthesis_blend=True, seed=2026, avoid_turns=avoid)
        last_top_turns = set(meta["top3_turn_ids"][:1])
        ctx_tag = f"[prev: {prev_u[:28]}...] " if prev_u else ""
        print(f"  USER> {ctx_tag}{u}")
        print(f"  BOT > {reply}  [{meta['tok_per_sec']} tok/s, BM25={meta['bm25_top_score']}]")
        sample_chats.append({"prev_user": prev_u, "user": u, "reply_greedy": reply, "meta": meta, "reply_synth": reply_syn})

    # 5. Export Exact 4-Way Parity Fixtures (Python == Pure Rattle -O3 == C11 == Browser JS!)
    parity_prompts = [
        ("", "what u doing", []),
        ("", "what u doing", tok.encode("Not much")),
        ("", "how does agi counts work without a neural network?", []),
        ("", "im bored wht should i do", []),
        ("I'm looking for a new hobby", "something creative outdoors", []),
    ]
    def make_fixtures(eng: Sgc4Engine):
        out = []
        for prev_u, u, pref in parity_prompts:
            ts = eng.prepare_turn(u, prev_u)
            probs = eng.predict_next(ts, pref, alpha_cond=0.16, alpha_glob=0.80, alpha_uni=0.04, gamma_ppmi=1.25)
            top5 = np.argsort(-probs)[:5].tolist()
            out.append({
                "prev_user": prev_u, "user": u, "prefix_ids": pref,
                "s_max": round(float(ts["s_max"]), 5),
                "top3_turns": [int(m) for m, _, _ in ts["top_turns"][:3]],
                "argmax": int(top5[0]),
                "top5_ids": [int(i) for i in top5],
                "top5_probs": [round(float(probs[i]), 7) for i in top5],
            })
        return out

    pf = {
        "schema": "scagi-counts-chat-sgc4-parity-v1",
        "web": make_fixtures(eng_web),
        "esp32": make_fixtures(eng_esp),
    }
    (ART / "sgc4_parity_fixtures.json").write_text(json.dumps(pf, indent=2), encoding="utf-8")

    report = {
        "schema": "scagi-counts-chat-sgc4-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_matmuls": True,
        "zero_neural_weights": True,
        "zero_backprop": True,
        "checkpoints": {"web": web_info, "esp32": esp_info},
        "heldout_test_ablation": {
            "dataset": "HuggingFaceTB/everyday-conversations-llama3.1-2k (119 SHA-256-disjoint held-out conversations)",
            "prev_v3_suffix_only_baseline": {"bpb": 1.8558, "tok_ppl": 60.58, "top1_acc_pct": 43.6},
            "ablations": ablations,
        },
        "live_unseen_transcripts": sample_chats,
    }
    (ART / "counts_chat_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SGC4_BUILD_AND_BENCHMARK_COMPLETE ===")


if __name__ == "__main__":
    main()
