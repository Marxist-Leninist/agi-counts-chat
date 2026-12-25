#!/usr/bin/env python3
"""
Builds exact frozen SGC5 sparse Top-16 LLR + 6-feature evaluation bundles for:
  - everyday_test_eval.json  (119 FROZEN Everyday Conversations: exact 17,122 tok / 58,481 B)
  - val_everyday_eval.json   (120 Everyday Conversations validation split)
  - val_oasst_eval.json      (200 mutually-unseen OASST1 validation turns)
  - packed_meta.json         (metadata for the 38,020 packed 2-Fold OOF training sequences)
Uses the EXACT SGC4 + SGS5 binary parser and EXACT sparse Top-16 LLR formula shared with
build_oof_counts_sgc6.js and our offline Browser JS sgc6_engine.js!
"""
import json
import math
import pathlib
import re
import struct
import sys
import time
import numpy as np

sys.path.insert(0, r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-chat")
from build_counts_chat import SgtkTokenizer, Sgc4Engine, GLOBAL_ORDERS, GLOBAL_ORDER_W, COND_ORDER_W, BOS_MARKER, fnv1a64_bytes

ROOT = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6")
DATA = ROOT / "data"
PACKED = DATA / "packed"

V = 4096
EOS = 4095
SEQ_LEN = 256
TOP_K_SPARSE = 16
EPS = 1e-4
LLR_MAX = 8.0
LLR_SCALE = 255.0 / LLR_MAX

SLANG_MAP_V5 = {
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

STOPWORDS_V5 = {
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "and", "or", "but",
    "is", "am", "are", "was", "were", "be", "been", "it", "this", "that", "with", "as",
    "lot", "lots", "very", "really", "just", "so", "too", "me", "my", "much", "many",
    "bit", "quite", "some", "any", "here", "there",
}


def normalize_words_v5(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+", (text or "").lower().replace("'", ""))
    out = []
    for w in raw:
        exp = SLANG_MAP_V5.get(w)
        if exp is not None:
            out.extend(exp)
        else:
            out.append(w)
    return out[:64]


def extract_features_v5(user_text: str, prev_user_text: str = "") -> list[tuple[int, float, bool, str]]:
    feats = {}
    def _add(txt: str, mult: float):
        words = normalize_words_v5(txt)
        if not words:
            return
        for w in words:
            wgt = (0.6 if w in STOPWORDS_V5 else 3.2) * mult
            k = fnv1a64_bytes(("w:" + w).encode("ascii"))
            cur = feats.get(k)
            if cur is None: feats[k] = [wgt, True, w]
            else: cur[0] += wgt
        for i in range(len(words) - 1):
            w1, w2 = words[i], words[i + 1]
            wgt = (0.8 if (w1 in STOPWORDS_V5 and w2 in STOPWORDS_V5) else 4.2) * mult
            k = fnv1a64_bytes(("b:" + w1 + "_" + w2).encode("ascii"))
            cur = feats.get(k)
            if cur is None: feats[k] = [wgt, True, w1 + "_" + w2]
            else: cur[0] += wgt
        content = [w for w in words if w not in STOPWORDS_V5 and len(w) >= 4]
        if content:
            joined = " " + " ".join(content) + " "
            seen = set()
            for i in range(len(joined) - 2):
                if len(seen) >= 32:
                    break
                g = joined[i:i + 3]
                if "  " in g or g in seen:
                    continue
                seen.add(g)
                k = fnv1a64_bytes(("c:" + g).encode("ascii"))
                cur = feats.get(k)
                if cur is None: feats[k] = [0.7 * mult, False, g]
                else: cur[0] += 0.7 * mult
    _add(user_text, 1.0)
    if prev_user_text:
        _add(prev_user_text, 0.30)
    return [(k, v[0], v[1], v[2]) for k, v in feats.items()]


class Sgc5SparseEvaluator(Sgc4Engine):
    def __init__(self, sgc4_path: pathlib.Path, sem_path: pathlib.Path):
        super().__init__(sgc4_path)
        raw = sem_path.read_bytes()
        magic, ver, self.sem_dim, n_turns, self.n_sem_feats, self.sem_ht_slots, _, _ = struct.unpack_from("<4sHHIIIII", raw, 0)
        assert magic == b"SGS5" and ver == 1 and n_turns == self.n_turns
        pos = 28
        self.s_keys = np.frombuffer(raw, dtype="<u8", count=self.sem_ht_slots, offset=pos).copy(); pos += self.sem_ht_slots * 8
        self.s_idx = np.frombuffer(raw, dtype="<u2", count=self.sem_ht_slots, offset=pos).copy(); pos += self.sem_ht_slots * 2
        self.v_scale = np.frombuffer(raw, dtype="<f4", count=self.n_sem_feats, offset=pos).copy(); pos += self.n_sem_feats * 4
        self.V_i8 = np.frombuffer(raw, dtype=np.int8, count=self.n_sem_feats * self.sem_dim, offset=pos).reshape(self.n_sem_feats, self.sem_dim).copy(); pos += self.n_sem_feats * self.sem_dim
        self.U_i8 = np.frombuffer(raw, dtype=np.int8, count=self.n_turns * self.sem_dim, offset=pos).reshape(self.n_turns, self.sem_dim).copy(); pos += self.n_turns * self.sem_dim
        assert pos == len(raw)
        self.U_i32 = self.U_i8.astype(np.int32)

    def prepare_turn_v5(self, user_text: str, prev_user_text: str = "", beta_sem: float = 8.0) -> dict:
        feats = extract_features_v5(user_text, prev_user_text)
        f_mask = self.n_feat_slots - 1
        scores = {}
        ppmi_acc = np.zeros(self.V, dtype=np.float32)
        k1, b = 1.2, 0.75
        avg_dl = max(1.0, self.avg_doc_len)
        for fk, fw, _, _ in feats:
            sl = int(fk & 0xFFFFFFFF) & f_mask
            while self.f_keys[sl] != 0 and self.f_keys[sl] != fk:
                sl = (sl + 1) & f_mask
            if self.f_keys[sl] != fk:
                continue
            idf = float(self.f_idf[sl])
            q_scale = min(3.5, math.log1p(fw))
            poff = int(self.f_post_off[sl]); plen = int(self.f_post_len[sl])
            for j in range(plen):
                p = int(self.postings[poff + j])
                m = p >> 8; tf = float(p & 0xFF); dl = float(self.doc_len[m])
                bm = idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_dl))
                scores[m] = scores.get(m, 0.0) + q_scale * bm
            moff = int(self.f_ppmi_off[sl]); mlen = int(self.f_ppmi_len[sl])
            for j in range(mlen):
                pe = int(self.ppmi_entries[moff + j])
                rt = pe >> 16; pmi = (pe & 0xFFFF) / 256.0
                ppmi_acc[rt] += q_scale * pmi

        # SVD-32 semantic cosine
        q = np.zeros(self.sem_dim, dtype=np.float32)
        s_mask = self.sem_ht_slots - 1
        sem_hits = 0
        for fk, fw, is_wb, _ in feats:
            if not is_wb:
                continue
            sl = int(fk & 0xFFFFFFFF) & s_mask
            while self.s_keys[sl] != 0 and self.s_keys[sl] != fk:
                sl = (sl + 1) & s_mask
            if self.s_keys[sl] == fk:
                idx = int(self.s_idx[sl])
                q += (math.log1p(fw) * float(self.v_scale[idx])) * self.V_i8[idx].astype(np.float32)
                sem_hits += 1
        sem_top_cos = 0.0
        if sem_hits > 0:
            norm = float(np.linalg.norm(q))
            if norm > 1e-6:
                q_i8 = np.clip(np.round((q / norm) * 127.0), -127, 127).astype(np.int8)
                cos_all = (self.U_i32 @ q_i8.astype(np.int32)).astype(np.float32) * (1.0 / (127.0 * 127.0))
                k_sem = min(64, self.n_turns)
                top_sem_idx = np.argpartition(cos_all, -k_sem)[-k_sem:]
                sem_top_cos = float(np.max(cos_all[top_sem_idx]))
                if beta_sem > 0.0:
                    for m in top_sem_idx:
                        cv = float(cos_all[m])
                        if cv > 0.15:
                            scores[int(m)] = scores.get(int(m), 0.0) + beta_sem * cv

        if scores:
            ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:32]
            s_max = ranked[0][1]
            ws = [math.exp(max(-40.0, (s - s_max) / 3.5)) for _, s in ranked]
            w_sum = sum(ws) + 1e-12
            top_turns = [(m, s, w / w_sum) for (m, s), w in zip(ranked, ws)]
        else:
            s_max = 0.0
            top_turns = []

        pmax = float(ppmi_acc.max())
        ppmi_norm = (ppmi_acc / (pmax + 1e-6)) if pmax > 0.0 else ppmi_acc
        return {"top_turns": top_turns, "ppmi_norm": ppmi_norm, "s_max": s_max, "sem_top_cos": sem_top_cos}

    def to_sparse_top16(self, p: np.ndarray, s_max: float, sem_top_cos: float, s_ep: float = 0.0):
        """Exact shift-invariant Sparse Top-16 LLR + 6-feature extraction from dense SGC5 simplex p."""
        idx16 = np.argpartition(p, -TOP_K_SPARSE)[-TOP_K_SPARSE:]
        order = idx16[np.argsort(-p[idx16])]
        top_p = p[order].astype(np.float64)
        top_sum = float(np.sum(top_p))
        p_rest = max(1e-5, 1.0 - min(0.9999, top_sum))
        p_bg = p_rest / (V - TOP_K_SPARSE)
        log_bg = math.log(p_bg + EPS)
        llr = np.clip(np.log(top_p + EPS) - log_bg, 0.0, LLR_MAX)
        llr_q = np.clip(np.round(llr * LLR_SCALE), 0, 255).astype(np.uint8)

        p_safe = np.maximum(p.astype(np.float64), 1e-12)
        H = float(-np.sum(p_safe * np.log(p_safe)))
        h_norm = max(0.0, min(1.0, H / math.log(V)))
        p1 = float(top_p[0])
        p2 = float(top_p[1])
        feats_q = [
            min(255, int(round(h_norm * 255))),
            min(255, int(round(min(1.0, p1) * 255))),
            min(255, int(round(max(0.0, min(1.0, p1 - p2)) * 255))),
            min(255, int(round(math.tanh(s_max / 80.0) * 255))),
            min(255, int(round(max(0.0, min(1.0, sem_top_cos)) * 255))),
            min(255, int(round(math.tanh(s_ep / 30.0) * 255))),
        ]
        return [int(x) for x in order], [int(x) for x in llr_q], feats_q


def main():
    t0 = time.perf_counter()
    tok = SgtkTokenizer(DATA / "tok_r50k_4096.bin")
    eng = Sgc5SparseEvaluator(DATA / "scagi_counts_v5_web.sgc4", DATA / "scagi_counts_v5_web.sgs5")

    # Verify packed training arrays from Node.js OOF worker run!
    mask_mm = np.memmap(PACKED / "train_mask.u8", dtype=np.uint8, mode="r")
    n_seqs = len(mask_mm) // SEQ_LEN
    assert len(mask_mm) == n_seqs * SEQ_LEN
    sup_toks = int(mask_mm.sum())
    cllr_mm = np.memmap(PACKED / "train_cllr.u8", dtype=np.uint8, mode="r", shape=(n_seqs, SEQ_LEN, TOP_K_SPARSE))
    cfeat_mm = np.memmap(PACKED / "train_cfeat.u8", dtype=np.uint8, mode="r", shape=(n_seqs, SEQ_LEN, 6))
    ep_active = int((cfeat_mm[..., 5] > 10).sum())
    nonzero_llr = int((cllr_mm[..., 0] > 0).sum())
    print(f"Verified packed OOF train: {n_seqs:,} seqs, {sup_toks:,} supervised reply toks, {nonzero_llr:,} non-zero Top-1 LLRs, {ep_active:,} episodic-triggered toks")

    def build_bundle(name: str, conv_list: list):
        turns_out = []
        tot_toks = 0; tot_bytes = 0
        for conv in conv_list:
            prev_u = ""; hist = ""
            for i in range(len(conv) - 1):
                r0 = conv[i]["role"] if isinstance(conv[i], dict) else conv[i][0]
                r1 = conv[i + 1]["role"] if isinstance(conv[i + 1], dict) else conv[i + 1][0]
                c0 = (conv[i]["content"] if isinstance(conv[i], dict) else conv[i][1]).strip()
                c1 = (conv[i + 1]["content"] if isinstance(conv[i + 1], dict) else conv[i + 1][1]).strip()
                if r0 == "user" and r1 == "assistant" and c0 and c1:
                    r_ids = tok.encode(c1)[:128]
                    if not r_ids: continue
                    prompt = (hist + "\n" if hist else "") + f"User: {c0}\nScAGI:"
                    p_ids = tok.encode(prompt)
                    ts = eng.prepare_turn_v5(c0, prev_u, beta_sem=8.0)
                    prefix = []
                    step_cids, step_cllrs, step_cfeats = [], [], []
                    for s in range(len(r_ids) + 1):
                        target = r_ids[s] if s < len(r_ids) else EOS
                        p = eng.predict_next(ts, prefix, alpha_cond=0.16, alpha_glob=0.80, alpha_uni=0.04, gamma_ppmi=1.25)
                        cids, cllrs, cfeats = eng.to_sparse_top16(p, ts["s_max"], ts["sem_top_cos"], 0.0)
                        step_cids.append(cids); step_cllrs.append(cllrs); step_cfeats.append(cfeats)
                        tot_toks += 1
                        tot_bytes += (1 if target == EOS else len(tok.id_to_bytes[target]))
                        prefix.append(target)
                    turns_out.append({
                        "p_ids": p_ids[-192:], "r_ids": r_ids,
                        "cids": step_cids, "cllrs": step_cllrs, "cfeats": step_cfeats,
                        "s_max": round(ts["s_max"], 3), "sem_top_cos": round(ts["sem_top_cos"], 4),
                    })
                    hist = (hist + "\n" if hist else "") + f"User: {c0}\nScAGI:{c1}"
                    prev_u = c0
        (PACKED / f"{name}_eval.json").write_text(json.dumps({"turns": turns_out, "totToks": tot_toks, "totBytes": tot_bytes}), encoding="utf-8")
        print(f"  Saved {name}_eval.json: {len(turns_out)} turns, {tot_toks:,} tok, {tot_bytes:,} B ({time.perf_counter()-t0:.1f}s)")
        return {"turns": len(turns_out), "totToks": tot_toks, "totBytes": tot_bytes}

    ev_test = json.loads((DATA / "everyday_test.json").read_text("utf-8"))
    ev_val = json.loads((DATA / "val_convs.json").read_text("utf-8"))
    oa_val_raw = json.loads((DATA / "val_unseen_oasst.json").read_text("utf-8"))
    oa_val_convs = []
    for r in oa_val_raw:
        c = []
        if r.get("prev_user"):
            c.append(["user", r["prev_user"]]); c.append(["assistant", "Okay."])
        c.append(["user", r["user"]]); c.append(["assistant", r["assistant"]])
        oa_val_convs.append(c)

    test_info = build_bundle("everyday_test", ev_test)
    assert test_info["totToks"] == 17122 and test_info["totBytes"] == 58481, f"Frozen test mismatch: {test_info}"
    val_ev_info = build_bundle("val_everyday", ev_val)
    val_oa_info = build_bundle("val_oasst", oa_val_convs)

    meta = {
        "schema": "sgc6-packed-oof-v1",
        "seq_len": SEQ_LEN, "top_k_sparse": TOP_K_SPARSE, "llr_max": LLR_MAX, "eps": EPS,
        "n_train_seqs": n_seqs, "n_train_supervised_toks": sup_toks,
        "nonzero_top1_llr_toks": nonzero_llr, "episodic_triggered_toks": ep_active,
        "everyday_test": test_info, "val_everyday": val_ev_info, "val_oasst": val_oa_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (PACKED / "packed_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("PACKED_META_OK:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
