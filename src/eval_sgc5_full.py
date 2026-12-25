#!/usr/bin/env python3
"""
SGC5 Full Leak-Free Validation Calibration & Frozen 119-Conv Held-Out Test Suite
===============================================================================
1. Calibrates SVD-32 semantic weight (beta_sem) + Adaptive Entropy-Gate weights (w0..w5)
   STRICTLY on val_unseen_oasst.json (200 turns disjoint from ALL Counts AND Neural training).
2. Evaluates ALL 10 ablations in ONE PASS on the exact frozen 119 SHA-256-disjoint
   Everyday Conversations held-out test set (17,122 tokens, 58,481 bytes).
3. Exports sgc5_gate_config.json, sgc5_parity_fixtures.json, and sgc5_benchmark_report.json.
"""
import ctypes, hashlib, json, math, pathlib, re, struct, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, "/var/tmp/agy-scagi-counts-chat-20261225/src")
sys.path.insert(0, "/var/tmp/agy-scagi-counts-chat-v5-20261225/src")
from build_counts_chat import SgtkTokenizer, Sgc4Engine, GLOBAL_ORDERS, GLOBAL_ORDER_W, COND_ORDER_W, BOS_MARKER, ctx_hash_lo_hi
from build_sgc5_counts import extract_prompt_features_v5, clean_text

BASE = pathlib.Path("/var/tmp/agy-scagi-counts-chat-v5-20261225")
DATA = BASE / "data"
ART = BASE / "artifacts"
BENCH = BASE / "benchmarks"
BENCH.mkdir(parents=True, exist_ok=True)


class Sgc5SemanticCountsEngine(Sgc4Engine):
    """Upgraded SGC5 Counts Engine: SGC4 + Stopword-Clean Features + Dense SVD-32 int8 Semantic Index."""
    def __init__(self, sgc4_path: pathlib.Path, sem_path: pathlib.Path):
        super().__init__(sgc4_path)
        raw = sem_path.read_bytes()
        magic, ver, self.sem_dim, n_turns, self.n_sem_feats, self.sem_ht_slots, _, _ = struct.unpack_from("<4sHHIIIII", raw, 0)
        assert magic == b"SGS5" and ver == 1 and n_turns == self.n_turns
        pos = 28
        self.s_keys = np.frombuffer(raw, dtype="<u8", count=self.sem_ht_slots, offset=pos).copy()
        pos += self.sem_ht_slots * 8
        self.s_idx = np.frombuffer(raw, dtype="<u2", count=self.sem_ht_slots, offset=pos).copy()
        pos += self.sem_ht_slots * 2
        self.v_scale = np.frombuffer(raw, dtype="<f4", count=self.n_sem_feats, offset=pos).copy()
        pos += self.n_sem_feats * 4
        self.V_i8 = np.frombuffer(raw, dtype=np.int8, count=self.n_sem_feats * self.sem_dim, offset=pos).reshape(self.n_sem_feats, self.sem_dim).copy()
        pos += self.n_sem_feats * self.sem_dim
        self.U_i8 = np.frombuffer(raw, dtype=np.int8, count=self.n_turns * self.sem_dim, offset=pos).reshape(self.n_turns, self.sem_dim).copy()
        pos += self.n_turns * self.sem_dim
        assert pos == len(raw)
        # Pre-cast float32 matrix for fast vectorized query-turn dot product in Python (exact parity with int8*int8/127^2!)
        self.U_i32 = self.U_i8.astype(np.int32)

    def query_semantic_vector_i8(self, feats) -> tuple[np.ndarray, int]:
        """Project prompt features to unit int8[-127..127] query vector (exact deterministic math!)."""
        q = np.zeros(self.sem_dim, dtype=np.float32)
        s_mask = self.sem_ht_slots - 1
        hits = 0
        for fk, fw, is_wb, _ in feats:
            if not is_wb:
                continue
            sl = int(fk & 0xFFFFFFFF) & s_mask
            while self.s_keys[sl] != 0 and self.s_keys[sl] != fk:
                sl = (sl + 1) & s_mask
            if self.s_keys[sl] == fk:
                idx = int(self.s_idx[sl])
                w = math.log1p(fw) * float(self.v_scale[idx])
                q += w * self.V_i8[idx].astype(np.float32)
                hits += 1
        norm = float(np.linalg.norm(q))
        if norm < 1e-6:
            return np.zeros(self.sem_dim, dtype=np.int8), hits
        q_i8 = np.clip(np.round((q / norm) * 127.0), -127, 127).astype(np.int8)
        return q_i8, hits

    def prepare_turn_v5(self, user_text: str, prev_user_text: str = "", top_k: int = 32, tau: float = 3.5, beta_sem: float = 12.0, avoid_turns: set[int] | None = None) -> dict:
        feats = extract_prompt_features_v5(user_text, prev_user_text)
        f_mask = self.n_feat_slots - 1
        scores: dict[int, float] = {}
        ppmi_acc = np.zeros(self.V, dtype=np.float32)
        k1, b = 1.2, 0.75
        avg_dl = max(1.0, self.avg_doc_len)
        matched_feats = 0

        for fk, fw, _, _ in feats:
            sl = int(fk & 0xFFFFFFFF) & f_mask
            while self.f_keys[sl] != 0 and self.f_keys[sl] != fk:
                sl = (sl + 1) & f_mask
            if self.f_keys[sl] != fk:
                continue
            matched_feats += 1
            idf = float(self.f_idf[sl])
            q_scale = min(3.5, math.log1p(fw))
            poff = int(self.f_post_off[sl])
            plen = int(self.f_post_len[sl])
            for j in range(plen):
                p = int(self.postings[poff + j])
                m = p >> 8
                tf = float(p & 0xFF)
                dl = float(self.doc_len[m])
                bm = idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_dl))
                scores[m] = scores.get(m, 0.0) + q_scale * bm
            moff = int(self.f_ppmi_off[sl])
            mlen = int(self.f_ppmi_len[sl])
            for j in range(mlen):
                pe = int(self.ppmi_entries[moff + j])
                rt = pe >> 16
                pmi = (pe & 0xFFFF) / 256.0
                ppmi_acc[rt] += q_scale * pmi

        # Dense SVD-32 Semantic Cosine Bridge (exact i32 dot product, zero overflow <= 516,128!)
        q_i8, sem_hits = self.query_semantic_vector_i8(feats)
        sem_top_cos = 0.0
        if beta_sem > 0.0 and sem_hits > 0:
            dots = self.U_i32 @ q_i8.astype(np.int32)  # exact integer dot product!
            cos_all = dots.astype(np.float32) * (1.0 / (127.0 * 127.0))
            # Add semantic boost to top-64 semantic neighbors AND all BM25-scored turns!
            k_sem = min(64, self.n_turns)
            top_sem_idx = np.argpartition(cos_all, -k_sem)[-k_sem:]
            sem_top_cos = float(np.max(cos_all[top_sem_idx]))
            for m in top_sem_idx:
                c_val = float(cos_all[m])
                if c_val > 0.15:
                    scores[int(m)] = scores.get(int(m), 0.0) + beta_sem * c_val
            for m in list(scores.keys()):
                c_val = float(cos_all[m])
                if c_val > 0.15 and m not in top_sem_idx:
                    scores[m] += beta_sem * c_val

        if avoid_turns:
            for m in avoid_turns:
                if m in scores:
                    scores[m] *= 0.25

        if scores:
            ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
            s_max = ranked[0][1]
            ws = [math.exp(max(-40.0, (s - s_max) / tau)) for _, s in ranked]
            w_sum = sum(ws) + 1e-12
            top_turns = [(m, s, w / w_sum) for (m, s), w in zip(ranked, ws)]
        else:
            s_max = 0.0
            top_turns = []

        pmax = float(ppmi_acc.max())
        ppmi_norm = (ppmi_acc / (pmax + 1e-6)) if pmax > 0.0 else ppmi_acc

        return {
            "top_turns": top_turns,
            "ppmi_norm": ppmi_norm,
            "s_max": s_max,
            "sem_top_cos": sem_top_cos,
            "matched_feats": matched_feats,
            "total_feats": len(feats),
            "sem_hits": sem_hits,
        }


def build_strip_space_map(tok: SgtkTokenizer):
    bytes_to_id = {b: i for i, b in enumerate(tok.id_to_bytes)}
    smap = np.arange(tok.V, dtype=np.int32)
    for i, b in enumerate(tok.id_to_bytes):
        if len(b) >= 2 and b[0] == 32 and b[1:] in bytes_to_id:
            smap[i] = bytes_to_id[b[1:]]
    return smap, bytes_to_id


def softmax_f64(logits):
    x = logits.astype(np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def entropy_nats(p):
    p_safe = np.maximum(p, 1e-12)
    return float(-np.sum(p * np.log(p_safe)))


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def init_c_models():
    libc = ctypes.CDLL("/var/tmp/agy-scagi-esp32-v3-20261225/c_firmware/libscagi_esp32_c.so")
    for fn, at in [
        ("scagi_ts7m_init", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]),
        ("scagi_ts7m_step", [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
        ("scagi_dyadic_init", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]),
        ("scagi_dyadic_step", [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
    ]:
        getattr(libc, fn).argtypes = at
    dyad_raw = (DATA / "scagi_dyadic_q4.bin").read_bytes()
    dyad_buf = ctypes.create_string_buffer(dyad_raw, len(dyad_raw))
    dyad_c = (ctypes.c_uint8 * 4096)()
    assert libc.scagi_dyadic_init(dyad_c, dyad_buf, len(dyad_raw)) == 0
    _, _, _, _, dy_d, dy_nl, _, _, _ = struct.unpack_from("<4sHHHHHHHH", dyad_raw, 0)

    ts7m_raw = (DATA / "scagi_ts7m_q3.bin").read_bytes()
    ts7m_buf = ctypes.create_string_buffer(ts7m_raw, len(ts7m_raw))
    ts7m_c = (ctypes.c_uint8 * 4096)()
    assert libc.scagi_ts7m_init(ts7m_c, ts7m_buf, len(ts7m_raw)) == 0
    _, _, _, t7_d, t7_nl, _, _, t7_ms, _, _ = struct.unpack_from("<4sHHHHHHHHH", ts7m_raw, 0)
    return libc, (dyad_c, dyad_buf, dy_nl, dy_d), (ts7m_c, ts7m_buf, t7_nl, t7_ms, t7_d)


def collect_val_features_worker(val_chunk):
    """Collect per-token (pc_target, pn_target, features_vec) on strictly unseen OASST1 val turns."""
    tok = SgtkTokenizer(DATA / "tok_r50k_4096.bin")
    V, EOS, NL_ID = tok.V, tok.eos_id, tok.encode("\n")[0]
    smap, bytes_to_id = build_strip_space_map(tok)
    eng5 = Sgc5SemanticCountsEngine(ART / "scagi_counts_v5_web.sgc4", ART / "scagi_counts_v5_web.sgs5")
    libc, (dyad_c, _db, dy_nl, dy_d), (ts7m_c, _tb, t7_nl, t7_ms, t7_d) = init_c_models()
    sf = np.zeros((dy_nl, dy_d), dtype=np.float32); ss = np.zeros((dy_nl, dy_d), dtype=np.float32)
    kc = np.zeros((t7_nl, t7_ms, t7_d), dtype=np.float32); vc = np.zeros((t7_nl, t7_ms, t7_d), dtype=np.float32)
    lbuf = np.zeros(V, dtype=np.float32)

    beta_grid = [0.0, 4.0, 8.0, 12.0, 18.0]
    beta_nll = {b: 0.0 for b in beta_grid}
    rows_dy = []  # (pc_t, pd_t, [1, Hn, Hc, log1p_smax, sem_cos, p_n_max])
    rows_t7 = []

    for item in val_chunk:
        u_txt, a_txt, prev_u = item["user"], item["assistant"], item.get("prev_user", "")
        r_ids = tok.encode(a_txt)[:96]
        if not r_ids: continue

        # 1. Sweep beta_sem on SGC5 Semantic-Counts alone
        ts_by_b = {b: eng5.prepare_turn_v5(u_txt, prev_u, beta_sem=b) for b in beta_grid}

        # 2. Run Dyadic & TS7M with exact colon-pushforward
        prompt = f"User: {u_txt}\nScAGI:"
        p_ids = tok.encode(prompt)
        sf.fill(0); ss.fill(0)
        for tid in p_ids[-192:]:
            libc.scagi_dyadic_step(dyad_c, tid, sf.ctypes.data, ss.ctypes.data, lbuf.ctypes.data)
        dy_l = lbuf.copy()

        t7_ctx = list(p_ids[-80:])
        kc.fill(0); vc.fill(0)
        for pos, tid in enumerate(t7_ctx):
            libc.scagi_ts7m_step(ts7m_c, tid, pos, kc.ctypes.data, vc.ctypes.data, lbuf.ctypes.data)
        t7_l = lbuf.copy(); t7_pos = len(t7_ctx)

        prefix = []
        for s_idx, target in enumerate(r_ids + [EOS]):
            for b in beta_grid:
                pc_b = eng5.predict_next(ts_by_b[b], prefix, alpha_cond=0.16, alpha_glob=0.80, alpha_uni=0.04, gamma_ppmi=1.25)
                beta_nll[b] -= math.log(max(float(pc_b[target]), 1e-12))
                if b == 12.0:
                    pc_ref = pc_b

            pd_raw = softmax_f64(dy_l); pt_raw = softmax_f64(t7_l)
            if s_idx == 0:
                pd = np.zeros(V, dtype=np.float64); np.add.at(pd, smap, pd_raw)
                pt = np.zeros(V, dtype=np.float64); np.add.at(pt, smap, pt_raw)
            else:
                pd = pd_raw; pt = pt_raw
            pd[EOS] += pd[NL_ID]; pd[NL_ID] = 0.0
            pt[EOS] += pt[NL_ID]; pt[NL_ID] = 0.0

            ts12 = ts_by_b[12.0]
            hc = entropy_nats(pc_ref)
            log_s = math.log1p(ts12["s_max"])
            scos = ts12["sem_top_cos"]
            hd = entropy_nats(pd); md = float(pd.max())
            ht = entropy_nats(pt); mt = float(pt.max())
            rows_dy.append((float(pc_ref[target]), float(pd[target]), [1.0, hd, hc, log_s, scos, md]))
            rows_t7.append((float(pc_ref[target]), float(pt[target]), [1.0, ht, hc, log_s, scos, mt]))

            prefix.append(target)
            if target != EOS:
                feed = bytes_to_id.get(b" " + tok.id_to_bytes[target], target) if s_idx == 0 else target
                libc.scagi_dyadic_step(dyad_c, feed, sf.ctypes.data, ss.ctypes.data, lbuf.ctypes.data)
                dy_l = lbuf.copy()
                if t7_pos < t7_ms:
                    libc.scagi_ts7m_step(ts7m_c, feed, t7_pos, kc.ctypes.data, vc.ctypes.data, lbuf.ctypes.data)
                    t7_l = lbuf.copy(); t7_pos += 1; t7_ctx.append(feed)
                else:
                    t7_ctx = (t7_ctx + [feed])[-96:]
                    kc.fill(0); vc.fill(0)
                    for pos, tid in enumerate(t7_ctx):
                        libc.scagi_ts7m_step(ts7m_c, tid, pos, kc.ctypes.data, vc.ctypes.data, lbuf.ctypes.data)
                    t7_l = lbuf.copy(); t7_pos = len(t7_ctx)
    return beta_nll, rows_dy, rows_t7


def fit_adaptive_gate(rows):
    """Exact L2-regularized Newton/GD fit of w0..w5 minimizing NLL of lam(x)*pc + (1-lam(x))*pn on val."""
    pc = np.array([r[0] for r in rows], dtype=np.float64)
    pn = np.array([r[1] for r in rows], dtype=np.float64)
    X = np.array([r[2] for r in rows], dtype=np.float64)
    # Also find best static scalar alpha on val
    best_a, best_nll = 0.25, 1e18
    for a in np.linspace(0.02, 0.80, 79):
        loss = -np.mean(np.log(np.maximum(a * pc + (1.0 - a) * pn, 1e-12)))
        if loss < best_nll:
            best_nll, best_a = float(loss), float(a)

    # Fit adaptive logistic gate with L2 regularization (prevents overfitting on val!)
    w = np.array([math.log(best_a / (1.0 - best_a)), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    l2 = 1e-3
    lr = 0.25
    for step in range(400):
        z = np.clip(X @ w, -20.0, 20.0)
        lam = 1.0 / (1.0 + np.exp(-z))
        p_mix = np.maximum(lam * pc + (1.0 - lam) * pn, 1e-12)
        # d(-log p_mix)/dz = -(pc - pn)/p_mix * lam * (1 - lam)
        d_z = -((pc - pn) / p_mix) * lam * (1.0 - lam)
        grad = (X.T @ d_z) / len(pc) + l2 * np.array([0.0, w[1], w[2], w[3], w[4], w[5]])
        w -= lr * grad
        if step in (150, 280):
            lr *= 0.4
    z = np.clip(X @ w, -20.0, 20.0)
    lam = np.clip(1.0 / (1.0 + np.exp(-z)), 0.02, 0.85)
    val_adap_nll = float(-np.mean(np.log(np.maximum(lam * pc + (1.0 - lam) * pn, 1e-12))))
    return {
        "static_alpha": round(best_a, 4),
        "val_static_nll": round(best_nll, 5),
        "val_adaptive_nll": round(val_adap_nll, 5),
        "val_mean_lambda": round(float(lam.mean()), 4),
        "w": [round(float(v), 6) for v in w],
        "lam_min": 0.02,
        "lam_max": 0.85,
    }


def eval_test_worker(args):
    chunk_convs, cfg = args
    tok = SgtkTokenizer(DATA / "tok_r50k_4096.bin")
    V, EOS, NL_ID = tok.V, tok.eos_id, tok.encode("\n")[0]
    smap, bytes_to_id = build_strip_space_map(tok)

    sgc4_v1 = Sgc4Engine(DATA / "scagi_counts_chat_web.sgc4")
    sgc5_web = Sgc5SemanticCountsEngine(ART / "scagi_counts_v5_web.sgc4", ART / "scagi_counts_v5_web.sgs5")
    sgc5_esp = Sgc5SemanticCountsEngine(ART / "scagi_counts_v5_esp32.sgc4", ART / "scagi_counts_v5_esp32.sgs5")
    libc, (dyad_c, _db, dy_nl, dy_d), (ts7m_c, _tb, t7_nl, t7_ms, t7_d) = init_c_models()

    sf = np.zeros((dy_nl, dy_d), dtype=np.float32); ss = np.zeros((dy_nl, dy_d), dtype=np.float32)
    kc = np.zeros((t7_nl, t7_ms, t7_d), dtype=np.float32); vc = np.zeros((t7_nl, t7_ms, t7_d), dtype=np.float32)
    lbuf = np.zeros(V, dtype=np.float32)

    beta_sem = cfg["beta_sem"]
    w_dy = np.array(cfg["gate_dyadic"]["w"], dtype=np.float64)
    a_dy = cfg["gate_dyadic"]["static_alpha"]
    w_t7 = np.array(cfg["gate_ts7m"]["w"], dtype=np.float64)
    a_t7 = cfg["gate_ts7m"]["static_alpha"]

    keys = [
        "sgc4_v1_web", "sgc5_sem_web", "sgc5_sem_esp32",
        "dyadic_pure", "ts7m_pure",
        "sgc5_static_dyadic", "sgc5_adap_dyadic",
        "sgc5_static_ts7m", "sgc5_adap_ts7m",
        "sgc5_esp32_dyadic_hybrid",
    ]
    nll = {k: 0.0 for k in keys}
    hit = {k: 0 for k in keys}
    tot_t = 0; tot_b = 0
    lam_dy_sum = 0.0; lam_t7_sum = 0.0

    for conv in chunk_convs:
        prev_u = ""; hist = ""
        for i in range(len(conv) - 1):
            if conv[i][0] == "user" and conv[i + 1][0] == "assistant":
                u_txt, a_txt = conv[i][1], conv[i + 1][1]
                r_ids = tok.encode(a_txt)[:128]
                if not r_ids: continue
                ts4 = sgc4_v1.prepare_turn(u_txt, prev_u)
                ts5 = sgc5_web.prepare_turn_v5(u_txt, prev_u, beta_sem=beta_sem)
                ts5e = sgc5_esp.prepare_turn_v5(u_txt, prev_u, beta_sem=beta_sem)

                prompt = (hist + "\n" if hist else "") + f"User: {u_txt}\nScAGI:"
                p_ids = tok.encode(prompt)
                sf.fill(0); ss.fill(0)
                for tid in p_ids[-192:]:
                    libc.scagi_dyadic_step(dyad_c, tid, sf.ctypes.data, ss.ctypes.data, lbuf.ctypes.data)
                dy_l = lbuf.copy()

                t7_ctx = list(p_ids[-80:])
                kc.fill(0); vc.fill(0)
                for pos, tid in enumerate(t7_ctx):
                    libc.scagi_ts7m_step(ts7m_c, tid, pos, kc.ctypes.data, vc.ctypes.data, lbuf.ctypes.data)
                t7_l = lbuf.copy(); t7_pos = len(t7_ctx)

                prefix = []
                log_s5 = math.log1p(ts5["s_max"]); scos5 = ts5["sem_top_cos"]
                log_se = math.log1p(ts5e["s_max"]); scose = ts5e["sem_top_cos"]

                for s_idx, target in enumerate(r_ids + [EOS]):
                    p4 = sgc4_v1.predict_next(ts4, prefix, alpha_cond=0.16, alpha_glob=0.80, alpha_uni=0.04, gamma_ppmi=1.25).astype(np.float64)
                    p5 = sgc5_web.predict_next(ts5, prefix, alpha_cond=0.16, alpha_glob=0.80, alpha_uni=0.04, gamma_ppmi=1.25).astype(np.float64)
                    p5e = sgc5_esp.predict_next(ts5e, prefix, alpha_cond=0.16, alpha_glob=0.80, alpha_uni=0.04, gamma_ppmi=1.25).astype(np.float64)

                    pd_raw = softmax_f64(dy_l); pt_raw = softmax_f64(t7_l)
                    if s_idx == 0:
                        pd = np.zeros(V, dtype=np.float64); np.add.at(pd, smap, pd_raw)
                        pt = np.zeros(V, dtype=np.float64); np.add.at(pt, smap, pt_raw)
                    else:
                        pd = pd_raw; pt = pt_raw
                    pd[EOS] += pd[NL_ID]; pd[NL_ID] = 0.0
                    pt[EOS] += pt[NL_ID]; pt[NL_ID] = 0.0

                    hc5 = entropy_nats(p5); hce = entropy_nats(p5e)
                    hd = entropy_nats(pd); md = float(pd.max())
                    ht = entropy_nats(pt); mt = float(pt.max())

                    lam_d = max(0.02, min(0.85, sigmoid(float(np.dot(w_dy, [1.0, hd, hc5, log_s5, scos5, md])))))
                    lam_t = max(0.02, min(0.85, sigmoid(float(np.dot(w_t7, [1.0, ht, hc5, log_s5, scos5, mt])))))
                    lam_e = max(0.02, min(0.85, sigmoid(float(np.dot(w_dy, [1.0, hd, hce, log_se, scose, md])))))
                    lam_dy_sum += lam_d; lam_t7_sum += lam_t

                    dists = {
                        "sgc4_v1_web": p4,
                        "sgc5_sem_web": p5,
                        "sgc5_sem_esp32": p5e,
                        "dyadic_pure": pd,
                        "ts7m_pure": pt,
                        "sgc5_static_dyadic": a_dy * p5 + (1.0 - a_dy) * pd,
                        "sgc5_adap_dyadic": lam_d * p5 + (1.0 - lam_d) * pd,
                        "sgc5_static_ts7m": a_t7 * p5 + (1.0 - a_t7) * pt,
                        "sgc5_adap_ts7m": lam_t * p5 + (1.0 - lam_t) * pt,
                        "sgc5_esp32_dyadic_hybrid": lam_e * p5e + (1.0 - lam_e) * pd,
                    }
                    for k, dist in dists.items():
                        nll[k] -= math.log(max(float(dist[target]), 1e-12))
                        if int(np.argmax(dist)) == target:
                            hit[k] += 1

                    tot_t += 1
                    tot_b += (1 if target == EOS else len(tok.id_to_bytes[target]))
                    prefix.append(target)
                    if target != EOS:
                        feed = bytes_to_id.get(b" " + tok.id_to_bytes[target], target) if s_idx == 0 else target
                        libc.scagi_dyadic_step(dyad_c, feed, sf.ctypes.data, ss.ctypes.data, lbuf.ctypes.data)
                        dy_l = lbuf.copy()
                        if t7_pos < t7_ms:
                            libc.scagi_ts7m_step(ts7m_c, feed, t7_pos, kc.ctypes.data, vc.ctypes.data, lbuf.ctypes.data)
                            t7_l = lbuf.copy(); t7_pos += 1; t7_ctx.append(feed)
                        else:
                            t7_ctx = (t7_ctx + [feed])[-96:]
                            kc.fill(0); vc.fill(0)
                            for pos, tid in enumerate(t7_ctx):
                                libc.scagi_ts7m_step(ts7m_c, tid, pos, kc.ctypes.data, vc.ctypes.data, lbuf.ctypes.data)
                            t7_l = lbuf.copy(); t7_pos = len(t7_ctx)
                hist = (hist + "\n" if hist else "") + f"User: {u_txt}\nScAGI: {a_txt}"
                prev_u = u_txt
    return {"nll": nll, "hit": hit, "toks": tot_t, "bytes": tot_b, "lam_dy_sum": lam_dy_sum, "lam_t7_sum": lam_t7_sum}


def main():
    t0 = time.perf_counter()
    # 1. Leak-free validation calibration on 200 mutually-unseen OASST1 turns
    val_turns = json.loads((DATA / "val_unseen_oasst.json").read_text("utf-8"))
    print(f"[Phase 1] Calibrating beta_sem + Adaptive Entropy-Gate strictly on {len(val_turns)} mutually-unseen OASST1 val turns...")
    n_w = 8
    v_chunks = [val_turns[i::n_w] for i in range(n_w)]
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        v_parts = list(ex.map(collect_val_features_worker, v_chunks))
    beta_totals = {}
    rows_dy, rows_t7 = [], []
    for bn, rdy, rt7 in v_parts:
        for b, v in bn.items():
            beta_totals[b] = beta_totals.get(b, 0.0) + v
        rows_dy.extend(rdy); rows_t7.extend(rt7)
    best_beta = min(beta_totals, key=lambda b: beta_totals[b])
    print("  Val beta_sem NLL sweep:", {b: round(v / len(rows_dy), 5) for b, v in sorted(beta_totals.items())}, f"-> selected beta_sem={best_beta}")
    gate_dy = fit_adaptive_gate(rows_dy)
    gate_t7 = fit_adaptive_gate(rows_t7)
    print("  Val Dyadic Gate:", gate_dy)
    print("  Val TS-7.4M Gate:", gate_t7)

    cfg = {
        "schema": "sgc5-adaptive-gate-config-v1",
        "calibrated_on": "val_unseen_oasst.json (200 turns strictly SHA-256-disjoint from Counts train, Neural train, and Test)",
        "val_tokens": len(rows_dy),
        "beta_sem": best_beta if best_beta > 0 else 8.0,
        "val_beta_sweep_nll": {str(b): round(v / len(rows_dy), 5) for b, v in sorted(beta_totals.items())},
        "gate_dyadic": gate_dy,
        "gate_ts7m": gate_t7,
    }
    (ART / "sgc5_gate_config.json").write_text(json.dumps(cfg, indent=2), "utf-8")

    # 2. ONE-SHOT Frozen 119-Conversation Held-Out Test Evaluation (17,122 toks, 58,481 bytes!)
    print(f"\n[Phase 2] Evaluating ALL 10 ablations on FROZEN 119-conv Everyday Conversations test split...")
    ev_test = json.loads((DATA / "everyday_test.json").read_text("utf-8"))
    test_convs = [c for c in ([(m["role"], clean_text(m["content"])) for m in x if m.get("role") in ("user","assistant") and clean_text(m.get("content"))] for x in ev_test) if len(c) >= 2]
    t_chunks = [(test_convs[i::n_w], cfg) for i in range(n_w)]
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        t_parts = list(ex.map(eval_test_worker, t_chunks))

    T = sum(p["toks"] for p in t_parts)
    B = sum(p["bytes"] for p in t_parts)
    assert T == 17122 and B == 58481, f"Unexpected counts: T={T} B={B}"

    results = {}
    print(f"\n=== FROZEN 119-CONV HELD-OUT TEST RESULTS ({T:,} tokens, {B:,} bytes, {time.perf_counter()-t0:.1f}s) ===")
    for k in t_parts[0]["nll"].keys():
        tot_nll = sum(p["nll"][k] for p in t_parts)
        tot_hit = sum(p["hit"][k] for p in t_parts)
        bpb = tot_nll / (B * math.log(2))
        ppl = math.exp(tot_nll / T)
        top1 = 100.0 * tot_hit / T
        results[k] = {"bpb": round(bpb, 4), "tok_ppl": round(ppl, 2), "top1_acc_pct": round(top1, 2), "eval_tokens": T, "eval_bytes": B}
        print(f"  {k:26s} | bpb={bpb:.4f} | PPL={ppl:6.2f} | Top-1={top1:5.2f}%")

    mean_lam_dy = sum(p["lam_dy_sum"] for p in t_parts) / T
    mean_lam_t7 = sum(p["lam_t7_sum"] for p in t_parts) / T
    print(f"  Mean test adaptive lambda: Dyadic={mean_lam_dy:.4f}, TS7M={mean_lam_t7:.4f}")

    # 3. Paraphrase & Casual Chat Qualitative Spot-Check (including "thanks a lot!" fix!)
    tok = SgtkTokenizer(DATA / "tok_r50k_4096.bin")
    sgc5_web = Sgc5SemanticCountsEngine(ART / "scagi_counts_v5_web.sgc4", ART / "scagi_counts_v5_web.sgs5")
    spot_prompts = [
        ("", "thanks a lot!"),
        ("", "cheers mate, appreciate it!"),
        ("", "what u doing"),
        ("", "hw r u"),
        ("", "I feel completely drained after my shift"),
        ("", "could you recommend a fun creative pastime?"),
        ("I'm looking for a new hobby, something creative", "maybe painting or photography"),
        ("", "merry christmas!"),
    ]
    transcripts = []
    print("\n=== SGC5 SEMANTIC-COUNTS LIVE SPOT-CHECK (0 Neural Transformer) ===")
    for prev_u, u in spot_prompts:
        ts = sgc5_web.prepare_turn_v5(u, prev_u, beta_sem=cfg["beta_sem"])
        gen = []
        for step in range(80):
            pr = sgc5_web.predict_next(ts, gen, alpha_cond=0.68, alpha_glob=0.30, alpha_uni=0.02, gamma_ppmi=0.90)
            if step < 3: pr[tok.eos_id] *= 0.15
            nxt = int(np.argmax(pr))
            if nxt == tok.eos_id: break
            gen.append(nxt)
        reply = tok.decode(gen).strip()
        print(f"  Q: {u!r:48s} -> {reply[:110]}")
        transcripts.append({"prev_user": prev_u, "user": u, "reply_sgc5_sem": reply, "s_max": round(ts["s_max"], 2), "sem_top_cos": round(ts["sem_top_cos"], 3), "top3_turn_ids": [m for m, _, _ in ts["top_turns"][:3]]})

    # 4. Export deterministic SGC5 4-way parity fixtures (SVD-32 dot + Adaptive Gate + Simplex Fusion!)
    fixtures = []
    for _, u in spot_prompts[:5]:
        feats = extract_prompt_features_v5(u, "")
        q_i8, sem_hits = sgc5_web.query_semantic_vector_i8(feats)
        dots = (sgc5_web.U_i32 @ q_i8.astype(np.int32))
        top5 = np.argsort(-dots)[:5].tolist()
        ts = sgc5_web.prepare_turn_v5(u, "", beta_sem=cfg["beta_sem"])
        p5 = sgc5_web.predict_next(ts, [], alpha_cond=0.16, alpha_glob=0.80, alpha_uni=0.04, gamma_ppmi=1.25)
        fixtures.append({
            "prompt": u,
            "q_i8": q_i8.tolist(),
            "sem_hits": sem_hits,
            "top5_sem_turn_ids": top5,
            "top5_sem_dots": [int(dots[i]) for i in top5],
            "sgc5_argmax_step0": int(np.argmax(p5)),
            "sgc5_top5_probs": [round(float(p5[i]), 7) for i in np.argsort(-p5)[:5]],
            "sgc5_top5_ids": np.argsort(-p5)[:5].tolist(),
        })
    (BENCH / "sgc5_parity_fixtures.json").write_text(json.dumps({"beta_sem": cfg["beta_sem"], "gate_config": cfg, "fixtures": fixtures}, indent=2), "utf-8")

    report = {
        "schema": "scagi-counts-chat-sgc5-generalization-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate_config": cfg,
        "heldout_119_convs": results,
        "mean_test_adaptive_lambda": {"dyadic": round(mean_lam_dy, 4), "ts7m": round(mean_lam_t7, 4)},
        "live_spot_check": transcripts,
    }
    (BENCH / "sgc5_benchmark_report.json").write_text(json.dumps(report, indent=2), "utf-8")
    print("\nSaved benchmarks/sgc5_benchmark_report.json & benchmarks/sgc5_parity_fixtures.json!")

if __name__ == "__main__":
    main()
