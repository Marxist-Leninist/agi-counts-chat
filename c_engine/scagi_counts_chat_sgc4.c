/* SPDX-License-Identifier: MIT
 * ScAGI-Counts-Chat (SGC4) — Pure Zero-Matmul Portable C11 Engine
 * Runs directly on scagi_counts_chat_web.sgc4 and scagi_counts_chat_esp32.sgc4
 * with ZERO neural weights, ZERO matrix multiplications, and bit-parity with
 * Python reference, Pure Rattle (-O3 --no-fallback), and Browser JS.
 */
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define SGC4_BOS_MARKER 65535u

static inline uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static inline uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t rd_u64(const uint8_t *p) {
    return (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32);
}
static inline float rd_f32(const uint8_t *p) {
    uint32_t u = rd_u32(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static uint64_t ctx_hash64(uint32_t order, const uint16_t *toks, int32_t len, uint32_t *out_h1) {
    uint32_t h1 = 2166136261u;
    uint32_t h2 = 33554467u;
    h1 = (h1 ^ order) * 16777619u;
    h2 = (h2 ^ (order * 131u)) * 2246822519u;
    for (int32_t i = 0; i < len; i++) {
        uint32_t t = toks[i];
        uint32_t lo = t & 0xFFu;
        uint32_t hi = (t >> 8) & 0xFFu;
        h1 = (h1 ^ lo) * 16777619u;
        h1 = (h1 ^ hi) * 16777619u;
        h2 = (h2 ^ hi) * 2246822519u;
        h2 = (h2 ^ lo) * 2246822519u;
    }
    uint64_t k64 = ((uint64_t)h2 << 32) | (uint64_t)h1;
    if (k64 == 0) { k64 = 1; h1 = 1; }
    *out_h1 = h1;
    return k64;
}

int32_t sgc4_predict_step(
    const uint8_t *buf, size_t buf_len,
    const uint64_t *feat_keys, const float *feat_weights, int32_t n_feats,
    const uint16_t *reply_prefix, int32_t prefix_len,
    float alpha_cond, float alpha_glob, float alpha_uni, float gamma_ppmi,
    float *out_probs, float *out_s_max, int32_t *out_top3_turns
) {
    if (!buf || buf_len < 48 || !out_probs) return -1;
    if (buf[0] != 'S' || buf[1] != 'G' || buf[2] != 'C' || buf[3] != '4') return -2;

    uint32_t V = rd_u16(buf + 6);
    uint32_t EOS = rd_u16(buf + 8);
    uint32_t n_global = rd_u32(buf + 16);
    uint32_t n_feat = rd_u32(buf + 20);
    uint32_t n_turns = rd_u32(buf + 24);
    uint32_t n_post = rd_u32(buf + 28);
    uint32_t n_rtoks = rd_u32(buf + 32);
    uint32_t n_ppmi = rd_u32(buf + 36);
    double avg_dl = (double)rd_u32(buf + 40) / 256.0;
    if (avg_dl < 1.0) avg_dl = 1.0;

    size_t off_uni = 48;
    size_t off_glob = off_uni + (size_t)V * 4;
    size_t off_feat = off_glob + (size_t)n_global * 20;
    size_t off_post = off_feat + (size_t)n_feat * 24;
    size_t off_ppmi = off_post + (size_t)n_post * 4;
    size_t off_meta = off_ppmi + (size_t)n_ppmi * 4;
    size_t off_rtok = off_meta + (size_t)n_turns * 8;
    if (off_rtok + (size_t)n_rtoks * 2 > buf_len) return -3;

    /* 1. Sparse BM25 pure-count turn scoring + Cross-Turn PPMI accumulation */
    double *scores = (double *)calloc(n_turns, sizeof(double));
    float *ppmi_acc = (float *)calloc(V, sizeof(float));
    float *p_glob = (float *)calloc(V, sizeof(float));
    float *p_cond = (float *)calloc(V, sizeof(float));
    if (!scores || !ppmi_acc || !p_glob || !p_cond) {
        free(scores); free(ppmi_acc); free(p_glob); free(p_cond); return -4;
    }

    uint32_t f_mask = n_feat - 1u;
    for (int32_t fi = 0; fi < n_feats; fi++) {
        uint64_t fk = feat_keys[fi];
        double qw = (double)feat_weights[fi];
        uint32_t slot = (uint32_t)(fk & 0xFFFFFFFFull) & f_mask;
        int32_t found = -1;
        for (uint32_t pr = 0; pr < n_feat; pr++) {
            const uint8_t *sp = buf + off_feat + (size_t)slot * 24;
            uint64_t kh = rd_u64(sp);
            if (kh == 0) break;
            if (kh == fk) { found = (int32_t)slot; break; }
            slot = (slot + 1u) & f_mask;
        }
        if (found < 0) continue;
        const uint8_t *sp = buf + off_feat + (size_t)found * 24;
        double idf = (double)rd_u16(sp + 8) / 256.0;
        uint32_t plen = rd_u16(sp + 10);
        uint32_t poff = rd_u32(sp + 12);
        uint32_t mlen = rd_u16(sp + 16);
        uint32_t moff = rd_u32(sp + 20);

        for (uint32_t idx = 0; idx < plen; idx++) {
            uint32_t packed = rd_u32(buf + off_post + (size_t)(poff + idx) * 4);
            uint32_t m = packed & 0xFFFFFFu;
            double tf = (double)(packed >> 24);
            double dl = (double)rd_u16(buf + off_meta + (size_t)m * 8 + 6);
            double bm25 = idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * dl / avg_dl));
            scores[m] += qw * bm25;
        }
        for (uint32_t idx = 0; idx < mlen; idx++) {
            uint32_t packed = rd_u32(buf + off_ppmi + (size_t)(moff + idx) * 4);
            uint32_t rtok = packed & 0xFFFFu;
            float pq = (float)(packed >> 16) / 256.0f;
            if (rtok < V) ppmi_acc[rtok] += (float)(qw * idf) * pq;
        }
    }

    /* Select Top-32 BM25 turns */
    int32_t top_m[32];
    double top_s[32];
    int32_t n_top = 0;
    for (uint32_t m = 0; m < n_turns; m++) {
        double sc = scores[m];
        if (sc <= 0.0) continue;
        if (n_top < 32 || sc > top_s[n_top - 1]) {
            int32_t ins = (n_top < 32) ? n_top++ : 31;
            while (ins > 0 && (sc > top_s[ins - 1] || (sc == top_s[ins - 1] && (int32_t)m < top_m[ins - 1]))) {
                top_s[ins] = top_s[ins - 1];
                top_m[ins] = top_m[ins - 1];
                ins--;
            }
            top_s[ins] = sc;
            top_m[ins] = (int32_t)m;
        }
    }
    double s_max = (n_top > 0) ? top_s[0] : 0.0;
    if (out_s_max) *out_s_max = (float)s_max;
    if (out_top3_turns) {
        for (int i = 0; i < 3; i++) out_top3_turns[i] = (i < n_top) ? top_m[i] : -1;
    }

    double top_w[32];
    double esum = 1e-12;
    for (int i = 0; i < n_top; i++) {
        double d = (top_s[i] - s_max) / 3.5;
        if (d < -40.0) d = -40.0;
        top_w[i] = exp(d);
        esum += top_w[i];
    }
    for (int i = 0; i < n_top; i++) top_w[i] /= esum;

    float pmax = 0.0f;
    for (uint32_t i = 0; i < V; i++) if (ppmi_acc[i] > pmax) pmax = ppmi_acc[i];
    if (pmax > 0.0f) {
        float inv = 1.0f / (pmax + 1e-6f);
        for (uint32_t i = 0; i < V; i++) ppmi_acc[i] *= inv;
    }

    /* 2. Global suffix orders 1..8 */
    uint16_t seq[256];
    int32_t seq_len = (prefix_len > 250) ? 250 : prefix_len;
    seq[0] = (uint16_t)SGC4_BOS_MARKER;
    for (int32_t i = 0; i < seq_len; i++) seq[i + 1] = reply_prefix[prefix_len - seq_len + i];
    seq_len += 1;

    static const int32_t ORDERS[7] = {1, 2, 3, 4, 5, 6, 8};
    static const float ORDER_W[7] = {0.08f, 0.22f, 0.42f, 0.65f, 0.90f, 1.20f, 1.60f};
    static const float COND_W[9] = {0.06f, 0.45f, 2.20f, 7.50f, 18.0f, 36.0f, 65.0f, 110.0f, 180.0f};

    uint32_t g_mask = n_global - 1u;
    float tot_gw = 0.0f;
    for (int oi = 0; oi < 7; oi++) {
        int32_t o = ORDERS[oi];
        if (seq_len < o) continue;
        uint32_t h1 = 0;
        uint64_t k64 = ctx_hash64((uint32_t)o, seq + (seq_len - o), o, &h1);
        uint32_t slot = h1 & g_mask;
        int32_t found = -1;
        for (uint32_t pr = 0; pr < n_global; pr++) {
            const uint8_t *sp = buf + off_glob + (size_t)slot * 20;
            uint64_t kh = rd_u64(sp);
            if (kh == 0) break;
            if (kh == k64) { found = (int32_t)slot; break; }
            slot = (slot + 1u) & g_mask;
        }
        if (found < 0) continue;
        float ow = ORDER_W[oi];
        tot_gw += ow;
        const uint8_t *sp = buf + off_glob + (size_t)found * 20;
        for (int j = 0; j < 4; j++) {
            uint8_t q = sp[16 + j];
            if (q > 0) {
                uint16_t tid = rd_u16(sp + 8 + j * 2);
                if (tid < V) p_glob[tid] += ow * ((float)q / 255.0f);
            }
        }
    }
    float gsum = 0.0f;
    if (tot_gw > 0.0f) {
        float invg = 1.0f / tot_gw;
        for (uint32_t i = 0; i < V; i++) { p_glob[i] *= invg; gsum += p_glob[i]; }
    }
    float rem = (1.0f - gsum > 0.0f) ? (1.0f - gsum) : 0.0f;
    for (uint32_t i = 0; i < V; i++) p_glob[i] += rem * rd_f32(buf + off_uni + (size_t)i * 4);

    /* 3. Prompt-conditioned Top-32 dynamic conditional n-gram counts */
    float eff_cond = 0.0f;
    if (n_top > 0) {
        float conf = (float)(1.0 / (1.0 + exp(-(s_max - 14.0) / 8.0)));
        for (int ti = 0; ti < n_top; ti++) {
            uint32_t m = (uint32_t)top_m[ti];
            float wm = (float)top_w[ti];
            const uint8_t *mp = buf + off_meta + (size_t)m * 8;
            uint32_t roff = rd_u32(mp);
            uint32_t rlen = rd_u16(mp + 4);
            float base_v = wm * COND_W[0] / (rlen > 0 ? (float)rlen : 1.0f);
            for (uint32_t pi = 0; pi < rlen; pi++) {
                uint16_t rt = rd_u16(buf + off_rtok + (size_t)(roff + pi) * 2);
                if (rt < V) p_cond[rt] += base_v;
            }
            if (prefix_len == 0) {
                if (rlen > 0) {
                    uint16_t rt0 = rd_u16(buf + off_rtok + (size_t)roff * 2);
                    if (rt0 < V) p_cond[rt0] += wm * 4.5f;
                }
            } else {
                for (uint32_t pi = 1; pi <= rlen + 1; pi++) {
                    int32_t mlen = 0;
                    while (mlen < 8 && mlen < seq_len && mlen < (int32_t)pi) {
                        uint16_t src_tok = (pi - 1u - (uint32_t)mlen == 0u)
                            ? (uint16_t)SGC4_BOS_MARKER
                            : rd_u16(buf + off_rtok + (size_t)(roff + pi - 2u - (uint32_t)mlen) * 2);
                        if (src_tok != seq[seq_len - 1 - mlen]) break;
                        mlen++;
                    }
                    if (mlen > 0) {
                        uint16_t nxt_tok = (pi == rlen + 1u)
                            ? (uint16_t)EOS
                            : rd_u16(buf + off_rtok + (size_t)(roff + pi - 1u) * 2);
                        float pos_b = ((int32_t)pi == seq_len) ? 1.45f : 1.0f;
                        if (nxt_tok < V) p_cond[nxt_tok] += wm * COND_W[mlen] * pos_b;
                    }
                }
            }
        }
        float csum = 0.0f;
        for (uint32_t i = 0; i < V; i++) csum += p_cond[i];
        if (csum > 0.0f) {
            float invc = 1.0f / csum;
            for (uint32_t i = 0; i < V; i++) p_cond[i] *= invc;
            eff_cond = alpha_cond * conf;
        }
    }

    /* 4. Blend simplex + Cross-Turn PPMI Bayes boost */
    float rem_w = 1.0f - eff_cond;
    float w_glob = rem_w * (alpha_glob / (alpha_glob + alpha_uni));
    float w_uni = rem_w * (alpha_uni / (alpha_glob + alpha_uni));
    double psum = 0.0;
    for (uint32_t i = 0; i < V; i++) {
        float u = rd_f32(buf + off_uni + (size_t)i * 4);
        double v = (double)eff_cond * (double)p_cond[i] + (double)w_glob * (double)p_glob[i] + (double)w_uni * (double)u;
        if (gamma_ppmi > 0.0f) v *= exp((double)gamma_ppmi * (double)ppmi_acc[i]);
        if (v < 1e-12) v = 1e-12;
        out_probs[i] = (float)v;
        psum += v;
    }
    float invp = (float)(1.0 / psum);
    for (uint32_t i = 0; i < V; i++) out_probs[i] *= invp;

    free(scores); free(ppmi_acc); free(p_glob); free(p_cond);
    return 0;
}
