#include <stdint.h>
#include <stddef.h>

uint64_t sgc7_alpha_encode_slot(uint64_t raw_sym, uint64_t slot_idx, uint64_t max_slots) {
    if (raw_sym < 1024) return raw_sym;
    if (max_slots > 64 || slot_idx >= max_slots) return 0;
    return 1024 + slot_idx;
}

uint64_t sgc7_alpha_decode_slot(uint64_t canon_sym, uint64_t orig_sym, uint64_t max_slots) {
    if (canon_sym < 1024) return canon_sym;
    if (max_slots > 64 || canon_sym >= 1024 + max_slots) return 0;
    return orig_sym;
}

uint64_t sgc7_pos_valid_512(uint64_t pos, uint64_t max_seq) {
    return (max_seq == 512 && pos < 512) ? 1 : 0;
}

uint64_t sgc7_gate_clamp_milli(uint64_t g_mlp_m, uint64_t g_ep_m) {
    if (g_mlp_m > 2500 || g_ep_m > 2500) return 2500;
    uint64_t s = g_mlp_m + g_ep_m;
    return s > 2500 ? 2500 : s;
}

uint64_t sgc7_sparse_boost_guarded(uint64_t g_tot_m, uint64_t llr_q, uint64_t counts_enabled) {
    if (counts_enabled == 0 || g_tot_m > 2500 || llr_q > 255) return 0;
    uint64_t llr_m = (llr_q * 8000ULL) / 255ULL;
    return (g_tot_m * llr_m) / 1000ULL;
}

uint64_t sgc7_check_tid_valid(uint64_t tid, uint64_t vocab) {
    return (vocab == 4096 && tid < 4096) ? 1 : 0;
}

uint64_t sgc7_episodic_mix_milli(uint64_t p_base_m, uint64_t p_ep_m, uint64_t alpha_m) {
    if (p_base_m > 1000000 || p_ep_m > 1000000 || alpha_m > 920) return 0;
    return ((1000ULL - alpha_m) * p_base_m + alpha_m * p_ep_m) / 1000ULL;
}

uint64_t sgc7_episodic_slot_disjoint(uint64_t base_n, uint64_t ep_idx, uint64_t ep_cap) {
    if (base_n > 1000000 || ep_cap > 256 || ep_idx >= ep_cap) return 0;
    return base_n + ep_idx;
}

uint64_t sgc7_dyadic_ema_milli(uint64_t s_prev_m, uint64_t u_m, uint64_t alpha_m) {
    if (s_prev_m > 1000000 || u_m > 1000000 || alpha_m > 995) return 0;
    return (alpha_m * s_prev_m + (1000ULL - alpha_m) * u_m) / 1000ULL;
}

uint64_t sgc7_q4_row_bytes(uint64_t cols) {
    if (cols == 0 || cols > 16384 || (cols % 32) != 0) return 0;
    return (cols / 32) * 18;
}

uint64_t sgc7_alpha_canon_stream(const uint64_t in_syms[32], uint64_t out_canon[32], uint64_t inv_table[32], uint64_t n) {
    size_t len = n > 32 ? 32 : (size_t)n;
    size_t n_slots = 0;
    for (size_t i = 0; i < len; i++) {
        uint64_t sym = in_syms[i];
        if (sym < 1024) {
            out_canon[i] = sym;
        } else {
            size_t found = 32;
            for (size_t j = 0; j < n_slots; j++) {
                if (inv_table[j] == sym && found == 32) found = j;
            }
            if (found < 32) {
                out_canon[i] = sgc7_alpha_encode_slot(sym, (uint64_t)found, 32);
            } else if (n_slots < 32) {
                inv_table[n_slots] = sym;
                out_canon[i] = sgc7_alpha_encode_slot(sym, (uint64_t)n_slots, 32);
                n_slots++;
            } else {
                out_canon[i] = 0;
            }
        }
    }
    return (uint64_t)n_slots;
}

uint64_t sgc7_alpha_decanon_stream(const uint64_t canon_syms[32], const uint64_t inv_table[32], uint64_t n_slots, uint64_t out_syms[32], uint64_t n) {
    size_t len = n > 32 ? 32 : (size_t)n;
    uint64_t max_s = n_slots > 32 ? 32 : n_slots;
    for (size_t i = 0; i < len; i++) {
        uint64_t c = canon_syms[i];
        if (c < 1024) out_syms[i] = c;
        else if (c < 1024 + max_s) out_syms[i] = sgc7_alpha_decode_slot(c, inv_table[c - 1024], max_s);
        else out_syms[i] = 0;
    }
    return (uint64_t)len;
}

uint64_t sgc7_fuse_sparse_step_guarded(uint64_t logits_m[4096], const uint64_t cnt_ids[16], const uint64_t cnt_llr_q[16], uint64_t g_mlp_m, uint64_t g_ep_m, uint64_t counts_enabled) {
    if (counts_enabled == 0) return 0;
    uint64_t g_tot = sgc7_gate_clamp_milli(g_mlp_m, g_ep_m);
    uint64_t applied = 0;
    for (size_t k = 0; k < 16; k++) {
        uint64_t tid = cnt_ids[k], lq = cnt_llr_q[k];
        if (tid < 4096 && lq <= 255 && lq > 0) {
            uint64_t boost = sgc7_sparse_boost_guarded(g_tot, lq, counts_enabled);
            if (logits_m[tid] <= 1000000000ULL) {
                logits_m[tid] += boost;
                if (applied < 16) applied++;
            }
        }
    }
    return applied;
}
