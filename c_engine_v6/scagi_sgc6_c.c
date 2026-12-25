#include <stdint.h>
#include <stddef.h>

uint64_t sgc6_gate_clamp_milli(uint64_t g_mlp_m, uint64_t g_ep_m) {
    if (g_mlp_m > 2500 || g_ep_m > 2500) return 2500;
    uint64_t s = g_mlp_m + g_ep_m;
    return s > 2500 ? 2500 : s;
}

uint64_t sgc6_sparse_boost_milli(uint64_t g_tot_m, uint64_t llr_q) {
    if (g_tot_m > 2500 || llr_q > 255) return 0;
    uint64_t llr_m = (llr_q * 8000ULL) / 255ULL;
    return (g_tot_m * llr_m) / 1000ULL;
}

uint64_t sgc6_check_tid_valid(uint64_t tid, uint64_t vocab) {
    return (vocab == 4096ULL && tid < 4096ULL) ? 1ULL : 0ULL;
}

uint64_t sgc6_episodic_mix_milli(uint64_t p_base_m, uint64_t p_ep_m, uint64_t alpha_m) {
    if (p_base_m > 1000000ULL || p_ep_m > 1000000ULL || alpha_m > 920ULL) return 0ULL;
    uint64_t w_base = 1000ULL - alpha_m;
    return (w_base * p_base_m + alpha_m * p_ep_m) / 1000ULL;
}

uint64_t sgc6_episodic_slot_disjoint(uint64_t base_n, uint64_t ep_idx, uint64_t ep_cap) {
    if (base_n > 1000000ULL || ep_cap > 256ULL || ep_idx >= ep_cap) return 0ULL;
    return base_n + ep_idx;
}

uint64_t sgc6_dyadic_ema_milli(uint64_t s_prev_m, uint64_t u_m, uint64_t alpha_m) {
    if (s_prev_m > 1000000ULL || u_m > 1000000ULL || alpha_m > 995ULL) return 0ULL;
    uint64_t one_minus = 1000ULL - alpha_m;
    return (alpha_m * s_prev_m + one_minus * u_m) / 1000ULL;
}

uint64_t sgc6_q4_nibble_lo(uint64_t byte_val) { return byte_val > 255ULL ? 8ULL : (byte_val % 16ULL); }
uint64_t sgc6_q4_nibble_hi(uint64_t byte_val) { return byte_val > 255ULL ? 8ULL : (byte_val / 16ULL); }

uint64_t sgc6_q4_row_bytes(uint64_t cols) {
    if (cols == 0ULL || cols > 16384ULL || (cols % 32ULL) != 0ULL) return 0ULL;
    return (cols / 32ULL) * 18ULL;
}

uint64_t sgc6_fuse_sparse_step(uint64_t *logits_m, const uint64_t *cnt_ids, const uint64_t *cnt_llr_q, uint64_t g_mlp_m, uint64_t g_ep_m) {
    uint64_t g_tot = sgc6_gate_clamp_milli(g_mlp_m, g_ep_m);
    uint64_t applied = 0;
    for (size_t k = 0; k < 16; k++) {
        uint64_t tid = cnt_ids[k];
        uint64_t lq = cnt_llr_q[k];
        if (tid < 4096ULL && lq <= 255ULL && lq > 0ULL) {
            uint64_t boost = sgc6_sparse_boost_milli(g_tot, lq);
            uint64_t cur = logits_m[tid];
            if (cur <= 1000000000ULL) {
                logits_m[tid] = cur + boost;
                applied++;
            }
        }
    }
    return applied;
}
