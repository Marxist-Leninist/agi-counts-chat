#include <stdint.h>
#include <stddef.h>
#include <math.h>

int32_t c_sgc5_svd32_dot_batch(const int8_t *u_i8, const int8_t *q_i8, int32_t *out_dots, size_t n_turns) {
    int32_t best_dot = -1000000;
    for (size_t m = 0; m < n_turns; m++) {
        const int8_t *row = u_i8 + m * 32;
        int32_t acc = 0;
        for (size_t j = 0; j < 32; j++) {
            acc += (int32_t)row[j] * (int32_t)q_i8[j];
        }
        out_dots[m] = acc;
        if (acc > best_dot) best_dot = acc;
    }
    return best_dot;
}

float c_sgc5_adaptive_fuse_step(
    const float *p_counts, const float *p_neural, const float *weights,
    float h_n, float h_c, float log_smax, float sem_cos, float p_n_max,
    float *out_probs, size_t vocab
) {
    float z = weights[0] + weights[1]*h_n + weights[2]*h_c + weights[3]*log_smax + weights[4]*sem_cos + weights[5]*p_n_max;
    float zc = (z < -20.0f) ? -20.0f : ((z > 20.0f) ? 20.0f : z);
    float sig = 1.0f / (1.0f + expf(-zc));
    float lam = (sig < 0.02f) ? 0.02f : ((sig > 0.85f) ? 0.85f : sig);
    float one_m = 1.0f - lam;
    for (size_t i = 0; i < vocab; i++) {
        out_probs[i] = lam * p_counts[i] + one_m * p_neural[i];
    }
    return lam;
}
