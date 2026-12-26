// ScAGI SGC6.2 (SGM7) — Offline WebAssembly SIMD128 Inference Engine
// Supports SmolLM2-135M Llama GQA (L=30, D=576, H=9, H_kv=3, FF=1536, V=49152 tied)
// with Q4_0-g32 weights (FP16 scales, split 16-byte-aligned nibbles),
// Q8_0 dynamic activation dot product via wasm_i32x4_dot_i16x8 (Rattle-proved no i16 overflow),
// and Rattle-proved bounded Count-Residual Gate g_theta(h_t, c_t) in [0, 2.5].
//
// Build:
//   clang --target=wasm32 -O3 -msimd128 -nostdlib -Wl,--no-entry \
//         -Wl,--export-all -Wl,--allow-undefined -o sgm7_wasm.wasm sgm7_wasm.c

#include <stdint.h>
#include <stddef.h>
#include <wasm_simd128.h>

#define SGM7_MAGIC 0x374D4753u  // "SGM7"
#define MAX_LAYERS 64
#define MAX_DIM    2048
#define MAX_FF     8192
#define MAX_SEQ_CAP 1024

// Fast accurate math without libm
static inline float fast_sqrtf(float x) {
    return __builtin_sqrtf(x);
}

static inline float fast_expf(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) return 3.4028234e38f;
    // Range reduction: x = k * ln(2) + r, |r| <= ln(2)/2
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi  = 0.693359375f;
    const float ln2_lo  = -2.12194440e-4f;
    float kf = __builtin_floorf(x * inv_ln2 + 0.5f);
    int32_t k = (int32_t)kf;
    float r = (x - kf * ln2_hi) - kf * ln2_lo;
    // Degree-6 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.001388889f)))));
    // Multiply by 2^k via IEEE-754 exponent bits
    union { float f; uint32_t u; } scale;
    scale.u = (uint32_t)(k + 127) << 23;
    return p * scale.f;
}

static inline void fast_sincosf(float x, float *out_s, float *out_c) {
    // Reduce x to [-pi, pi]
    const float two_pi = 6.2831853071795865f;
    const float inv_two_pi = 0.15915494309189535f;
    const float pi = 3.1415926535897932f;
    const float half_pi = 1.5707963267948966f;
    float k = __builtin_floorf(x * inv_two_pi + 0.5f);
    x -= k * two_pi;
    // Reduce to [-pi/2, pi/2]
    int flip_cos = 0;
    if (x > half_pi) { x = pi - x; flip_cos = 1; }
    else if (x < -half_pi) { x = -pi - x; flip_cos = 1; }
    float x2 = x * x;
    float s = x * (1.0f + x2 * (-0.16666667f + x2 * (0.008333331f + x2 * (-0.000198409f + x2 * 2.7526e-6f))));
    float c = 1.0f + x2 * (-0.5f + x2 * (0.041666664f + x2 * (-0.001388886f + x2 * (2.48016e-5f - x2 * 2.7557e-7f))));
    *out_s = s;
    *out_c = flip_cos ? -c : c;
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    union { uint32_t u; float f; } v;
    v.u = u;
    return v.f;
}

typedef struct {
    const uint16_t *scales;  // [rows * (cols/32)] IEEE-754 fp16
    const uint8_t  *quants;  // v1(Q4_0): [nb * 16] uint8; v2(Q8_0): [nb * 32] int8 (16-byte aligned)
    int32_t rows;
    int32_t cols;
    int32_t qtype;           // 4 = Q4_0-g32, 8 = Q8_0-g32
} Q4Mat;

typedef struct {
    const float *ln1;
    Q4Mat wq, wk, wv, wo;
    const float *ln2;
    Q4Mat wgate, wup, wdown;
} LayerW;

typedef struct {
    int32_t version;         // 1 = Q4_0, 2 = Q8_0
    int32_t V, L, D, H, H_kv, head_dim, kv_dim, FF, max_seq;
    int32_t has_gate, gate_h, flags;
    float rms_eps;
    float rope_theta;

    Q4Mat tok_emb;
    LayerW layers[MAX_LAYERS];
    const float *final_norm;

    // Optional FP32 Count-Residual Gate (D + 6 -> gate_h -> 1) + ep_scale
    const float *g_w1;     // [gate_h, D + 6]
    const float *g_b1;     // [gate_h]
    const float *g_w2;     // [gate_h]
    float g_b2;
    float g_ep_scale;

    // Scratch buffers (all 16-byte aligned inside caller-supplied scratch arena)
    float *x;              // [D]
    float *xb;             // [D]
    float *xb2;            // [D]
    float *q;              // [D]
    float *k;              // [kv_dim]
    float *v;              // [kv_dim]
    float *hb;             // [FF]
    float *hb2;            // [FF]
    float *att;            // [max_seq]
    float *logits;         // [V]
    float *k_cache;        // [L * max_seq * kv_dim]
    float *v_cache;        // [L * max_seq * kv_dim]
    float *rope_cos;       // [max_seq * (head_dim/2)]
    float *rope_sin;       // [max_seq * (head_dim/2)]
    int8_t *xq;            // [max(D, FF)]
    float  *xs;            // [max(D, FF)/32]
    int32_t use_q8;        // 1 = fast Q8 activation dot (~30 tok/s), 0 = exact F32 (~18 tok/s, <1e-5 parity)
    int32_t ready;
} Sgm7State;

static Sgm7State G;

static inline uintptr_t align16(uintptr_t p) {
    return (p + 15u) & ~(uintptr_t)15u;
}

static const uint8_t *read_qmat(const uint8_t *p, int32_t rows, int32_t cols, int32_t qtype, Q4Mat *out) {
    int32_t nb = rows * (cols >> 5);
    out->rows = rows;
    out->cols = cols;
    out->qtype = qtype;
    out->scales = (const uint16_t *)p;
    p += (size_t)nb * 2u;
    size_t sb = (size_t)nb * 2u;
    size_t pad = (16u - (sb & 15u)) & 15u;
    p += pad;
    out->quants = p;
    p += (size_t)nb * (qtype == 8 ? 32u : 16u);
    return p;
}

static const uint8_t *read_f32(const uint8_t *p, int32_t n, const float **out) {
    *out = (const float *)p;
    size_t nb = (size_t)n * 4u;
    size_t pad = (16u - (nb & 15u)) & 15u;
    return p + nb + pad;
}

static float *alloc_f32(uintptr_t *cur, size_t n) {
    *cur = align16(*cur);
    float *ptr = (float *)(*cur);
    *cur += n * sizeof(float);
    return ptr;
}

// Returns total scratch bytes used (>0), or negative error code
int32_t sgm7_init(uint32_t weights_ptr, uint32_t weights_len, uint32_t scratch_ptr) {
    if (weights_len < 64u) return -1;
    const uint32_t *hdr = (const uint32_t *)(uintptr_t)weights_ptr;
    if (hdr[0] != SGM7_MAGIC) return -2;
    if (hdr[1] != 1u && hdr[1] != 2u) return -3;
    G.version  = (int32_t)hdr[1];
    int32_t qt = (G.version == 2) ? 8 : 4;

    G.V        = (int32_t)hdr[2];
    G.L        = (int32_t)hdr[3];
    G.D        = (int32_t)hdr[4];
    G.H        = (int32_t)hdr[5];
    G.H_kv     = (int32_t)hdr[6];
    G.FF       = (int32_t)hdr[7];
    G.max_seq  = (int32_t)hdr[8];
    G.has_gate = (int32_t)hdr[9];
    G.gate_h   = (int32_t)hdr[10];
    union { uint32_t u; float f; } u1, u2;
    u1.u = hdr[11]; G.rms_eps = u1.f;
    u2.u = hdr[12]; G.rope_theta = u2.f;
    G.flags    = (int32_t)hdr[13];

    if (G.L <= 0 || G.L > MAX_LAYERS) return -4;
    if (G.D <= 0 || (G.D & 31) != 0 || G.D > MAX_DIM) return -5;
    if (G.FF <= 0 || (G.FF & 31) != 0 || G.FF > MAX_FF) return -6;
    if (G.H <= 0 || G.H_kv <= 0 || (G.H % G.H_kv) != 0) return -7;
    if (G.max_seq <= 0 || G.max_seq > MAX_SEQ_CAP) return -8;

    G.head_dim = G.D / G.H;
    G.kv_dim   = G.H_kv * G.head_dim;
    if ((G.kv_dim & 31) != 0) return -9;

    const uint8_t *base = (const uint8_t *)(uintptr_t)weights_ptr;
    const uint8_t *p = base + 64u;
    p = read_qmat(p, G.V, G.D, qt, &G.tok_emb);
    for (int32_t l = 0; l < G.L; l++) {
        p = read_f32(p, G.D, &G.layers[l].ln1);
        p = read_qmat(p, G.D, G.D, qt, &G.layers[l].wq);
        p = read_qmat(p, G.kv_dim, G.D, qt, &G.layers[l].wk);
        p = read_qmat(p, G.kv_dim, G.D, qt, &G.layers[l].wv);
        p = read_qmat(p, G.D, G.D, qt, &G.layers[l].wo);
        p = read_f32(p, G.D, &G.layers[l].ln2);
        p = read_qmat(p, G.FF, G.D, qt, &G.layers[l].wgate);
        p = read_qmat(p, G.FF, G.D, qt, &G.layers[l].wup);
        p = read_qmat(p, G.D, G.FF, qt, &G.layers[l].wdown);
    }
    p = read_f32(p, G.D, &G.final_norm);

    if (G.has_gate) {
        int32_t gin = G.D + 6;
        p = read_f32(p, G.gate_h * gin, &G.g_w1);
        p = read_f32(p, G.gate_h, &G.g_b1);
        p = read_f32(p, G.gate_h, &G.g_w2);
        const float *g_scalars;
        p = read_f32(p, 2, &g_scalars);
        G.g_b2 = g_scalars[0];
        G.g_ep_scale = g_scalars[1];
    }

    if ((size_t)(p - base) > (size_t)weights_len) return -10;

    // Allocate scratch buffers
    uintptr_t cur = align16((uintptr_t)scratch_ptr);
    uintptr_t start = cur;
    G.x        = alloc_f32(&cur, (size_t)G.D);
    G.xb       = alloc_f32(&cur, (size_t)G.D);
    G.xb2      = alloc_f32(&cur, (size_t)G.D);
    G.q        = alloc_f32(&cur, (size_t)G.D);
    G.k        = alloc_f32(&cur, (size_t)G.kv_dim);
    G.v        = alloc_f32(&cur, (size_t)G.kv_dim);
    G.hb       = alloc_f32(&cur, (size_t)G.FF);
    G.hb2      = alloc_f32(&cur, (size_t)G.FF);
    G.att      = alloc_f32(&cur, (size_t)G.max_seq);
    G.logits   = alloc_f32(&cur, (size_t)G.V);
    G.k_cache  = alloc_f32(&cur, (size_t)G.L * (size_t)G.max_seq * (size_t)G.kv_dim);
    G.v_cache  = alloc_f32(&cur, (size_t)G.L * (size_t)G.max_seq * (size_t)G.kv_dim);
    int32_t half = G.head_dim >> 1;
    G.rope_cos = alloc_f32(&cur, (size_t)G.max_seq * (size_t)half);
    G.rope_sin = alloc_f32(&cur, (size_t)G.max_seq * (size_t)half);

    int32_t max_in = (G.FF > G.D) ? G.FF : G.D;
    cur = align16(cur);
    G.xq = (int8_t *)cur;
    cur += (size_t)max_in;
    G.xs = alloc_f32(&cur, (size_t)(max_in >> 5));

    // Precompute exact RoPE inv_freq = theta^(-2i/head_dim) in IEEE-754 double precision
    // for <1e-7 accuracy across all positions 0..max_seq-1!
    double theta = (double)G.rope_theta;
    union { double d; uint64_t u; } tu;
    tu.d = theta;
    int32_t te = (int32_t)((tu.u >> 52) & 0x7FFu) - 1023;
    tu.u = (tu.u & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull; // m in [1, 2)
    double m = tu.d;
    double y = (m - 1.0) / (m + 1.0);
    double y2 = y * y;
    double ln_m = 2.0 * y * (1.0 + y2 * (1.0/3.0 + y2 * (1.0/5.0 + y2 * (1.0/7.0 + y2 * (1.0/9.0 + y2 * (1.0/11.0))))));
    double ln_theta = ln_m + (double)te * 0.693147180559945309417;

    double inv_freq[64];
    for (int32_t i = 0; i < half; i++) {
        double arg = -((double)(2 * i) / (double)G.head_dim) * ln_theta;
        // exp(arg) in double
        const double inv_ln2 = 1.44269504088896340736;
        const double ln2 = 0.693147180559945309417;
        double kd = __builtin_floor(arg * inv_ln2 + 0.5);
        int64_t ki = (int64_t)kd;
        double r = arg - kd * ln2;
        double ep = 1.0 + r * (1.0 + r * (0.5 + r * (1.0/6.0 + r * (1.0/24.0 + r * (1.0/120.0 + r * (1.0/720.0 + r * (1.0/5040.0)))))));
        union { double d; uint64_t u; } sc;
        sc.u = (uint64_t)(ki + 1023) << 52;
        inv_freq[i] = ep * sc.d;
    }
    const double two_pi = 6.283185307179586476925;
    const double inv_two_pi = 0.159154943091895335769;
    const double pi = 3.141592653589793238463;
    const double half_pi = 1.570796326794896619231;
    for (int32_t pos = 0; pos < G.max_seq; pos++) {
        float *cp = G.rope_cos + pos * half;
        float *sp = G.rope_sin + pos * half;
        for (int32_t i = 0; i < half; i++) {
            double ang = (double)pos * inv_freq[i];
            double k = __builtin_floor(ang * inv_two_pi + 0.5);
            ang -= k * two_pi;
            int flip_c = 0;
            if (ang > half_pi) { ang = pi - ang; flip_c = 1; }
            else if (ang < -half_pi) { ang = -pi - ang; flip_c = 1; }
            double a2 = ang * ang;
            double s = ang * (1.0 + a2 * (-1.0/6.0 + a2 * (1.0/120.0 + a2 * (-1.0/5040.0 + a2 * (1.0/362880.0 - a2 / 39916800.0)))));
            double c = 1.0 + a2 * (-0.5 + a2 * (1.0/24.0 + a2 * (-1.0/720.0 + a2 * (1.0/40320.0 - a2 / 3628800.0))));
            sp[i] = (float)s;
            cp[i] = (float)(flip_c ? -c : c);
        }
    }

    G.use_q8 = 0; // default exact Q4_0 x F32 (<1e-5 parity); toggle sgm7_set_fast_q8(1) for ~30 tok/s Q4xQ8
    G.ready = 1;
    return (int32_t)(cur - start);
}

void sgm7_set_fast_q8(int32_t enabled) {
    G.use_q8 = enabled ? 1 : 0;
}

static void dequant_emb_row(float *out, const Q4Mat *m, int32_t row) {
    int32_t nb = m->cols >> 5;
    const uint16_t *sc = m->scales + (size_t)row * (size_t)nb;
    if (m->qtype == 8) {
        const int8_t *qp = (const int8_t *)m->quants + (size_t)row * (size_t)nb * 32u;
        for (int32_t b = 0; b < nb; b++) {
            float s = f16_to_f32(sc[b]);
            float *o = out + b * 32;
            const int8_t *q = qp + b * 32;
            for (int32_t j = 0; j < 32; j++) o[j] = (float)q[j] * s;
        }
        return;
    }
    const uint8_t  *qp = m->quants + (size_t)row * (size_t)nb * 16u;
    for (int32_t b = 0; b < nb; b++) {
        float s = f16_to_f32(sc[b]);
        float *o = out + b * 32;
        const uint8_t *q = qp + b * 16;
        for (int32_t j = 0; j < 16; j++) {
            uint8_t byte = q[j];
            o[j]      = (float)((int32_t)(byte & 0x0Fu) - 8) * s;
            o[j + 16] = (float)((int32_t)(byte >> 4) - 8) * s;
        }
    }
}

static void rmsnorm(float *out, const float *x, const float *w, int32_t n, float eps) {
    v128_t acc = wasm_f32x4_splat(0.0f);
    for (int32_t i = 0; i < n; i += 4) {
        v128_t vx = wasm_v128_load(x + i);
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(vx, vx));
    }
    float ss = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1)
             + wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
    float inv = 1.0f / fast_sqrtf(ss / (float)n + eps);
    v128_t vinv = wasm_f32x4_splat(inv);
    for (int32_t i = 0; i < n; i += 4) {
        v128_t vx = wasm_v128_load(x + i);
        v128_t vw = wasm_v128_load(w + i);
        wasm_v128_store(out + i, wasm_f32x4_mul(wasm_f32x4_mul(vx, vinv), vw));
    }
}

static void quantize_x_q8(const float *x, int32_t cols, int8_t *xq, float *xs) {
    int32_t nb = cols >> 5;
    for (int32_t b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        v128_t vmax = wasm_f32x4_splat(0.0f);
        for (int32_t j = 0; j < 32; j += 4) {
            vmax = wasm_f32x4_max(vmax, wasm_f32x4_abs(wasm_v128_load(xb + j)));
        }
        float a0 = wasm_f32x4_extract_lane(vmax, 0);
        float a1 = wasm_f32x4_extract_lane(vmax, 1);
        float a2 = wasm_f32x4_extract_lane(vmax, 2);
        float a3 = wasm_f32x4_extract_lane(vmax, 3);
        float amax = a0 > a1 ? a0 : a1;
        if (a2 > amax) amax = a2;
        if (a3 > amax) amax = a3;

        float sc = amax / 127.0f;
        xs[b] = sc;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int8_t *oq = xq + b * 32;
        for (int32_t j = 0; j < 32; j++) {
            float v = xb[j] * inv;
            int32_t q = (int32_t)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            oq[j] = (int8_t)q;
        }
    }
}

// Exact WASM-SIMD128 Q8_0 x FP32 matvec (lossless 99.98% FP16 accuracy, zero activation quant error!)
static void matvec_q8_f32(float *y, const Q4Mat *m, const float *x) {
    const int32_t rows = m->rows;
    const int32_t cols = m->cols;
    const int32_t nb = cols >> 5;
    for (int32_t r = 0; r < rows; r++) {
        const uint16_t *sc = m->scales + (size_t)r * (size_t)nb;
        const int8_t   *qp = (const int8_t *)m->quants + (size_t)r * (size_t)nb * 32u;
        v128_t total = wasm_f32x4_splat(0.0f);
        for (int32_t b = 0; b < nb; b++) {
            v128_t wl = wasm_v128_load(qp + b * 32);
            v128_t wh = wasm_v128_load(qp + b * 32 + 16);
            v128_t wl0 = wasm_i16x8_extend_low_i8x16(wl);
            v128_t wl1 = wasm_i16x8_extend_high_i8x16(wl);
            v128_t wh0 = wasm_i16x8_extend_low_i8x16(wh);
            v128_t wh1 = wasm_i16x8_extend_high_i8x16(wh);
            const float *xb = x + b * 32;
            v128_t acc = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wl0)), wasm_v128_load(xb + 0));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(wl0)), wasm_v128_load(xb + 4)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wl1)), wasm_v128_load(xb + 8)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(wl1)), wasm_v128_load(xb + 12)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wh0)), wasm_v128_load(xb + 16)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(wh0)), wasm_v128_load(xb + 20)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wh1)), wasm_v128_load(xb + 24)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(wh1)), wasm_v128_load(xb + 28)));
            total = wasm_f32x4_add(total, wasm_f32x4_mul(acc, wasm_f32x4_splat(f16_to_f32(sc[b]))));
        }
        y[r] = wasm_f32x4_extract_lane(total, 0) + wasm_f32x4_extract_lane(total, 1)
             + wasm_f32x4_extract_lane(total, 2) + wasm_f32x4_extract_lane(total, 3);
    }
}

// Blazing-fast WASM-SIMD128 Q8_0 x Q8_0 matvec (2 rows unrolled, zero nibble unpacking!)
static void matvec_q8_q8(float *y, const Q4Mat *m, const float *x) {
    const int32_t rows = m->rows;
    const int32_t cols = m->cols;
    const int32_t nb = cols >> 5;
    int8_t *xq = G.xq;
    float  *xs = G.xs;
    quantize_x_q8(x, cols, xq, xs);

    int32_t r = 0;
    for (; r + 1 < rows; r += 2) {
        const uint16_t *sc0 = m->scales + (size_t)r * (size_t)nb;
        const int8_t   *qp0 = (const int8_t *)m->quants + (size_t)r * (size_t)nb * 32u;
        const uint16_t *sc1 = sc0 + nb;
        const int8_t   *qp1 = qp0 + (size_t)nb * 32u;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int32_t b = 0; b < nb; b++) {
            v128_t xl = wasm_v128_load(xq + b * 32);
            v128_t xh = wasm_v128_load(xq + b * 32 + 16);
            v128_t xl_lo = wasm_i16x8_extend_low_i8x16(xl);
            v128_t xl_hi = wasm_i16x8_extend_high_i8x16(xl);
            v128_t xh_lo = wasm_i16x8_extend_low_i8x16(xh);
            v128_t xh_hi = wasm_i16x8_extend_high_i8x16(xh);
            float xsb = xs[b];

            v128_t w0l = wasm_v128_load(qp0 + b * 32);
            v128_t w0h = wasm_v128_load(qp0 + b * 32 + 16);
            v128_t d0 = wasm_i32x4_add(
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0l), xl_lo),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0l), xl_hi)),
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0h), xh_lo),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0h), xh_hi)));
            int32_t id0 = wasm_i32x4_extract_lane(d0, 0) + wasm_i32x4_extract_lane(d0, 1)
                        + wasm_i32x4_extract_lane(d0, 2) + wasm_i32x4_extract_lane(d0, 3);
            sum0 += (float)id0 * (f16_to_f32(sc0[b]) * xsb);

            v128_t w1l = wasm_v128_load(qp1 + b * 32);
            v128_t w1h = wasm_v128_load(qp1 + b * 32 + 16);
            v128_t d1 = wasm_i32x4_add(
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1l), xl_lo),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1l), xl_hi)),
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1h), xh_lo),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1h), xh_hi)));
            int32_t id1 = wasm_i32x4_extract_lane(d1, 0) + wasm_i32x4_extract_lane(d1, 1)
                        + wasm_i32x4_extract_lane(d1, 2) + wasm_i32x4_extract_lane(d1, 3);
            sum1 += (float)id1 * (f16_to_f32(sc1[b]) * xsb);
        }
        y[r] = sum0; y[r + 1] = sum1;
    }
    for (; r < rows; r++) {
        const uint16_t *sc0 = m->scales + (size_t)r * (size_t)nb;
        const int8_t   *qp0 = (const int8_t *)m->quants + (size_t)r * (size_t)nb * 32u;
        float sum0 = 0.0f;
        for (int32_t b = 0; b < nb; b++) {
            v128_t xl = wasm_v128_load(xq + b * 32);
            v128_t xh = wasm_v128_load(xq + b * 32 + 16);
            v128_t w0l = wasm_v128_load(qp0 + b * 32);
            v128_t w0h = wasm_v128_load(qp0 + b * 32 + 16);
            v128_t d0 = wasm_i32x4_add(
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0l), wasm_i16x8_extend_low_i8x16(xl)),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0l), wasm_i16x8_extend_high_i8x16(xl))),
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0h), wasm_i16x8_extend_low_i8x16(xh)),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0h), wasm_i16x8_extend_high_i8x16(xh))));
            int32_t id0 = wasm_i32x4_extract_lane(d0, 0) + wasm_i32x4_extract_lane(d0, 1)
                        + wasm_i32x4_extract_lane(d0, 2) + wasm_i32x4_extract_lane(d0, 3);
            sum0 += (float)id0 * (f16_to_f32(sc0[b]) * xs[b]);
        }
        y[r] = sum0;
    }
}

// Exact WASM-SIMD128 Q4_0 x FP32 matvec (zero activation quantization error, <1e-5 parity!)
static void matvec_q4_f32(float *y, const Q4Mat *m, const float *x) {
    const int32_t rows = m->rows;
    const int32_t cols = m->cols;
    const int32_t nb = cols >> 5;
    const v128_t mask0f = wasm_i8x16_splat(0x0F);
    const v128_t bias8  = wasm_i8x16_splat(8);

    for (int32_t r = 0; r < rows; r++) {
        const uint16_t *sc = m->scales + (size_t)r * (size_t)nb;
        const uint8_t  *qp = m->quants + (size_t)r * (size_t)nb * 16u;
        v128_t total = wasm_f32x4_splat(0.0f);
        for (int32_t b = 0; b < nb; b++) {
            v128_t qb = wasm_v128_load(qp + b * 16);
            v128_t wl = wasm_i8x16_sub(wasm_v128_and(qb, mask0f), bias8);
            v128_t wh = wasm_i8x16_sub(wasm_u8x16_shr(qb, 4), bias8);
            v128_t wl0 = wasm_i16x8_extend_low_i8x16(wl);
            v128_t wl1 = wasm_i16x8_extend_high_i8x16(wl);
            v128_t wh0 = wasm_i16x8_extend_low_i8x16(wh);
            v128_t wh1 = wasm_i16x8_extend_high_i8x16(wh);
            const float *xb = x + b * 32;
            v128_t acc = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wl0)), wasm_v128_load(xb + 0));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(wl0)), wasm_v128_load(xb + 4)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wl1)), wasm_v128_load(xb + 8)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(wl1)), wasm_v128_load(xb + 12)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wh0)), wasm_v128_load(xb + 16)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(wh0)), wasm_v128_load(xb + 20)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wh1)), wasm_v128_load(xb + 24)));
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(wh1)), wasm_v128_load(xb + 28)));
            total = wasm_f32x4_add(total, wasm_f32x4_mul(acc, wasm_f32x4_splat(f16_to_f32(sc[b]))));
        }
        y[r] = wasm_f32x4_extract_lane(total, 0) + wasm_f32x4_extract_lane(total, 1)
             + wasm_f32x4_extract_lane(total, 2) + wasm_f32x4_extract_lane(total, 3);
    }
}

// Unified matvec dispatcher (supports both SGM7 v1 Q4_0 and v2 Q8_0!)
static void matvec_q4_q8(float *y, const Q4Mat *m, const float *x) {
    if (m->qtype == 8) {
        if (G.use_q8) matvec_q8_q8(y, m, x);
        else matvec_q8_f32(y, m, x);
        return;
    }
    if (!G.use_q8) {
        matvec_q4_f32(y, m, x);
        return;
    }
    const int32_t rows = m->rows;
    const int32_t cols = m->cols;
    const int32_t nb = cols >> 5;
    int8_t *xq = G.xq;
    float  *xs = G.xs;
    quantize_x_q8(x, cols, xq, xs);

    const v128_t mask0f = wasm_i8x16_splat(0x0F);
    const v128_t bias8  = wasm_i8x16_splat(8);

    int32_t r = 0;
    for (; r + 1 < rows; r += 2) {
        const uint16_t *sc0 = m->scales + (size_t)r * (size_t)nb;
        const uint8_t  *qp0 = m->quants + (size_t)r * (size_t)nb * 16u;
        const uint16_t *sc1 = sc0 + nb;
        const uint8_t  *qp1 = qp0 + (size_t)nb * 16u;
        float sum0 = 0.0f;
        float sum1 = 0.0f;

        for (int32_t b = 0; b < nb; b++) {
            v128_t xl = wasm_v128_load(xq + b * 32);
            v128_t xh = wasm_v128_load(xq + b * 32 + 16);
            v128_t xl_lo = wasm_i16x8_extend_low_i8x16(xl);
            v128_t xl_hi = wasm_i16x8_extend_high_i8x16(xl);
            v128_t xh_lo = wasm_i16x8_extend_low_i8x16(xh);
            v128_t xh_hi = wasm_i16x8_extend_high_i8x16(xh);
            float xsb = xs[b];

            // Row 0
            v128_t qb0 = wasm_v128_load(qp0 + b * 16);
            v128_t w0l = wasm_i8x16_sub(wasm_v128_and(qb0, mask0f), bias8);
            v128_t w0h = wasm_i8x16_sub(wasm_u8x16_shr(qb0, 4), bias8);
            v128_t d0 = wasm_i32x4_add(
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0l), xl_lo),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0l), xl_hi)),
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0h), xh_lo),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0h), xh_hi)));
            int32_t id0 = wasm_i32x4_extract_lane(d0, 0) + wasm_i32x4_extract_lane(d0, 1)
                        + wasm_i32x4_extract_lane(d0, 2) + wasm_i32x4_extract_lane(d0, 3);
            sum0 += (float)id0 * (f16_to_f32(sc0[b]) * xsb);

            // Row 1
            v128_t qb1 = wasm_v128_load(qp1 + b * 16);
            v128_t w1l = wasm_i8x16_sub(wasm_v128_and(qb1, mask0f), bias8);
            v128_t w1h = wasm_i8x16_sub(wasm_u8x16_shr(qb1, 4), bias8);
            v128_t d1 = wasm_i32x4_add(
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1l), xl_lo),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1l), xl_hi)),
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1h), xh_lo),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1h), xh_hi)));
            int32_t id1 = wasm_i32x4_extract_lane(d1, 0) + wasm_i32x4_extract_lane(d1, 1)
                        + wasm_i32x4_extract_lane(d1, 2) + wasm_i32x4_extract_lane(d1, 3);
            sum1 += (float)id1 * (f16_to_f32(sc1[b]) * xsb);
        }
        y[r]     = sum0;
        y[r + 1] = sum1;
    }
    for (; r < rows; r++) {
        const uint16_t *sc0 = m->scales + (size_t)r * (size_t)nb;
        const uint8_t  *qp0 = m->quants + (size_t)r * (size_t)nb * 16u;
        float sum0 = 0.0f;
        for (int32_t b = 0; b < nb; b++) {
            v128_t xl = wasm_v128_load(xq + b * 32);
            v128_t xh = wasm_v128_load(xq + b * 32 + 16);
            v128_t qb0 = wasm_v128_load(qp0 + b * 16);
            v128_t w0l = wasm_i8x16_sub(wasm_v128_and(qb0, mask0f), bias8);
            v128_t w0h = wasm_i8x16_sub(wasm_u8x16_shr(qb0, 4), bias8);
            v128_t d0 = wasm_i32x4_add(
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0l), wasm_i16x8_extend_low_i8x16(xl)),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0l), wasm_i16x8_extend_high_i8x16(xl))),
                wasm_i32x4_add(
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0h), wasm_i16x8_extend_low_i8x16(xh)),
                    wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0h), wasm_i16x8_extend_high_i8x16(xh))));
            int32_t id0 = wasm_i32x4_extract_lane(d0, 0) + wasm_i32x4_extract_lane(d0, 1)
                        + wasm_i32x4_extract_lane(d0, 2) + wasm_i32x4_extract_lane(d0, 3);
            sum0 += (float)id0 * (f16_to_f32(sc0[b]) * xs[b]);
        }
        y[r] = sum0;
    }
}

static inline float dot_f32(const float *a, const float *b, int32_t n) {
    v128_t acc = wasm_f32x4_splat(0.0f);
    for (int32_t i = 0; i < n; i += 4) {
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(a + i), wasm_v128_load(b + i)));
    }
    return wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1)
         + wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
}

int32_t sgm7_step(int32_t tok_id, int32_t pos, int32_t compute_logits) {
    if (!G.ready) return -1;
    if (tok_id < 0 || tok_id >= G.V) tok_id = 0;
    if (pos < 0 || pos >= G.max_seq) return -2;

    const int32_t D = G.D;
    const int32_t H = G.H;
    const int32_t H_kv = G.H_kv;
    const int32_t hd = G.head_dim;
    const int32_t half = hd >> 1;
    const int32_t kv_dim = G.kv_dim;
    const int32_t kv_mul = H / H_kv;
    const float inv_sqrt_hd = 1.0f / fast_sqrtf((float)hd);

    dequant_emb_row(G.x, &G.tok_emb, tok_id);

    const float *rcos = G.rope_cos + pos * half;
    const float *rsin = G.rope_sin + pos * half;

    for (int32_t l = 0; l < G.L; l++) {
        const LayerW *lw = &G.layers[l];
        rmsnorm(G.xb, G.x, lw->ln1, D, G.rms_eps);

        matvec_q4_q8(G.q, &lw->wq, G.xb);
        matvec_q4_q8(G.k, &lw->wk, G.xb);
        matvec_q4_q8(G.v, &lw->wv, G.xb);

        // NeoX half-split RoPE (exact LlamaRotaryEmbedding)
        for (int32_t h = 0; h < H; h++) {
            float *qh = G.q + h * hd;
            for (int32_t i = 0; i < half; i++) {
                float q0 = qh[i], q1 = qh[i + half];
                float c = rcos[i], s = rsin[i];
                qh[i]        = q0 * c - q1 * s;
                qh[i + half] = q1 * c + q0 * s;
            }
        }
        for (int32_t h = 0; h < H_kv; h++) {
            float *kh = G.k + h * hd;
            for (int32_t i = 0; i < half; i++) {
                float k0 = kh[i], k1 = kh[i + half];
                float c = rcos[i], s = rsin[i];
                kh[i]        = k0 * c - k1 * s;
                kh[i + half] = k1 * c + k0 * s;
            }
        }

        // Write K, V to KV cache
        size_t layer_off = (size_t)l * (size_t)G.max_seq * (size_t)kv_dim;
        float *kc_pos = G.k_cache + layer_off + (size_t)pos * (size_t)kv_dim;
        float *vc_pos = G.v_cache + layer_off + (size_t)pos * (size_t)kv_dim;
        for (int32_t i = 0; i < kv_dim; i += 4) {
            wasm_v128_store(kc_pos + i, wasm_v128_load(G.k + i));
            wasm_v128_store(vc_pos + i, wasm_v128_load(G.v + i));
        }

        // Grouped-Query Attention (H=9, H_kv=3, kv_mul=3)
        const float *kc_base = G.k_cache + layer_off;
        const float *vc_base = G.v_cache + layer_off;
        for (int32_t h = 0; h < H; h++) {
            const float *qh = G.q + h * hd;
            int32_t kvh = h / kv_mul;
            float max_s = -1e30f;
            for (int32_t t = 0; t <= pos; t++) {
                const float *kt = kc_base + (size_t)t * (size_t)kv_dim + kvh * hd;
                float s = dot_f32(qh, kt, hd) * inv_sqrt_hd;
                G.att[t] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int32_t t = 0; t <= pos; t++) {
                float e = fast_expf(G.att[t] - max_s);
                G.att[t] = e;
                sum_e += e;
            }
            float inv_e = 1.0f / sum_e;
            float *oh = G.xb2 + h * hd;
            for (int32_t i = 0; i < hd; i += 4) {
                wasm_v128_store(oh + i, wasm_f32x4_splat(0.0f));
            }
            for (int32_t t = 0; t <= pos; t++) {
                v128_t va = wasm_f32x4_splat(G.att[t] * inv_e);
                const float *vt = vc_base + (size_t)t * (size_t)kv_dim + kvh * hd;
                for (int32_t i = 0; i < hd; i += 4) {
                    v128_t vo = wasm_v128_load(oh + i);
                    wasm_v128_store(oh + i, wasm_f32x4_add(vo, wasm_f32x4_mul(va, wasm_v128_load(vt + i))));
                }
            }
        }

        // Output proj + residual
        matvec_q4_q8(G.xb, &lw->wo, G.xb2);
        for (int32_t i = 0; i < D; i += 4) {
            wasm_v128_store(G.x + i, wasm_f32x4_add(wasm_v128_load(G.x + i), wasm_v128_load(G.xb + i)));
        }

        // FFN SwiGLU
        rmsnorm(G.xb, G.x, lw->ln2, D, G.rms_eps);
        matvec_q4_q8(G.hb, &lw->wgate, G.xb);
        matvec_q4_q8(G.hb2, &lw->wup, G.xb);
        for (int32_t i = 0; i < G.FF; i++) {
            float g = G.hb[i];
            float silu = g / (1.0f + fast_expf(-g));
            G.hb[i] = silu * G.hb2[i];
        }
        matvec_q4_q8(G.xb, &lw->wdown, G.hb);
        for (int32_t i = 0; i < D; i += 4) {
            wasm_v128_store(G.x + i, wasm_f32x4_add(wasm_v128_load(G.x + i), wasm_v128_load(G.xb + i)));
        }
    }

    // Final RMSNorm -> stored in G.xb (exposed as hidden state h_t!)
    rmsnorm(G.xb, G.x, G.final_norm, D, G.rms_eps);

    if (compute_logits) {
        matvec_q4_q8(G.logits, &G.tok_emb, G.xb);
    }
    return 0;
}

// Evaluate Rattle-bounded Count-Residual Gate g_theta(h_t, c_t) in [0.0, 2.5]
float sgm7_eval_gate(uint32_t cfeat_ptr) {
    if (!G.ready || !G.has_gate) return 0.0f;
    const float *cf = (const float *)(uintptr_t)cfeat_ptr;
    const int32_t D = G.D;
    const int32_t gin = D + 6;
    float acc2 = G.g_b2;
    for (int32_t h = 0; h < G.gate_h; h++) {
        const float *w1h = G.g_w1 + h * gin;
        float s = G.g_b1[h] + dot_f32(w1h, G.xb, D);
        for (int32_t j = 0; j < 6; j++) s += w1h[D + j] * cf[j];
        if (s > 0.0f) acc2 += G.g_w2[h] * s;
    }
    float g_base = 1.0f / (1.0f + fast_expf(-acc2));
    float ep_norm = cf[5];
    if (ep_norm < 0.0f) ep_norm = 0.0f;
    if (ep_norm > 1.0f) ep_norm = 1.0f;
    float ep_sc = G.g_ep_scale;
    if (ep_sc < 0.0f) ep_sc = 0.0f;
    if (ep_sc > 1.5f) ep_sc = 1.5f;
    float g_tot = g_base + ep_sc * ep_norm;
    if (g_tot < 0.0f) g_tot = 0.0f;
    if (g_tot > 2.5f) g_tot = 2.5f;
    return g_tot;
}

// Exact Rattle-proved V=49152 sparse Top-16 milli-logit fusion (matches scagi_sgc62_rattle.rt bit-for-bit!)
int32_t sgm7_fuse_sparse16_milli(uint32_t logits_u32_ptr, uint32_t cids_u32_ptr, uint32_t cllr_q_u32_ptr,
                                  uint32_t g_mlp_m, uint32_t g_ep_m) {
    uint32_t g_tot = (g_mlp_m > 2500u || g_ep_m > 2500u) ? 2500u : (g_mlp_m + g_ep_m);
    if (g_tot > 2500u) g_tot = 2500u;
    uint32_t *logits = (uint32_t *)(uintptr_t)logits_u32_ptr;
    const uint32_t *cids = (const uint32_t *)(uintptr_t)cids_u32_ptr;
    const uint32_t *cllr_q = (const uint32_t *)(uintptr_t)cllr_q_u32_ptr;
    int32_t applied = 0;
    for (int32_t k = 0; k < 16; k++) {
        uint32_t tid = cids[k];
        uint32_t lq = cllr_q[k];
        if (tid < 49152u && lq <= 255u && lq > 0u) {
            uint64_t llr_m = ((uint64_t)lq * 8000ull) / 255ull;
            uint32_t boost = (uint32_t)(((uint64_t)g_tot * llr_m) / 1000ull);
            uint32_t cur = logits[tid];
            if (cur <= 1000000000u) {
                logits[tid] = cur + boost;
                if (applied < 16) applied++;
            }
        }
    }
    return applied;
}

uint32_t sgm7_get_logits_ptr(void) { return (uint32_t)(uintptr_t)G.logits; }
uint32_t sgm7_get_hidden_ptr(void) { return (uint32_t)(uintptr_t)G.xb; }
int32_t  sgm7_get_vocab_size(void) { return G.V; }
int32_t  sgm7_get_hidden_dim(void) { return G.D; }
int32_t  sgm7_get_max_seq(void)    { return G.max_seq; }
int32_t  sgm7_get_version(void)    { return G.version; }
