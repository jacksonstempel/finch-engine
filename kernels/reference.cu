// Reference kernels: one plain kernel for every entry point of DESIGN.md ("Entry-point signatures"), written to be
// obviously right, not fast: one thread per output element (per row where a row shares its work), FP16 storage, FP32
// arithmetic, no tensor cores, no shared memory. They make the whole pass runnable and are the on-card oracle for the
// optimized kernels (FINCH_CUDA_REF=1 runs finch on these). Launch geometry: the table in DESIGN.md / src/cuda.rs.
#include <cuda_fp16.h>

typedef unsigned int u32;
typedef unsigned short u16;
typedef signed char i8;
typedef __half half;

#define ROW (blockIdx.x * (size_t)blockDim.x + threadIdx.x)  // the X extent: tokens, rows, elements
#define COL (blockIdx.y * blockDim.y + threadIdx.y)          // the Y extent: columns, outputs, heads
#define F(x) __half2float(x)

extern "C" __global__ void embed(const u32 *ids, const half *table, half *h, u32 T, u32 W) {
    size_t t = ROW;
    u32 c = COL;
    if (t < T && c < W) h[t * W + c] = table[(size_t)ids[t] * W + c];
}

extern "C" __global__ void layernorm(const half *in, const float *gain, const float *bias, half *out, u32 n, u32 W, float eps) {
    size_t r = ROW;
    if (r >= n) return;
    const half *x = in + r * W;
    float mean = 0, var = 0;
    for (u32 i = 0; i < W; i++) mean += F(x[i]);
    mean /= W;
    for (u32 i = 0; i < W; i++) var += (F(x[i]) - mean) * (F(x[i]) - mean);
    float inv = 1.0f / sqrtf(var / W + eps);
    for (u32 i = 0; i < W; i++) out[r * W + i] = __float2half((F(x[i]) - mean) * inv * gain[i] + bias[i]);
}

extern "C" __global__ void widen(const i8 *in, half *out, u32 n) {
    size_t i = ROW;
    if (i < n) out[i] = __float2half((float)in[i]);
}

extern "C" __global__ void linear(const half *X, const half *Wt, const float *scale, const float *bias, const half *R, half *Y,
                                  u32 n, u32 in, u32 out, u32 act) {
    size_t t = ROW;
    u32 o = COL;
    if (t >= n || o >= out) return;
    const half *x = X + t * in, *w = Wt + (size_t)o * in;
    float sum = 0;
    for (u32 k = 0; k < in; k++) sum += F(x[k]) * F(w[k]);
    float v = sum * scale[o] + bias[o];
    if (act == 1) v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    if (act == 2) v = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
    if (R) v += F(R[t * out + o]);
    Y[t * out + o] = __float2half(v);
}

// q' . k' for one head: `q` is already rotated; the key row `k` (hd values) is rotated here by its position's c, s.
static __device__ float score(const float *q, const half *k, const float *c, const float *s, u32 half_hd) {
    float sum = 0;
    for (u32 d = 0; d < half_hd; d++) {
        float a = F(k[d]), b = F(k[d + half_hd]);
        sum += q[d] * (a * c[d] - b * s[d]) + q[d + half_hd] * (b * c[d] + a * s[d]);
    }
    return sum;
}

// One thread per (token, head): two passes over the keys of the token's window (the largest score, then the sums).
extern "C" __global__ void attention(const half *qkv, const u16 *pos, const u32 *win, const float *cos, const float *sin, half *ctx,
                                     const u32 *tiles, u32 T, u32 S, u32 W, u32 heads) {  // tiles: not used here
    size_t t = ROW;
    u32 a = COL;
    if (t >= T || a >= heads) return;
    u32 hd = W / heads, hh = hd / 2, s = 0;
    while (s + 1 < S && win[s + 1] <= t) s++;
    size_t first = win[s], end = win[s + 1], row = 3 * (size_t)W;
    float q[64], acc[64];  // hd <= 64 (the host checks)
    const half *x = qkv + t * row + a * hd;
    for (u32 d = 0; d < hh; d++) {
        float c = cos[pos[t] * hh + d], sn = sin[pos[t] * hh + d];
        q[d] = F(x[d]) * c - F(x[d + hh]) * sn;
        q[d + hh] = F(x[d + hh]) * c + F(x[d]) * sn;
        acc[d] = acc[d + hh] = 0;
    }
    const half *k = qkv + W + a * hd, *v = qkv + 2 * W + a * hd;
    float top = -3.0e38f, total = 0;
    for (size_t j = first; j < end; j++) top = fmaxf(top, score(q, k + j * row, cos + pos[j] * hh, sin + pos[j] * hh, hh));
    for (size_t j = first; j < end; j++) {
        float p = expf(score(q, k + j * row, cos + pos[j] * hh, sin + pos[j] * hh, hh) - top);
        total += p;
        for (u32 d = 0; d < hd; d++) acc[d] += p * F(v[j * row + d]);
    }
    for (u32 d = 0; d < hd; d++) ctx[t * W + a * hd + d] = __float2half(acc[d] / total);
}

// One thread per residue row: find the (at most 8) tokens that blend into it, then sum each column in FP32.
extern "C" __global__ void blend(const half *h, const u32 *tok_res, const float *tok_w, half *hb, u32 T, u32 R, u32 W) {
    size_t r = ROW;
    if (r >= R) return;
    u32 tok[8], k = 0;
    for (u32 t = 0; t < T; t++)
        if (tok_res[t] == r && tok_w[t] != 0 && k < 8) tok[k++] = t;
    for (u32 c = 0; c < W; c++) {
        float sum = 0;
        for (u32 i = 0; i < k; i++) sum += tok_w[tok[i]] * F(h[(size_t)tok[i] * W + c]);
        hb[r * W + c] = __float2half(sum);
    }
}

// One thread per output element; an attention slot recomputes the protein's scores (twice: the largest, then the sums).
// With `att`, the first column's thread of each slot also writes the scores of its head: att[r * pool_heads + j].
extern "C" __global__ void pool(const half *hb, const u32 *res, const float *key, half *pooled, float *att, u32 P, u32 W, u32 pool_heads) {
    size_t p = ROW;
    u32 e = COL, E = (1 + pool_heads) * W;
    if (p >= P || e >= E) return;
    u32 slot = e / W, c = e % W, n = res[p + 1] - res[p];
    const half *rows = hb + (size_t)res[p] * W;
    float sum = 0, total = n;
    if (slot == 0) {
        for (u32 i = 0; i < n; i++) sum += F(rows[(size_t)i * W + c]);
    } else {
        const float *k = key + (size_t)(slot - 1) * W;
        float top = -3.0e38f;
        for (u32 i = 0; i < n; i++) {
            float a = 0;
            for (u32 j = 0; j < W; j++) a += F(rows[(size_t)i * W + j]) * k[j];
            top = fmaxf(top, a);
        }
        total = 0;
        for (u32 i = 0; i < n; i++) {
            float a = 0;
            for (u32 j = 0; j < W; j++) a += F(rows[(size_t)i * W + j]) * k[j];
            float w = expf(a - top);
            if (att && c == 0) att[((size_t)res[p] + i) * pool_heads + slot - 1] = a;
            total += w;
            sum += w * F(rows[(size_t)i * W + c]);
        }
    }
    pooled[p * E + e] = __float2half(sum / total);
}

extern "C" __global__ void sigmoid(const half *logits, float *scores, u32 n) {
    size_t i = ROW;
    if (i < n) scores[i] = 1.0f / (1.0f + expf(-F(logits[i])));
}
