// The memory-bound kernels: embed, widen, layernorm, blend, pool, sigmoid. Each reads its input once from card memory
// in 16-byte pieces and writes its output once. Launch geometry for each is in KERNELS.md and above each entry point.
#include "common.h"

#define ROWS_BLOCK 256  // threads per block for embed, widen, layernorm, blend, sigmoid

// ---------------------------------------------------------------------------------------------------------------------
// embed: h[t] = table[ids[t]].   block (256, 1), grid (ceil(T / 8), 1): a block copies 8 rows.   W % 8 == 0.
#define EMBED_ROWS 8
extern "C" __global__ void embed(const u32* ids, const V16* table, V16* h, u32 T, u32 W) {
    u32 per_row = W >> 3;
    u32 t0 = blockIdx.x * EMBED_ROWS;
    for (u32 i = threadIdx.x; i < EMBED_ROWS * per_row; i += ROWS_BLOCK) {
        u32 t = t0 + i / per_row, c = i % per_row;
        if (t >= T) return;
        h[(u64)t * per_row + c] = table[(u64)ids[t] * per_row + c];
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// widen: dst[i] = (FP16) src[i], exact for int8.   block (256, 1), grid (ceil(n / 4096), 1): 16 values per thread.
INL u32 widen2(u32 w, int shift) {  // bytes at bits shift, shift + 8 of w -> two FP16
    int x = ((int)(w << (24 - shift))) >> 24, y = ((int)(w << (16 - shift))) >> 24;
    u32 r;
    asm("{ .reg .f16 l, h; cvt.rn.f16.s32 l, %1; cvt.rn.f16.s32 h, %2; mov.b32 %0, {l, h}; }" : "=r"(r) : "r"(x), "r"(y));
    return r;
}
extern "C" __global__ void widen(const i8* src, u16* dst, u32 n) {
    u64 i = ((u64)blockIdx.x * ROWS_BLOCK + threadIdx.x) * 16;
    if (i >= n) return;
    if (i + 16 <= n) {
        V16 s = *(const V16*)(src + i);
        V16 lo_, hi_;
        lo_.a = widen2(s.a, 0), lo_.b = widen2(s.a, 16), lo_.c = widen2(s.b, 0), lo_.d = widen2(s.b, 16);
        hi_.a = widen2(s.c, 0), hi_.b = widen2(s.c, 16), hi_.c = widen2(s.d, 0), hi_.d = widen2(s.d, 16);
        V16* d = (V16*)(dst + i);
        d[0] = lo_, d[1] = hi_;
    } else {
        for (; i < n; i++) {
            u16 r;
            asm("cvt.rn.f16.s32 %0, %1;" : "=h"(r) : "r"((int)src[i]));
            dst[i] = r;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// sigmoid: scores[i] = 1 / (1 + exp(-logits[i])), FP16 in, FP32 out.   block (256, 1), grid (ceil(n / 2048), 1).
INL f32 sigmoid1(f32 x) { return rcp(1.0f + ex2(-LOG2E * x)); }
extern "C" __global__ void sigmoid(const u16* logits, f32* scores, u32 n) {
    u64 i = ((u64)blockIdx.x * ROWS_BLOCK + threadIdx.x) * 8;
    if (i >= n) return;
    if (i + 8 <= n) {
        V16 s = *(const V16*)(logits + i);
        float4 a, b;
        a.x = sigmoid1(lo(s.a)), a.y = sigmoid1(hi(s.a)), a.z = sigmoid1(lo(s.b)), a.w = sigmoid1(hi(s.b));
        b.x = sigmoid1(lo(s.c)), b.y = sigmoid1(hi(s.c)), b.z = sigmoid1(lo(s.d)), b.w = sigmoid1(hi(s.d));
        float4* d = (float4*)(scores + i);
        d[0] = a, d[1] = b;
    } else {
        for (; i < n; i++) scores[i] = sigmoid1(h2f(logits[i]));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// layernorm: out[r] = (in[r] - mean) / sqrt(var + eps) * gain + bias over each row of W; FP32 inside.
// One warp per row: block (256, 1), grid (ceil(n / 8), 1). W % 8 == 0. `out` may be `in`.
// The row is read from card memory once; the second and third sweeps over it (deviations, then the output) come from
// the L1 cache of the same SM. The variance is the sum of squared deviations from the mean (no E[x^2] - mean^2).
extern "C" __global__ void layernorm(const V16* in, const float4* gain, const float4* bias, V16* out, u32 n, u32 W, f32 eps) {
    u32 row = blockIdx.x * (ROWS_BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    u32 per_row = W >> 3;
    const V16* x = in + (u64)row * per_row;
    f32 s = 0.f;
    for (u32 c = lane; c < per_row; c += 32) {
        V16 v = x[c];
        s += ((lo(v.a) + hi(v.a)) + (lo(v.b) + hi(v.b))) + ((lo(v.c) + hi(v.c)) + (lo(v.d) + hi(v.d)));
    }
    f32 mean = warp_sum(s) / (f32)W;
    f32 q = 0.f;
    for (u32 c = lane; c < per_row; c += 32) {
        V16 v = x[c];
        f32 d0 = lo(v.a) - mean, d1 = hi(v.a) - mean, d2 = lo(v.b) - mean, d3 = hi(v.b) - mean;
        f32 d4 = lo(v.c) - mean, d5 = hi(v.c) - mean, d6 = lo(v.d) - mean, d7 = hi(v.d) - mean;
        q += ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) + ((d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7));
    }
    f32 inv = rsq(warp_sum(q) / (f32)W + eps);
    V16* y = out + (u64)row * per_row;
    for (u32 c = lane; c < per_row; c += 32) {
        V16 v = x[c];
        float4 g0 = gain[2 * c], g1 = gain[2 * c + 1], b0 = bias[2 * c], b1 = bias[2 * c + 1];
        V16 o;
        o.a = pack((lo(v.a) - mean) * inv * g0.x + b0.x, (hi(v.a) - mean) * inv * g0.y + b0.y);
        o.b = pack((lo(v.b) - mean) * inv * g0.z + b0.z, (hi(v.b) - mean) * inv * g0.w + b0.w);
        o.c = pack((lo(v.c) - mean) * inv * g1.x + b1.x, (hi(v.c) - mean) * inv * g1.y + b1.y);
        o.d = pack((lo(v.d) - mean) * inv * g1.z + b1.z, (hi(v.d) - mean) * inv * g1.w + b1.w);
        y[c] = o;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// blend: hb[r] = sum over the tokens t with tok_res[t] == r of tok_w[t] * h[t]; every row r < R is written once, sums
// in FP32 with one rounding; tokens with weight 0 contribute nothing; at most BLEND_MAX (8) tokens per row.
// block (256, 1), grid (ceil(R / 64), 1): a block owns 64 rows of hb.   W % 8 == 0.
// tok_res maps tokens to rows, and a block needs the reverse, so it first scans tok_res (T entries, from the cache:
// the same 4 T bytes for every block) and lists the tokens of its rows in shared memory, sorted by token so that the
// summation order is fixed; then it reads each needed 16-byte piece of h once and writes each piece of hb once.
#define BLEND_ROWS 64
#define BLEND_MAX 8
extern "C" __global__ void blend(const V16* h, const u32* tok_res, const f32* tok_w, V16* hb, u32 T, u32 R, u32 W) {
    __shared__ u32 cnt[BLEND_ROWS];
    __shared__ u32 tok[BLEND_ROWS][BLEND_MAX];
    __shared__ f32 wgt[BLEND_ROWS][BLEND_MAX];
    u32 tid = threadIdx.x, r0 = blockIdx.x * BLEND_ROWS, per_row = W >> 3;
    if (tid < BLEND_ROWS) cnt[tid] = 0;
    __syncthreads();
    for (u32 t = tid; t < T; t += ROWS_BLOCK) {
        u32 r = tok_res[t] - r0;
        if (r < BLEND_ROWS && tok_w[t] != 0.f) {
            u32 slot = atomicAdd(&cnt[r], 1u);
            if (slot < BLEND_MAX) tok[r][slot] = t;
        }
    }
    __syncthreads();
    if (tid < BLEND_ROWS) {  // thread r orders the tokens of row r and fetches their weights
        u32 m = min(cnt[tid], (u32)BLEND_MAX);
        for (u32 i = 1; i < m; i++) {
            u32 v = tok[tid][i], j = i;
            for (; j > 0 && tok[tid][j - 1] > v; j--) tok[tid][j] = tok[tid][j - 1];
            tok[tid][j] = v;
        }
        for (u32 i = 0; i < m; i++) wgt[tid][i] = tok_w[tok[tid][i]];
        cnt[tid] = m;
    }
    __syncthreads();
    for (u32 i = tid; i < BLEND_ROWS * per_row; i += ROWS_BLOCK) {
        u32 r = i / per_row, c = i % per_row;
        if (r0 + r >= R) return;
        f32 a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        u32 m = cnt[r];
        for (u32 k = 0; k < m; k++) {
            f32 w = wgt[r][k];
            V16 v = h[(u64)tok[r][k] * per_row + c];
            a0 = fma_(w, lo(v.a), a0), a1 = fma_(w, hi(v.a), a1), a2 = fma_(w, lo(v.b), a2), a3 = fma_(w, hi(v.b), a3);
            a4 = fma_(w, lo(v.c), a4), a5 = fma_(w, hi(v.c), a5), a6 = fma_(w, lo(v.d), a6), a7 = fma_(w, hi(v.d), a7);
        }
        V16 o;
        o.a = pack(a0, a1), o.b = pack(a2, a3), o.c = pack(a4, a5), o.d = pack(a6, a7);
        hb[(u64)(r0 + r) * per_row + c] = o;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// pool: pooled[p] = [ mean over the protein's residue rows | for each pooling head j: sum_r softmax_r(hb[r] . key[j]) hb[r] ]
// and, when `att` is not null, the heads' scores att[r * pool_heads + j] = hb[r] . key[j] (FP32; the host makes the
// attention focus from them). One block per protein: block (320, 1), grid (P, 1). Requires W % 8 == 0, W <= 8 * POOL_BLOCK = 2560 and
// pool_heads <= POOL_HEADS (4). Thread i owns columns 8i .. 8i+7 of every row and keeps their running sums in
// registers; rows are taken POOL_G at a time: partial dot products -> block reduction -> running-maximum softmax
// weights (computed once, by warp 0) -> weighted accumulation. Each row is read once.
#define POOL_BLOCK 320
#define POOL_HEADS 4
#define POOL_G 4
#define POOL_WARPS (POOL_BLOCK / 32)

extern "C" __global__ void pool(const V16* hb, const u32* res, const f32* key, V16* pooled, f32* att, u32 P, u32 W, u32 pool_heads) {
    __shared__ f32 part[POOL_WARPS][POOL_G * POOL_HEADS];  // per-warp partial dot products
    __shared__ f32 wgt[POOL_G * POOL_HEADS];                // softmax numerators of this step, [g][j]
    __shared__ f32 fac[POOL_HEADS];                         // rescale of the running sums when the maximum grew
    __shared__ f32 top[POOL_HEADS], tot[POOL_HEADS];        // running maximum and total weight per head
    u32 p = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (p >= P) return;
    u32 per_row = W >> 3;
    bool own = tid < per_row;
    u32 r0 = res[p], r1 = res[p + 1];
    f32 k[POOL_HEADS][8];
    for (u32 j = 0; j < POOL_HEADS; j++)
        for (u32 e = 0; e < 8; e++) k[j][e] = (own && j < pool_heads) ? key[(u64)j * W + tid * 8 + e] : 0.f;
    f32 mean[8], slot[POOL_HEADS][8];
    for (u32 e = 0; e < 8; e++) {
        mean[e] = 0.f;
        for (u32 j = 0; j < POOL_HEADS; j++) slot[j][e] = 0.f;
    }
    if (tid < POOL_HEADS) top[tid] = NEG_BIG, tot[tid] = 0.f;
    __syncthreads();
    for (u32 r = r0; r < r1; r += POOL_G) {
        f32 x[POOL_G][8];
        f32 d[POOL_G][POOL_HEADS];
        for (u32 g = 0; g < POOL_G; g++) {
            V16 v = {0, 0, 0, 0};
            if (own && r + g < r1) v = hb[(u64)(r + g) * per_row + tid];
            x[g][0] = lo(v.a), x[g][1] = hi(v.a), x[g][2] = lo(v.b), x[g][3] = hi(v.b);
            x[g][4] = lo(v.c), x[g][5] = hi(v.c), x[g][6] = lo(v.d), x[g][7] = hi(v.d);
            for (u32 j = 0; j < POOL_HEADS; j++) {
                f32 s = 0.f;
                for (u32 e = 0; e < 8; e++) s = fma_(x[g][e], k[j][e], s);
                d[g][j] = warp_sum(s);
            }
        }
        if (lane == 0)
            for (u32 g = 0; g < POOL_G; g++)
                for (u32 j = 0; j < POOL_HEADS; j++) part[warp][g * POOL_HEADS + j] = d[g][j];
        __syncthreads();
        if (tid < POOL_HEADS) {  // thread j finishes head j: block totals, new maximum, weights
            f32 s[POOL_G], m = top[tid], m_new = m;
            for (u32 g = 0; g < POOL_G; g++) {
                f32 a = 0.f;
                for (u32 w = 0; w < POOL_WARPS; w++) a += part[w][g * POOL_HEADS + tid];
                s[g] = (r + g < r1) ? a : NEG_BIG;
                m_new = fmax_(m_new, s[g]);
                if (att && tid < pool_heads && r + g < r1) att[(u64)(r + g) * pool_heads + tid] = a;
            }
            f32 f = ex2((m - m_new) * LOG2E), t = tot[tid] * f;
            for (u32 g = 0; g < POOL_G; g++) {
                f32 e = (r + g < r1) ? ex2((s[g] - m_new) * LOG2E) : 0.f;
                wgt[g * POOL_HEADS + tid] = e;
                t += e;
            }
            fac[tid] = f, top[tid] = m_new, tot[tid] = t;
        }
        __syncthreads();
        for (u32 j = 0; j < POOL_HEADS; j++) {
            f32 f = fac[j];
            for (u32 e = 0; e < 8; e++) slot[j][e] *= f;
            for (u32 g = 0; g < POOL_G; g++) {
                f32 w = wgt[g * POOL_HEADS + j];
                for (u32 e = 0; e < 8; e++) slot[j][e] = fma_(w, x[g][e], slot[j][e]);
            }
        }
        for (u32 g = 0; g < POOL_G; g++)
            for (u32 e = 0; e < 8; e++) mean[e] += x[g][e];
        __syncthreads();  // part / wgt / fac are rewritten by the next step
    }
    if (!own) return;
    V16* dst = pooled + (u64)p * (1 + pool_heads) * per_row + tid;
    f32 inv = 1.0f / (f32)(r1 - r0);
    V16 o;
    o.a = pack(mean[0] * inv, mean[1] * inv), o.b = pack(mean[2] * inv, mean[3] * inv);
    o.c = pack(mean[4] * inv, mean[5] * inv), o.d = pack(mean[6] * inv, mean[7] * inv);
    dst[0] = o;
    for (u32 j = 0; j < pool_heads && j < POOL_HEADS; j++) {
        f32 it = 1.0f / tot[j];
        o.a = pack(slot[j][0] * it, slot[j][1] * it), o.b = pack(slot[j][2] * it, slot[j][3] * it);
        o.c = pack(slot[j][4] * it, slot[j][5] * it), o.d = pack(slot[j][6] * it, slot[j][7] * it);
        dst[(u64)(1 + j) * per_row] = o;
    }
}
