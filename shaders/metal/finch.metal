// Apple Metal compute kernels for finch (Apple Silicon M1..M4 and Intel/AMD Mac GPUs, Metal 2.3+).
//
// Full GPU forward pass (tokens -> GO scores):
//   embed -> layers (layernorm, linear[_simd], rotary, attention[_tiled], linear[_simd]+res,
//                    layernorm, linear[_simd]+gelu, linear[_simd]+res)
//         -> final_ln -> blend -> pool -> head_ln -> head_dense(erf-GELU) -> head_out -> sigmoid.
//
// Fast kernels for Apple Silicon (MTLGPUFamilyApple7+):
//   - finch_linear_simd: 64x64x32 tiled GEMM using hardware 8x8 simdgroup_matrix
//     (simdgroup_half8x8 x simdgroup_half8x8 -> simdgroup_float8x8, bank-conflict-free padded
//      threadgroup memory, exact int8->half on-the-fly widening, fused GELU/residual/sigmoid).
//   - finch_attention_tiled: 32x32 threadgroup-tiled online FlashAttention caching K/V once per
//     32-token simdgroup (up to 32x less global K/V traffic on long windows).
//
// Portable FP32 kernels (Intel/AMD Macs, head layers, and FINCH_METAL_REF=1 reference testing):
//   - finch_linear: 8x4 register-blocked FP32 GEMM over packed char4 int8 weights.
//   - finch_attention: direct per-(head, token) online FlashAttention.
#ifndef FINCH_METAL_HOST_TEST
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#endif

// ---- Helpers: accurate FP32 erf-GELU, tanh-GELU, and overflow-safe sigmoid ----

static inline float gelu_tanh(float v) {
    float u = clamp(0.7978845608028654f * fma(0.044715f * v * v, v, v), -10.0f, 10.0f);
    return 0.5f * v * (1.0f + tanh(u));
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7 in FP32).
static inline float erf_approx(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float p = fma(t, 1.061405429f, -1.453152027f);
    p = fma(t, p, 1.421413741f);
    p = fma(t, p, -0.284496736f);
    p = fma(t, p, 0.254829592f);
    float y = 1.0f - p * t * exp(-ax * ax);
    return sign * y;
}

static inline float gelu_erf(float v) {
    return 0.5f * v * (1.0f + erf_approx(v * 0.7071067811865475f));
}

static inline float sigmoid_safe(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp(-x));
    } else {
        float e = exp(x);
        return e / (1.0f + e);
    }
}

static inline float apply_act(float v, uint flags) {
    if ((flags & 1u) != 0u) return gelu_tanh(v);
    if ((flags & 4u) != 0u) return gelu_erf(v);
    if ((flags & 8u) != 0u) return sigmoid_safe(v);
    return v;
}

// =================================================================================================
// 1. finch_embed: x[t][i] = table[ids[t]][i]
// =================================================================================================

struct EmbedParams {
    uint row0;
    uint rows;
    uint width;
};

kernel void finch_embed(
    device const uint*   ids   [[buffer(0)]],
    device const float*  table [[buffer(1)]],
    device float*        x     [[buffer(2)]],
    constant EmbedParams& P    [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint r = gid.y;
    if (i < P.width && r < P.rows) {
        uint t = P.row0 + r;
        x[t * P.width + i] = table[ids[t] * P.width + i];
    }
}

// =================================================================================================
// 2. finch_layernorm: 256-thread workgroup per row using hardware simd_sum
// =================================================================================================

struct NormParams {
    uint  row0;
    uint  rows;
    uint  width;
    float eps;
};

kernel void finch_layernorm(
    device const float* x   [[buffer(0)]],
    device const float* gb  [[buffer(1)]],
    device float*       y   [[buffer(2)]],
    constant NormParams& P  [[buffer(3)]],
    uint2 tg_id             [[threadgroup_position_in_grid]],
    uint  lane              [[thread_index_in_threadgroup]],
    uint  simd_lane         [[thread_index_in_simdgroup]],
    uint  simd_id           [[simdgroup_index_in_threadgroup]],
    uint  simds_per_tg      [[simdgroups_per_threadgroup]])
{
    if (tg_id.y >= P.rows) return;
    threadgroup float part[32];
    uint base = (P.row0 + tg_id.y) * P.width;

    float s = 0.0f;
    for (uint i = lane; i < P.width; i += 256) {
        s += x[base + i];
    }
    s = simd_sum(s);
    if (simd_lane == 0) part[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (uint j = 0; j < simds_per_tg; j++) total += part[j];
    float mean = total / float(P.width);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    s = 0.0f;
    for (uint i = lane; i < P.width; i += 256) {
        float d = x[base + i] - mean;
        s = fma(d, d, s);
    }
    s = simd_sum(s);
    if (simd_lane == 0) part[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    total = 0.0f;
    for (uint j = 0; j < simds_per_tg; j++) total += part[j];
    float inv = rsqrt(total / float(P.width) + P.eps);

    for (uint i = lane; i < P.width; i += 256) {
        y[base + i] = fma((x[base + i] - mean) * inv, gb[i], gb[P.width + i]);
    }
}

// =================================================================================================
// 3A. finch_linear_simd: Apple Silicon hardware 8x8 simdgroup_matrix GEMM
//     Tile: BM=64 rows x BN=64 outputs x BK=32 inner, 4 simdgroups (128 threads, 2x2 of 32x32).
//     Threadgroup SRAM: As[64][36] (half) + Bs[64][36] (half) + Cs[4][64] (float) = 10 KiB.
//     Exact int8 -> half widening on cooperative load; exact FP32 accumulation in simdgroup_float8x8.
// =================================================================================================

struct LinearParams {
    uint row0;
    uint rows;
    uint n_in4;
    uint n_out;
    uint flags; // bit 0: tanh-GELU, bit 1: add to y, bit 2: erf-GELU, bit 3: sigmoid
};

kernel void finch_linear_simd(
    device const float*  x   [[buffer(0)]],
    device const char*   w   [[buffer(1)]],
    device const float*  sb  [[buffer(2)]],
    device float*        y   [[buffer(3)]],
    constant LinearParams& P [[buffer(4)]],
    uint2 tg_id              [[threadgroup_position_in_grid]],
    uint  tid                [[thread_index_in_threadgroup]],
    uint  simd_lane          [[thread_index_in_simdgroup]],
    uint  simd_id            [[simdgroup_index_in_threadgroup]])
{
    const uint n_in = P.n_in4 * 4;
    const uint m0 = tg_id.y * 64;
    const uint n0 = tg_id.x * 64;
    if (m0 >= P.rows || n0 >= P.n_out) return;

    // +4 half padding avoids 32-bank threadgroup memory conflicts during simdgroup_load.
    threadgroup half  As[64][36];
    threadgroup half  Bs[64][36];
    threadgroup float Cs[4][64];

    const uint sg_m = (simd_id >> 1) * 32; // 0 or 32
    const uint sg_n = (simd_id & 1u) * 32; // 0 or 32

    simdgroup_float8x8 acc[4][4];
    for (uint mi = 0; mi < 4; mi++) {
        for (uint ni = 0; ni < 4; ni++) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // 128 threads load 64x32 = 2048 elements = 512 vec4s (4 vec4s per thread per K-tile).
    for (uint k0 = 0; k0 < n_in; k0 += 32) {
        for (uint step = 0; step < 4; step++) {
            uint idx4 = tid + step * 128; // 0..511
            uint row = idx4 >> 3;         // 0..63
            uint col = (idx4 & 7u) << 2;  // 0, 4, ..., 28

            uint gm = m0 + row;
            if (gm < P.rows && k0 + col + 3 < n_in) {
                device const float* xp = x + (P.row0 + gm) * n_in + k0 + col;
                As[row][col + 0] = half(xp[0]);
                As[row][col + 1] = half(xp[1]);
                As[row][col + 2] = half(xp[2]);
                As[row][col + 3] = half(xp[3]);
            } else {
                for (uint c = 0; c < 4; c++) {
                    As[row][col + c] = (gm < P.rows && k0 + col + c < n_in)
                        ? half(x[(P.row0 + gm) * n_in + k0 + col + c]) : half(0.0f);
                }
            }

            uint gn = n0 + row;
            if (gn < P.n_out && k0 + col + 3 < n_in) {
                device const char* wp = w + gn * n_in + k0 + col;
                Bs[row][col + 0] = half(wp[0]);
                Bs[row][col + 1] = half(wp[1]);
                Bs[row][col + 2] = half(wp[2]);
                Bs[row][col + 3] = half(wp[3]);
            } else {
                for (uint c = 0; c < 4; c++) {
                    Bs[row][col + c] = (gn < P.n_out && k0 + col + c < n_in)
                        ? half(w[gn * n_in + k0 + col + c]) : half(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a_frag[4];
            simdgroup_half8x8 b_frag[4];
            for (uint mi = 0; mi < 4; mi++) {
                simdgroup_load(a_frag[mi], &As[sg_m + mi * 8][kk], 36);
            }
            for (uint ni = 0; ni < 4; ni++) {
                // Bs is [n][k]; transpose=true loads [k][n] for A[m,k] * B[k,n].
                simdgroup_load(b_frag[ni], &Bs[sg_n + ni * 8][kk], 36, ulong2(0, 0), true);
            }
            for (uint mi = 0; mi < 4; mi++) {
                for (uint ni = 0; ni < 4; ni++) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: stage each 8x8 tile through Cs[simd_id][64] (each of the 32 lanes writes 2 elements).
    for (uint mi = 0; mi < 4; mi++) {
        for (uint ni = 0; ni < 4; ni++) {
            simdgroup_store(acc[mi][ni], &Cs[simd_id][0], 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pass = 0; pass < 2; pass++) {
                uint e = simd_lane + pass * 32; // 0..63
                uint lm = e >> 3;
                uint ln = e & 7u;
                uint gm = m0 + sg_m + mi * 8 + lm;
                uint gn = n0 + sg_n + ni * 8 + ln;
                if (gm < P.rows && gn < P.n_out) {
                    float v = fma(Cs[simd_id][e], sb[gn], sb[P.n_out + gn]);
                    v = apply_act(v, P.flags);
                    uint at = (P.row0 + gm) * P.n_out + gn;
                    if ((P.flags & 2u) != 0u) v += y[at];
                    y[at] = v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =================================================================================================
// 3B. finch_linear: Portable FP32 8x4 register-blocked GEMM (Intel/AMD Macs, head, FINCH_METAL_REF)
// =================================================================================================

static inline void store_row4(
    uint r, uint o0, float4 sum,
    device const float* sb,
    device float* y,
    constant LinearParams& P)
{
    if (r >= P.rows) return;
    float vals[4] = { sum.x, sum.y, sum.z, sum.w };
    for (uint o = 0; o < 4 && o0 + o < P.n_out; o++) {
        float v = fma(vals[o], sb[o0 + o], sb[P.n_out + o0 + o]);
        v = apply_act(v, P.flags);
        uint at = (P.row0 + r) * P.n_out + o0 + o;
        if ((P.flags & 2u) != 0u) v += y[at];
        y[at] = v;
    }
}

kernel void finch_linear(
    device const float4* x   [[buffer(0)]],
    device const char4*  w   [[buffer(1)]],
    device const float*  sb  [[buffer(2)]],
    device float*        y   [[buffer(3)]],
    constant LinearParams& P [[buffer(4)]],
    uint2 gid                [[thread_position_in_grid]])
{
    uint o0 = gid.x * 4;
    uint r0 = gid.y * 8;
    if (o0 >= P.n_out || r0 >= P.rows) return;

    uint w0 = min(o0 + 0, P.n_out - 1) * P.n_in4;
    uint w1 = min(o0 + 1, P.n_out - 1) * P.n_in4;
    uint w2 = min(o0 + 2, P.n_out - 1) * P.n_in4;
    uint w3 = min(o0 + 3, P.n_out - 1) * P.n_in4;

    uint x0 = (P.row0 + min(r0 + 0, P.rows - 1)) * P.n_in4;
    uint x1 = (P.row0 + min(r0 + 1, P.rows - 1)) * P.n_in4;
    uint x2 = (P.row0 + min(r0 + 2, P.rows - 1)) * P.n_in4;
    uint x3 = (P.row0 + min(r0 + 3, P.rows - 1)) * P.n_in4;
    uint x4 = (P.row0 + min(r0 + 4, P.rows - 1)) * P.n_in4;
    uint x5 = (P.row0 + min(r0 + 5, P.rows - 1)) * P.n_in4;
    uint x6 = (P.row0 + min(r0 + 6, P.rows - 1)) * P.n_in4;
    uint x7 = (P.row0 + min(r0 + 7, P.rows - 1)) * P.n_in4;

    float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
    float4 s4 = float4(0.0f), s5 = float4(0.0f), s6 = float4(0.0f), s7 = float4(0.0f);

    for (uint k = 0; k < P.n_in4; k++) {
        float4 ww0 = float4(w[w0 + k]);
        float4 ww1 = float4(w[w1 + k]);
        float4 ww2 = float4(w[w2 + k]);
        float4 ww3 = float4(w[w3 + k]);

        float4 a0 = x[x0 + k];
        s0 += float4(dot(ww0, a0), dot(ww1, a0), dot(ww2, a0), dot(ww3, a0));
        float4 a1 = x[x1 + k];
        s1 += float4(dot(ww0, a1), dot(ww1, a1), dot(ww2, a1), dot(ww3, a1));
        float4 a2 = x[x2 + k];
        s2 += float4(dot(ww0, a2), dot(ww1, a2), dot(ww2, a2), dot(ww3, a2));
        float4 a3 = x[x3 + k];
        s3 += float4(dot(ww0, a3), dot(ww1, a3), dot(ww2, a3), dot(ww3, a3));
        float4 a4 = x[x4 + k];
        s4 += float4(dot(ww0, a4), dot(ww1, a4), dot(ww2, a4), dot(ww3, a4));
        float4 a5 = x[x5 + k];
        s5 += float4(dot(ww0, a5), dot(ww1, a5), dot(ww2, a5), dot(ww3, a5));
        float4 a6 = x[x6 + k];
        s6 += float4(dot(ww0, a6), dot(ww1, a6), dot(ww2, a6), dot(ww3, a6));
        float4 a7 = x[x7 + k];
        s7 += float4(dot(ww0, a7), dot(ww1, a7), dot(ww2, a7), dot(ww3, a7));
    }

    store_row4(r0 + 0, o0, s0, sb, y, P);
    store_row4(r0 + 1, o0, s1, sb, y, P);
    store_row4(r0 + 2, o0, s2, sb, y, P);
    store_row4(r0 + 3, o0, s3, sb, y, P);
    store_row4(r0 + 4, o0, s4, sb, y, P);
    store_row4(r0 + 5, o0, s5, sb, y, P);
    store_row4(r0 + 6, o0, s6, sb, y, P);
    store_row4(r0 + 7, o0, s7, sb, y, P);
}

// =================================================================================================
// 4. finch_rotary: in-place rotary position embedding on q and k
// =================================================================================================

struct RotaryParams {
    uint row0;
    uint rows;
    uint width;
    uint pairs;
};

kernel void finch_rotary(
    device float*         qkv [[buffer(0)]],
    device const float*   rot [[buffer(1)]],
    device const uint2*   tok [[buffer(2)]],
    constant RotaryParams& P  [[buffer(3)]],
    uint2 gid                 [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint r = gid.y;
    if (i >= P.width || r >= P.rows) return;
    uint t = P.row0 + r;
    uint d = i % P.pairs;
    uint at = t * 3 * P.width + (i / P.pairs) * 2 * P.pairs + d;
    uint p = (t - tok[t].x) * P.pairs + d;
    float c = rot[p];
    float s = rot[1024 * P.pairs + p];
    float a = qkv[at];
    float b = qkv[at + P.pairs];
    qkv[at]           = fma(a, c, -b * s);
    qkv[at + P.pairs] = fma(b, c,  a * s);
}

// =================================================================================================
// 5A. finch_attention_tiled: 32x32 threadgroup-tiled FlashAttention
//     32 queries per threadgroup cooperatively cache 32 K/V rows in threadgroup memory once
//     (16 KiB total), cutting global K/V memory bandwidth by up to 32x on long windows.
// =================================================================================================

struct AttentionParams {
    uint row0;
    uint rows;
    uint width4;
    uint hd4; // head_dim / 4, <= 16
};

kernel void finch_attention_tiled(
    device const float4*     qkv [[buffer(0)]],
    device const uint2*      tok [[buffer(1)]],
    device float4*           ctx [[buffer(2)]],
    constant AttentionParams& P  [[buffer(3)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_threadgroup]])
{
    threadgroup float4 Ks[32][16];
    threadgroup float4 Vs[32][16];
    threadgroup uint   k_bounds[2]; // [min_start, max_end] across the 32 queries

    uint h = tg_id.x;
    uint r = tg_id.y * 32 + lane;
    bool valid = r < P.rows;
    uint t = P.row0 + min(r, P.rows - 1);
    uint2 span = valid ? tok[t] : uint2(0xFFFFFFFFu, 0u);
    uint hd4 = P.hd4;

    // Find union [k_min, k_max) of all windows touched by this 32-query tile.
    uint my_start = valid ? span.x : 0xFFFFFFFFu;
    uint my_end   = valid ? (span.x + span.y) : 0u;
    // Portable reduction via threadgroup scratch (works on any simd_width: 8/16/32/64).
    threadgroup uint t_min[32];
    threadgroup uint t_max[32];
    t_min[lane] = my_start;
    t_max[lane] = my_end;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint mn = 0xFFFFFFFFu, mx = 0u;
        for (uint i = 0; i < 32; i++) {
            if (t_min[i] < mn) mn = t_min[i];
            if (t_max[i] > mx) mx = t_max[i];
        }
        k_bounds[0] = mn;
        k_bounds[1] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint k_min = k_bounds[0];
    uint k_max = k_bounds[1];
    if (k_min >= k_max) return;

    float4 q[16];
    float4 acc[16];
    uint q_base = t * 3 * P.width4 + h * hd4;
    for (uint i = 0; i < hd4; i++) {
        q[i] = valid ? qkv[q_base + i] : float4(0.0f);
        acc[i] = float4(0.0f);
    }

    float top = 0.0f;
    float total = 0.0f;
    bool started = false;

    for (uint kv0 = k_min; kv0 < k_max; kv0 += 32) {
        uint kj = kv0 + lane;
        if (kj < k_max) {
            uint k_base = kj * 3 * P.width4 + P.width4 + h * hd4;
            uint v_base = k_base + P.width4;
            for (uint i = 0; i < hd4; i++) {
                Ks[lane][i] = qkv[k_base + i];
                Vs[lane][i] = qkv[v_base + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            uint tile_end = min(kv0 + 32, k_max);
            uint j0 = max(kv0, span.x);
            uint j1 = min(tile_end, span.x + span.y);
            for (uint j = j0; j < j1; j++) {
                uint jj = j - kv0;
                float s = 0.0f;
                for (uint i = 0; i < hd4; i++) {
                    s += dot(q[i], Ks[jj][i]);
                }
                if (!started) {
                    started = true;
                    top = s;
                    total = 1.0f;
                    for (uint i = 0; i < hd4; i++) acc[i] = Vs[jj][i];
                } else if (s > top) {
                    float f = exp(top - s);
                    total = total * f + 1.0f;
                    for (uint i = 0; i < hd4; i++) acc[i] = fma(acc[i], float4(f), Vs[jj][i]);
                    top = s;
                } else {
                    float p = exp(s - top);
                    total += p;
                    for (uint i = 0; i < hd4; i++) acc[i] = fma(float4(p), Vs[jj][i], acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid && started) {
        float inv = 1.0f / total;
        uint out_base = t * P.width4 + h * hd4;
        for (uint i = 0; i < hd4; i++) {
            ctx[out_base + i] = acc[i] * inv;
        }
    }
}

// =================================================================================================
// 5B. finch_attention: direct FlashAttention (FINCH_METAL_REF=1 reference kernel)
// =================================================================================================

kernel void finch_attention(
    device const float4*     qkv [[buffer(0)]],
    device const uint2*      tok [[buffer(1)]],
    device float4*           ctx [[buffer(2)]],
    constant AttentionParams& P  [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    if (gid.y >= P.rows) return;
    uint h = gid.x;
    uint t = P.row0 + gid.y;
    uint2 span = tok[t];
    uint hd4 = P.hd4;

    float4 q[16];
    float4 acc[16];
    uint q_base = t * 3 * P.width4 + h * hd4;
    for (uint i = 0; i < hd4; i++) {
        q[i] = qkv[q_base + i];
        acc[i] = float4(0.0f);
    }

    float top = 0.0f;
    float total = 0.0f;
    for (uint j = span.x; j < span.x + span.y; j++) {
        uint k_base = j * 3 * P.width4 + P.width4 + h * hd4;
        uint v_base = k_base + P.width4;
        float s = 0.0f;
        for (uint i = 0; i < hd4; i++) {
            s += dot(q[i], qkv[k_base + i]);
        }
        if (j == span.x) {
            top = s;
            total = 1.0f;
            for (uint i = 0; i < hd4; i++) acc[i] = qkv[v_base + i];
        } else if (s > top) {
            float f = exp(top - s);
            total = total * f + 1.0f;
            for (uint i = 0; i < hd4; i++) acc[i] = fma(acc[i], float4(f), qkv[v_base + i]);
            top = s;
        } else {
            float p = exp(s - top);
            total += p;
            for (uint i = 0; i < hd4; i++) acc[i] = fma(float4(p), qkv[v_base + i], acc[i]);
        }
    }

    float inv = 1.0f / total;
    uint out_base = t * P.width4 + h * hd4;
    for (uint i = 0; i < hd4; i++) {
        ctx[out_base + i] = acc[i] * inv;
    }
}

// =================================================================================================
// 6. finch_blend: deterministic CSR window blending (tokens -> residues)
//    res_off[r]..res_off[r+1] indexes sorted (token_idx, weight) entries for residue r.
// =================================================================================================

struct BlendParams {
    uint residues;
    uint width;
};

kernel void finch_blend(
    device const float*  h       [[buffer(0)]],
    device const uint*   res_off [[buffer(1)]],
    device const uint*   res_tok [[buffer(2)]],
    device const float*  res_w   [[buffer(3)]],
    device float*        hb      [[buffer(4)]],
    constant BlendParams& P      [[buffer(5)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint r = gid.y;
    if (c >= P.width || r >= P.residues) return;
    uint a = res_off[r];
    uint b = res_off[r + 1];
    float acc = 0.0f;
    for (uint k = a; k < b; k++) {
        acc = fma(res_w[k], h[res_tok[k] * P.width + c], acc);
    }
    hb[r * P.width + c] = acc;
}

// =================================================================================================
// 7. finch_pool: residue mean + multi-head attention pooling per protein (256 threads / protein)
//    pooled[p] = [ mean_r hb[r] | for j in 0..pool_heads: sum_r softmax_r(hb[r] . key[j]) hb[r] ]
// =================================================================================================

struct PoolParams {
    uint proteins;
    uint width;
    uint pool_heads; // <= 8
};

kernel void finch_pool(
    device const float* hb     [[buffer(0)]],
    device const uint*  res    [[buffer(1)]],
    device const float* key    [[buffer(2)]],
    device float*       pooled [[buffer(3)]],
    constant PoolParams& P     [[buffer(4)]],
    uint  p                    [[threadgroup_position_in_grid]],
    uint  lane                 [[thread_index_in_threadgroup]],
    uint  simd_lane            [[thread_index_in_simdgroup]],
    uint  simd_id              [[simdgroup_index_in_threadgroup]],
    uint  simds_per_tg         [[simdgroups_per_threadgroup]])
{
    if (p >= P.proteins) return;
    threadgroup float part[32];
    threadgroup float top[8];
    threadgroup float tot[8];
    threadgroup float wgt[8];
    threadgroup float fac[8];

    uint r0 = res[p];
    uint r1 = res[p + 1];
    uint W = P.width;
    uint PH = P.pool_heads;
    device float* dst = pooled + p * (1 + PH) * W;

    // Zero output slots [0 .. 1 + PH)
    for (uint slot = 0; slot <= PH; slot++) {
        for (uint c = lane; c < W; c += 256) {
            dst[slot * W + c] = 0.0f;
        }
    }
    if (lane < PH) {
        top[lane] = 0.0f;
        tot[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = r0; r < r1; r++) {
        device const float* row = hb + r * W;
        // 1. Accumulate residue mean into slot 0
        for (uint c = lane; c < W; c += 256) {
            dst[c] += row[c];
        }
        // 2. Dot product row . key[j] for each pooling head j, updating online softmax
        for (uint j = 0; j < PH; j++) {
            device const float* kj = key + j * W;
            float s = 0.0f;
            for (uint c = lane; c < W; c += 256) {
                s = fma(row[c], kj[c], s);
            }
            s = simd_sum(s);
            if (simd_lane == 0) part[simd_id] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0) {
                float score = 0.0f;
                for (uint u = 0; u < simds_per_tg; u++) score += part[u];
                if (r == r0) {
                    top[j] = score;
                    tot[j] = 1.0f;
                    fac[j] = 0.0f;
                    wgt[j] = 1.0f;
                } else if (score > top[j]) {
                    float f = exp(top[j] - score);
                    tot[j] = tot[j] * f + 1.0f;
                    top[j] = score;
                    fac[j] = f;
                    wgt[j] = 1.0f;
                } else {
                    float w = exp(score - top[j]);
                    tot[j] += w;
                    fac[j] = 1.0f;
                    wgt[j] = w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float f = fac[j];
            float w = wgt[j];
            device float* slot = dst + (1 + j) * W;
            for (uint c = lane; c < W; c += 256) {
                slot[c] = fma(w, row[c], slot[c] * f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float inv_n = 1.0f / float(r1 - r0);
    for (uint c = lane; c < W; c += 256) {
        dst[c] *= inv_n;
    }
    for (uint j = 0; j < PH; j++) {
        float inv_t = 1.0f / tot[j];
        device float* slot = dst + (1 + j) * W;
        for (uint c = lane; c < W; c += 256) {
            slot[c] *= inv_t;
        }
    }
}

// =================================================================================================
// 8. finch_sigmoid: elementwise sigmoid (used when --dump taps raw logits before scores)
// =================================================================================================

struct SigmoidParams {
    uint count;
};

kernel void finch_sigmoid(
    device const float*  logits [[buffer(0)]],
    device float*        scores [[buffer(1)]],
    constant SigmoidParams& P   [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]])
{
    if (gid < P.count) {
        scores[gid] = sigmoid_safe(logits[gid]);
    }
}
