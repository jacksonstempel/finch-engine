// attention: per window and head, ctx = softmax(q' k'^T) v with rotary q', k'; head dimension 64.
// Scores never leave the registers: a warp computes a 16 x 64 block of scores with tensor cores into FP32
// accumulators, turns them into softmax numerators in place (running maximum per row, 2^x in FP32), and feeds the same
// registers, rounded to FP16, back to the tensor cores as the left operand of (probabilities x V).
//
// Work split: window-local tiles. Tokens are one list for the whole batch (windows concatenated, no padding). The host
// cuts it into tiles (`tile_list`: pairs first token, rows; at most ATT_ROWS = 128 rows): a window of 128 tokens or more
// is cut from its own first token into tiles of 128 rows (the last one shorter); runs of consecutive windows shorter
// than 128 tokens are packed into one tile while they fit. So no tile straddles a window boundary unless all its
// windows are short. The host orders the tiles by the number of keys they walk, most first (the longest blocks start
// first and the short ones fill in at the end), and block b handles tile b / heads, head b % heads (all heads of a tile
// run side by side and share its K and V rows in the L2 cache). The 8 warps of a block take 16 query rows each. Keys are
// walked in stages of ATT_KEYS (64) tokens starting at the first token of the tile's first window; a warp skips the
// stages outside its own rows' windows; where a stage is not entirely inside the window of every row of the warp (the
// end of a window, packed short windows), scores of keys outside a row's window are set to -infinity. Windows of any
// length from 1 to 1,024 tokens and any mix of them need no padding.
//
// Keys of a stage are prepared in shared memory by all threads while the stage before is being multiplied (two
// buffers): this head's K and V rows are copied by cp.async at the start of a step, the multiply of the current stage
// runs, then K is rotated in place (FP32 arithmetic, stored FP16). Queries are rotated once, straight into the
// registers that the tensor core takes them from, already multiplied by log2(e) so that the softmax needs only 2^x.
//
// Softmax bookkeeping per query row: `top`, a shift that follows the row's largest score so far. The score
// accumulators of a stage start from -top instead of 0, so the tensor core delivers score - top directly. While no
// score exceeds top (the usual case after a row's first stages; one vote for the whole warp), the numerators are
// 2^(score - top) with no further arithmetic; otherwise top moves up and the sums so far are scaled down. The
// denominator is accumulated by the tensor core as a 65th output column (V extended by a column of ones), from the
// same FP16-rounded numerators that multiply V.
//
// Launch: block = (256, 1), grid = (tiles * heads, 1), no dynamic shared memory; `tile_list` holds 2 u32 per tile.
// Requires: W / heads == 64; pointers 16-byte aligned; every token in exactly one tile. Touches nothing outside its
// arrays (keys outside a block's windows are zero-filled, not read).
#include "common.h"

#define ATT_WARPS 8
#define ATT_ROWS (16 * ATT_WARPS)
#define ATT_THREADS (32 * ATT_WARPS)
#define ATT_KEYS 64
#define ATT_HD 64

#define CP_ASYNC_16(dst_shared, src_global, bytes) \
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst_shared), "l"(src_global), "r"(bytes) : "memory")
#define CP_ASYNC_COMMIT() asm volatile("cp.async.commit_group;" ::: "memory")
#define CP_ASYNC_WAIT_ALL() asm volatile("cp.async.wait_all;" ::: "memory")
// d = a b + c with c left untouched (the first multiply of a stage starts from a shared initial value)
#define MMA_16x8x16_INIT(d, a, b, c)                                                                      \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, " \
                 "{%10, %11, %12, %13};"                                                                   \
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])                                          \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]))
INL u32 warp_any(bool flag) {  // nonzero iff the flag is set in any lane
    u32 m;
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %1, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }" : "=r"(m) : "r"((u32)flag));
    return m;
}
INL f32 shfl_from(f32 v, u32 src_lane) {
    f32 y;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(y) : "f"(v), "r"(src_lane));
    return y;
}
#define LDMATRIX_X4(r0, r1, r2, r3, addr_shared)                                    \
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" \
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)                           \
                 : "r"(addr_shared))
#define LDMATRIX_X4_TRANS(r0, r1, r2, r3, addr_shared)                                    \
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" \
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)                                 \
                 : "r"(addr_shared))
#define MMA_16x8x16(c, a, b)                                                                              \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, " \
                 "{%10, %11, %12, %13};"                                                                   \
                 : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])                                          \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]))

#define NEG_INF (-__builtin_huge_valf())

// rotary pair, with the order of operations fixed (one product rounded, then one fused multiply-add)
INL f32 rot_a(f32 a, f32 b, f32 c, f32 s) { return fma_(a, c, -(b * s)); }  // a c - b s
INL f32 rot_b(f32 a, f32 b, f32 c, f32 s) { return fma_(b, c, a * s); }     // b c + a s

#ifndef ATT_MINBLOCKS
#define ATT_MINBLOCKS 2  // blocks that must fit on one SM at a time: bounds the registers per thread (.minnctapersm)
#endif
extern "C" __global__ void __launch_bounds__(ATT_THREADS, ATT_MINBLOCKS) attention(const u16* qkv, const u16* pos, const u32* win, const f32* cos, const f32* sin, u16* ctx,
                                     const u32* tile_list, u32 T, u32 S, u32 W, u32 heads) {
    // one key row = 64 FP16 = eight 16-byte pieces; piece c of key row r sits at piece position c ^ (r & 7), so the 8
    // rows that one ldmatrix reads fall on all 32 banks once
    __shared__ __align__(128) u8 tiles[2][2][ATT_KEYS * 128];  // [buffer][0: K, 1: V]
    __shared__ u32 row_lo[ATT_ROWS], row_hi[ATT_ROWS];  // window of each query row of the block (0, 0: no such row)

    const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, tile = blockIdx.x / heads, head = blockIdx.x % heads;
    const u32 t0 = tile_list[2 * tile], t_end = t0 + tile_list[2 * tile + 1];  // this block's query rows: t0 .. t_end - 1
    const u64 stride = 3ull * W;                 // FP16 values per row of qkv
    const u16* q_base = qkv + (u64)head * ATT_HD;  // + row * stride: this head's q; + W: k; + 2W: v

    // ---- the window of every query row of the block ----
    if (tid < ATT_ROWS) {
        u32 t = t0 + tid, lo_ = 0, hi_ = 0;
        if (t < t_end) {
            u32 a = 0, b = S;  // win[a] <= t < win[b]
            while (b - a > 1) {
                u32 mid = (a + b) >> 1;
                if (win[mid] <= t) a = mid;
                else b = mid;
            }
            lo_ = win[a], hi_ = win[a + 1];
        }
        row_lo[tid] = lo_, row_hi[tid] = hi_;
    }
    __syncthreads();
    const u32 block_rows = t_end - t0;
    const u32 block_lo = row_lo[0], block_hi = row_hi[block_rows - 1];
    // this warp's rows; the lane holds rows g and g + 8 of them in every 16 x 8 fragment (g = lane / 4)
    const u32 g = lane >> 2, tq = lane & 3;
    const u32 wrow = warp * 16;
    const bool warp_live = t0 + wrow < t_end;
    const u32 warp_rows = warp_live ? min(16u, t_end - (t0 + wrow)) : 0;
    const u32 warp_lo = warp_live ? row_lo[wrow] : 0, warp_hi = warp_live ? row_hi[wrow + warp_rows - 1] : 0;
    // a stage [a, b) needs no masking for this warp iff every row's window contains it
    const u32 all_lo = warp_live ? row_lo[wrow + warp_rows - 1] : 0xffffffffu;      // largest window start
    const u32 all_hi = (warp_rows == 16) ? row_hi[wrow] : 0;                          // smallest window end
    const u32 my_lo[2] = {row_lo[wrow + g], row_lo[wrow + g + 8]}, my_hi[2] = {row_hi[wrow + g], row_hi[wrow + g + 8]};

    // ---- queries: rotary in FP32, times log2(e), rounded to FP16, directly as mma A fragments ----
    // fragment kd covers head dimensions 16 kd .. 16 kd + 15; registers: (row g, d 0-7), (row g+8, d 0-7),
    // (row g, d 8-15), (row g+8, d 8-15); the lane's two values of each are d = 2 tq, 2 tq + 1.
    u32 qf[4][4];
    for (int h = 0; h < 2; h++) {
        u32 t = t0 + wrow + g + 8 * h;
        bool live = t < t_end;
        u32 p = live ? pos[t] : 0;
        const u32* row = (const u32*)(q_base + (u64)t * stride);
        for (int kd = 0; kd < 2; kd++)
            for (int j = 0; j < 2; j++) {
                u32 d = 16 * kd + 8 * j + 2 * tq;  // < 32; partner d + 32
                u32 x = live ? row[d >> 1] : 0, y = live ? row[(d + 32) >> 1] : 0;
                float2 c = *(const float2*)(cos + p * 32 + d), s = *(const float2*)(sin + p * 32 + d);
                f32 cx = c.x * LOG2E, cy = c.y * LOG2E, sx = s.x * LOG2E, sy = s.y * LOG2E;
                qf[kd][2 * j + h] = pack(rot_a(lo(x), lo(y), cx, sx), rot_a(hi(x), hi(y), cy, sy));
                qf[kd + 2][2 * j + h] = pack(rot_b(lo(x), lo(y), cx, sx), rot_b(hi(x), hi(y), cy, sy));
            }
    }

    f32 o[8][4];   // output accumulators: 16 rows x 64 head dimensions
    f32 osum[4];   // and the 65th column: the sum of the numerators (in the lanes with tq == 0)
    for (int i = 0; i < 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    osum[0] = osum[1] = osum[2] = osum[3] = 0.f;
    f32 ntop[4] = {0.f, 0.f, 0.f, 0.f};   // -top of rows g, g, g + 8, g + 8: the initial value of a score fragment
    bool begun[2] = {false, false};       // the row has met a key of its window (before that, top is still 0)
    const u32 ones[2] = {g == 0 ? 0x3c003c00u : 0u, g == 0 ? 0x3c003c00u : 0u};  // B fragment of a column of ones

    const u32 base = (u32)__cvta_generic_to_shared(tiles);
    const u32 TILE = ATT_KEYS * 128;
    // ldmatrix addresses of this lane inside a K / V tile (see the fragment register orders above)
    const u32 quad = lane >> 3, r8 = lane & 7;
    const u32 k_addr = (r8 + 8 * (quad >> 1)) * 128, k_piece = quad & 1;      // + 16 keys * np; piece 2 kd + k_piece
    const u32 v_addr = TILE + (r8 + 8 * (quad & 1)) * 128, v_piece = quad >> 1;  // + 16 keys * kk; piece 2 pp + v_piece

    // what this thread prepares of every stage: key u / 4 with head dimensions 8 dq .. 8 dq + 7 and + 32 .. (K: two
    // 16-byte pieces, copied then rotated in place), and two pieces of V
    const u32 my_key = tid >> 2, dq = tid & 3;
    const u32 k_at[2] = {my_key * 128 + ((dq ^ (my_key & 7)) << 4), my_key * 128 + (((dq + 4) ^ (my_key & 7)) << 4)};
    // stage j = keys block_lo + 64 j .. block_lo + 64 j + 63
    auto copy_stage = [&](u32 stage, u32 buf) {  // keys outside the block's windows: zeros, nothing read
        const u32 key0 = block_lo + stage * ATT_KEYS, dst = base + buf * 2 * TILE;
        {
            const u32 t = key0 + my_key, bytes = (t >= block_lo && t < block_hi) ? 16 : 0;
            const u8* src = (const u8*)(q_base + (u64)(bytes ? t : 0) * stride + W) + dq * 16;
            CP_ASYNC_16(dst + k_at[0], src, bytes);
            CP_ASYNC_16(dst + k_at[1], src + 64, bytes);
        }
#pragma unroll
        for (u32 u = tid; u < ATT_KEYS * 8; u += ATT_THREADS) {  // V: key u / 8, piece u % 8
            const u32 key = u >> 3, c = u & 7, t = key0 + key, bytes = (t >= block_lo && t < block_hi) ? 16 : 0;
            const u8* src = (const u8*)(q_base + (u64)(bytes ? t : 0) * stride + 2 * W) + c * 16;
            CP_ASYNC_16(dst + TILE + key * 128 + ((c ^ (key & 7)) << 4), src, bytes);
        }
        CP_ASYNC_COMMIT();
    };
    auto rotate_stage = [&](u32 stage, u32 buf) {  // this thread's K pieces, in place
        const u32 t = block_lo + stage * ATT_KEYS + my_key;
        if (t < block_hi) {
            V16* pa_ = (V16*)(tiles[buf][0] + k_at[0]);
            V16* pb_ = (V16*)(tiles[buf][0] + k_at[1]);
            const V16 x = *pa_, y = *pb_;
            const u32 p = pos[t];
            const float4* cp = (const float4*)(cos + p * 32 + dq * 8);
            const float4* sp = (const float4*)(sin + p * 32 + dq * 8);
            const float4 c0 = cp[0], c1 = cp[1], s0 = sp[0], s1 = sp[1];
            V16 a, b;
            a.a = pack(rot_a(lo(x.a), lo(y.a), c0.x, s0.x), rot_a(hi(x.a), hi(y.a), c0.y, s0.y));
            a.b = pack(rot_a(lo(x.b), lo(y.b), c0.z, s0.z), rot_a(hi(x.b), hi(y.b), c0.w, s0.w));
            a.c = pack(rot_a(lo(x.c), lo(y.c), c1.x, s1.x), rot_a(hi(x.c), hi(y.c), c1.y, s1.y));
            a.d = pack(rot_a(lo(x.d), lo(y.d), c1.z, s1.z), rot_a(hi(x.d), hi(y.d), c1.w, s1.w));
            b.a = pack(rot_b(lo(x.a), lo(y.a), c0.x, s0.x), rot_b(hi(x.a), hi(y.a), c0.y, s0.y));
            b.b = pack(rot_b(lo(x.b), lo(y.b), c0.z, s0.z), rot_b(hi(x.b), hi(y.b), c0.w, s0.w));
            b.c = pack(rot_b(lo(x.c), lo(y.c), c1.x, s1.x), rot_b(hi(x.c), hi(y.c), c1.y, s1.y));
            b.d = pack(rot_b(lo(x.d), lo(y.d), c1.z, s1.z), rot_b(hi(x.d), hi(y.d), c1.w, s1.w));
            *pa_ = a, *pb_ = b;
        }
    };

    const u32 stages = (block_hi - block_lo + ATT_KEYS - 1) / ATT_KEYS;
    copy_stage(0, 0);
    CP_ASYNC_WAIT_ALL();
    rotate_stage(0, 0);
    __syncthreads();

    for (u32 j = 0; j < stages; j++) {
        const u32 key0 = block_lo + j * ATT_KEYS, buf = j & 1;
        if (j + 1 < stages) copy_stage(j + 1, buf ^ 1);  // lands while this stage is multiplied

        if (key0 < warp_hi && key0 + ATT_KEYS > warp_lo) {  // the same for the whole warp
            const u32 kb_ = base + buf * 2 * TILE + k_addr, vb_ = base + buf * 2 * TILE + v_addr;
            // ---- scores - top: s[ni] = rows 16 x keys 8 ni .. 8 ni + 7, FP32, in log2 units ----
            f32 s[8][4];
#pragma unroll
            for (int kd = 0; kd < 4; kd++)
#pragma unroll
                for (int np = 0; np < 4; np++) {
                    u32 kf[2][2];
                    LDMATRIX_X4(kf[0][0], kf[0][1], kf[1][0], kf[1][1], kb_ + np * 16 * 128 + (((2 * kd + k_piece) ^ r8) << 4));
                    if (kd == 0) {
                        MMA_16x8x16_INIT(s[2 * np], qf[kd], kf[0], ntop);
                        MMA_16x8x16_INIT(s[2 * np + 1], qf[kd], kf[1], ntop);
                    } else {
                        MMA_16x8x16(s[2 * np], qf[kd], kf[0]);
                        MMA_16x8x16(s[2 * np + 1], qf[kd], kf[1]);
                    }
                }
            if (key0 < all_lo || key0 + ATT_KEYS > all_hi) {  // some key of the stage is outside some row's window
#pragma unroll
                for (int ni = 0; ni < 8; ni++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const u32 col = key0 + ni * 8 + 2 * tq + (e & 1);
                        if (col < my_lo[e >> 1] || col >= my_hi[e >> 1]) s[ni][e] = NEG_INF;
                    }
            }
            // ---- largest (score - top) of each row (a row is spread over the 4 lanes of a quad) ----
            f32 mx[2];
            bool move = false;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                f32 m = fmax_(s[0][2 * h], s[0][2 * h + 1]);
#pragma unroll
                for (int ni = 1; ni < 8; ni++) m = fmax_(m, fmax_(s[ni][2 * h], s[ni][2 * h + 1]));
                m = fmax_(m, shfl_xor(m, 1));
                m = fmax_(m, shfl_xor(m, 2));
                mx[h] = m;
                // top must move if a score exceeds it, or to the first maximum of a row that has just met its window
                move = move || (begun[h] ? m > 0.f : m > NEG_INF);
            }
            if (warp_any(move)) {  // rare after the first stages: scale what has been summed, shift the scores
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    f32 shift = 0.f, f = 1.f;
                    if (begun[h]) {
                        shift = fmax_(mx[h], 0.f);
                        f = ex2(-shift);
                    } else if (mx[h] > NEG_INF) {
                        shift = mx[h];  // nothing summed yet: no scaling
                        begun[h] = true;
                    }
                    ntop[2 * h] -= shift, ntop[2 * h + 1] -= shift;
                    osum[2 * h] *= f, osum[2 * h + 1] *= f;
#pragma unroll
                    for (int ni = 0; ni < 8; ni++) {
                        o[ni][2 * h] *= f, o[ni][2 * h + 1] *= f;
                        s[ni][2 * h] -= shift, s[ni][2 * h + 1] -= shift;
                    }
                }
            }
            // ---- numerators 2^(score - top) as FP16 A fragments; o += p v; osum += p 1 ----
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                u32 pa[4];
#pragma unroll
                for (int jj = 0; jj < 2; jj++)
#pragma unroll
                    for (int h = 0; h < 2; h++)
                        pa[2 * jj + h] = pack(ex2(s[2 * kk + jj][2 * h]), ex2(s[2 * kk + jj][2 * h + 1]));
#pragma unroll
                for (int pp = 0; pp < 4; pp++) {
                    u32 vf[2][2];
                    LDMATRIX_X4_TRANS(vf[0][0], vf[0][1], vf[1][0], vf[1][1], vb_ + kk * 16 * 128 + (((2 * pp + v_piece) ^ r8) << 4));
                    MMA_16x8x16(o[2 * pp], pa, vf[0]);
                    MMA_16x8x16(o[2 * pp + 1], pa, vf[1]);
                }
                MMA_16x8x16(osum, pa, ones);
            }
        }
        if (j + 1 < stages) {
            CP_ASYNC_WAIT_ALL();
            rotate_stage(j + 1, buf ^ 1);
        }
        __syncthreads();  // everyone has finished this stage's buffer; the next stage's keys are complete
    }

    // ---- divide by the row sums and store ----
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const f32 l = shfl_from(osum[2 * h], lane & ~3u);  // the row's sum sits in the first lane of the quad
        const f32 inv = 1.0f / l;
        const u32 t = t0 + wrow + g + 8 * h;
        if (t < t_end) {
            u32* dst = (u32*)(ctx + (u64)t * W + head * ATT_HD);
#pragma unroll
            for (int ni = 0; ni < 8; ni++) dst[ni * 4 + tq] = pack(o[ni][2 * h] * inv, o[ni][2 * h + 1] * inv);
        }
    }
}
