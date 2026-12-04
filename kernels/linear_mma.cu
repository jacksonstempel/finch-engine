// linear, mma.sync core: Y = act(scale * (X Wt^T) + bias) + R for RTX 30-series and later (sm_80), and the fallback /
// comparison on the H100. FP16 operands, FP32 accumulation and epilogue, one rounding to FP16 at the store.
//
// One block computes a BM x BN tile of Y (BM rows of X against BN rows of Wt). Its WM x WN warps each own a
// (BM/WM) x (BN/WN) part of the tile and keep the FP32 accumulators in registers. The input dimension is walked in
// steps of BK = 32: both operand tiles of a step are copied card memory -> shared memory with cp.async (16 bytes per
// instruction, STAGES steps in flight), read from shared memory with ldmatrix (one instruction = one 16x16 operand
// fragment for the whole warp) and multiplied with mma.sync m16n8k16.
//
// Shared-memory layout of one operand tile of a step: one 64-byte row per matrix row (32 FP16 = four 16-byte pieces);
// piece c of row r is stored at piece position c ^ ((r >> 1) & 3). An ldmatrix reads the same piece of 8 consecutive
// rows; with this permutation those 8 reads fall on 8 different 16-byte positions modulo 128 bytes, i.e. on all 32
// banks once (no bank conflict).
//
// Launch: block = (LIN_THREADS, 1), grid = (ceil(n / BM), ceil(out / BN)) exactly; the block's linear index, not its
// (x, y), decides which tile it computes (an order that suits the L2 cache). Shared memory as LIN_SHARED says.
// Requires: in % 16 == 0, out % 16 == 0 (so every row of Y starts 4-byte aligned), pointers 16-byte aligned.
// Touches nothing outside X[n x in], Wt[out x in], R, Y[n x out], scale, bias[out] (edge tiles are zero-filled).
#include "common.h"

#ifndef LIN_BM
#define LIN_BM 128
#endif
#ifndef LIN_BN
#define LIN_BN 128
#endif
#ifndef LIN_WM
#define LIN_WM 2
#endif
#ifndef LIN_WN
#define LIN_WN 2
#endif
#ifndef LIN_STAGES
#define LIN_STAGES 3
#endif
#define LIN_BK 32
#define LIN_THREADS (32 * LIN_WM * LIN_WN)
#define LIN_MT (LIN_BM / LIN_WM / 16)  // 16-row fragments per warp
#define LIN_NT (LIN_BN / LIN_WN / 8)   // 8-column fragments per warp
#define LIN_A_BYTES (LIN_BM * 64)
#define LIN_B_BYTES (LIN_BN * 64)
#define LIN_STAGE_BYTES (LIN_A_BYTES + LIN_B_BYTES)
#define LIN_SHARED (LIN_STAGES * LIN_STAGE_BYTES)
#define LIN_APT (LIN_BM * 4 / LIN_THREADS)  // 16-byte pieces of the A tile each thread copies per step
#define LIN_BPT (LIN_BN * 4 / LIN_THREADS)
// Weights kept hot in the L2 cache while the rows stream past: a slab of output tiles of about this many bytes (at
// least LIN_L2_MIN_TILES tiles). The H100 has a 50 MB L2 cache (measured there: 16 MB best, 8 MB the same, 4 MB
// 0 to 6% slower, 1 MB 8% slower). The sm_80 text is for RTX cards, whose 30 series has 3 to 6 MB: 4 MB is a guess
// for them, NOT measured (no such card here); -DLIN_L2_BYTES=... to change.
#ifndef LIN_L2_BYTES
#if FINCH_SM == 90
#define LIN_L2_BYTES (16u << 20)
#else
#define LIN_L2_BYTES (4u << 20)
#endif
#endif
#define LIN_L2_MIN_TILES 4u
static_assert(LIN_STAGES >= 3, "the epilogue uses two stages that are free at the end");
#if LIN_STAGES == 3
#define LIN_WAIT() asm volatile("cp.async.wait_group 1;" ::: "memory")
#elif LIN_STAGES == 4
#define LIN_WAIT() asm volatile("cp.async.wait_group 2;" ::: "memory")
#else
#define LIN_WAIT() asm volatile("cp.async.wait_group 3;" ::: "memory")
#endif

// ---- the hardware instructions of the multiply, verbatim ----
#ifndef LIN_CACHE
#define LIN_CACHE "cg"  // cg: straight from the L2 cache; ca: through the SM's L1 cache as well
#endif
#define CP_ASYNC_16(dst_shared, src_global, bytes) \
    asm volatile("cp.async." LIN_CACHE ".shared.global [%0], [%1], 16, %2;" ::"r"(dst_shared), "l"(src_global), "r"(bytes) : "memory")
#define CP_ASYNC_COMMIT() asm volatile("cp.async.commit_group;" ::: "memory")
#define LDMATRIX_X4(r0, r1, r2, r3, addr_shared)                     \
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" \
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)            \
                 : "r"(addr_shared))
#define MMA_16x8x16(c, a, b)                                                                              \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, " \
                 "{%10, %11, %12, %13};"                                                                   \
                 : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])                                          \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]))

// ---- activations, FP32 ----
// GELU, tanh form: 0.5 v (1 + tanh(u)), u = sqrt(2/pi) (v + 0.044715 v^3)  ==  v / (1 + exp(-2u))  (no cancellation
// for negative v; two MUFU instructions).
INL f32 gelu_tanh(f32 v) {
    const f32 c0 = -2.0f * LOG2E * 0.7978845608028654f, c1 = c0 * 0.044715f;
    f32 e = ex2(v * fma_(v * v, c1, c0));
    return v * rcp(1.0f + e);
}
// GELU, exact form: 0.5 v (1 + erf(v / sqrt 2)) == 0.5 v erfc(-v / sqrt 2).
INL f32 gelu_erf(f32 v) { return 0.5f * v * erfcf(-0.7071067811865476f * v); }

// ---- the epilogue ----
// The finished tile leaves through shared memory so that card memory sees whole 16-byte pieces in row order (a warp
// writes two 256-byte runs per instruction) instead of 4-byte pieces of 8 different rows. The tile is BM rows of
// BN FP16; its two halves (rows 0 .. BM/2 - 1, BM/2 ..) live in the two operand stages that are free at the end,
// each row as BN/8 16-byte pieces, piece p of row r at piece position p ^ (r & 7) (the 8 rows that the 4 lanes x 8
// row groups of a warp touch at once then fall on different banks). With a residual, R is copied into the same places
// by cp.async while the last two multiply steps run, and each value is replaced by the result.
#define LIN_OUT_PIECES (LIN_BN / 8)                                // 16-byte pieces per tile row
#define LIN_OUT_PT (LIN_BM / 2 * LIN_OUT_PIECES / LIN_THREADS)     // pieces per thread per half
static_assert(LIN_BM / 2 * LIN_BN * 2 <= LIN_STAGE_BYTES, "the output tile must fit in two operand stages");
static_assert(LIN_BM / 2 * LIN_OUT_PIECES % LIN_THREADS == 0 && LIN_BN >= 64, "tile shape");

template <int ACT, bool RES>
INL void lin_epilogue(const f32 (&acc)[LIN_MT][LIN_NT][4], const f32* scale, const f32* bias, const u8* tile0, const u8* tile1,
                      u32 warp_row, u32 col0, u32 warp_col, u32 out) {
    // the lane holds, of every 16x8 fragment: rows g and g + 8, columns 2t and 2t + 1 (g = lane / 4, t = lane % 4)
    const u32 lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    // The erf form is used by one small layer of the head (n = proteins). Its code is long (erfc inline), so it is
    // applied by one loop over a copy of the values in local memory instead of once per accumulator register.
    f32 pre[ACT == 2 ? LIN_MT * LIN_NT * 4 : 1];
    if (ACT == 2) {
#pragma unroll
        for (int ni = 0; ni < LIN_NT; ni++) {
            const u32 col = min(col0 + warp_col + ni * 8 + 2 * t, out - 2);
            const float2 sc = *(const float2*)(scale + col), bi = *(const float2*)(bias + col);
#pragma unroll
            for (int mi = 0; mi < LIN_MT; mi++)
#pragma unroll
                for (int e = 0; e < 4; e++)
                    pre[(ni * LIN_MT + mi) * 4 + e] = fma_(acc[mi][ni][e], (e & 1) ? sc.y : sc.x, (e & 1) ? bi.y : bi.x);
        }
#pragma unroll 1
        for (int i = 0; i < LIN_MT * LIN_NT * 4; i++) pre[i] = gelu_erf(pre[i]);
    }
#pragma unroll
    for (int ni = 0; ni < LIN_NT; ni++) {
        const u32 col = col0 + warp_col + ni * 8 + 2 * t;
        if (col < out) {  // out is a multiple of 16: a fragment is entirely inside or outside
            const float2 sc = *(const float2*)(scale + col), bi = *(const float2*)(bias + col);
#pragma unroll
            for (int mi = 0; mi < LIN_MT; mi++) {
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const u32 r = warp_row + mi * 16 + g + 8 * h;
                    const u8* half = (r < LIN_BM / 2) ? tile0 : tile1;
                    u32* at = (u32*)(half + (r % (LIN_BM / 2)) * (LIN_BN * 2) + ((((warp_col >> 3) + ni) ^ (r & 7)) << 4) + t * 4);
                    f32 v0, v1;
                    if (ACT == 2) {
                        v0 = pre[(ni * LIN_MT + mi) * 4 + 2 * h], v1 = pre[(ni * LIN_MT + mi) * 4 + 2 * h + 1];
                    } else {
                        v0 = fma_(acc[mi][ni][2 * h], sc.x, bi.x), v1 = fma_(acc[mi][ni][2 * h + 1], sc.y, bi.y);
                        if (ACT == 1) v0 = gelu_tanh(v0), v1 = gelu_tanh(v1);
                    }
                    if (RES) {
                        const u32 res = *at;
                        v0 += lo(res), v1 += hi(res);
                    }
                    *at = pack(v0, v1);
                }
            }
        }
    }
}

#ifndef LIN_MINBLOCKS
#define LIN_MINBLOCKS 1
#endif
// __launch_bounds__ writes .maxntid / .minnctapersm into the PTX: the compiler then keeps the registers per thread
// low enough for LIN_MINBLOCKS blocks to run on one SM at a time.
extern "C" __global__ void __launch_bounds__(LIN_THREADS, LIN_MINBLOCKS) linear(const u16* X, const u16* Wt, const f32* scale, const f32* bias, const u16* R, u16* Y, u32 n,
                                  u32 in, u32 out, u32 act) {
#if LIN_SHARED > 48 * 1024  // above the static limit: dynamic shared memory, LIN_SHARED bytes at launch
    extern __shared__ __align__(128) u8 smem[];
#else
    __shared__ __align__(128) u8 smem[LIN_SHARED];
#endif
    const u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const u32 warp_m = warp % LIN_WM, warp_n = warp / LIN_WM;

    // ---- which tile: blocks are handed out in the order of their index; consecutive blocks should reuse what is in
    // the L2 cache. Output tiles are taken in slabs whose weights fit the cache (LIN_L2_BYTES); inside a slab all its
    // output tiles are done for one row tile before the next row tile, so X is streamed once per slab and every
    // weight tile of the slab stays cached.
    u32 row_tile, out_tile;
    {
        const u32 gx = gridDim.x, gy = gridDim.y;
        const u64 id = blockIdx.x + (u64)blockIdx.y * gx;
        u32 os = (u32)(LIN_L2_BYTES / ((u64)LIN_BN * in * 2));
        os = min(max(os, LIN_L2_MIN_TILES), gy);
        const u64 per_slab = (u64)os * gx;
        const u32 slab = (u32)(id / per_slab), rem = (u32)(id % per_slab);
        const u32 os_this = min(os, gy - slab * os);
        row_tile = rem / os_this, out_tile = slab * os + rem % os_this;
    }
    const u64 row0 = (u64)row_tile * LIN_BM;
    const u32 col0 = out_tile * LIN_BN;
    const u32 sbase = (u32)__cvta_generic_to_shared(smem);

    // ---- what this thread copies each step: 16-byte pieces id = tid + j * THREADS of the A tile and of the B tile
    // (piece id = piece id % 4 of tile row id / 4). Rows past n (past `out` for Wt) and inputs past `in` are filled
    // with zeros instead of read: nothing outside the matrices is touched.
    const u64 row_bytes = (u64)in * 2;
    const u8* a_src[LIN_APT];
    const u8* b_src[LIN_BPT];
    u32 a_dst[LIN_APT], b_dst[LIN_BPT];
    int a_lim[LIN_APT], b_lim[LIN_BPT];  // the piece holds inputs k0 + 8c ..: real iff k0 < lim
    for (int j = 0; j < LIN_APT; j++) {
        u32 id = tid + j * LIN_THREADS, r = id >> 2, c = id & 3;
        bool real = row0 + r < n;
        a_src[j] = (const u8*)X + (real ? (row0 + r) * row_bytes : 0) + c * 16;
        a_dst[j] = sbase + r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
        a_lim[j] = real ? (int)in - 8 * (int)c : 0;
    }
    for (int j = 0; j < LIN_BPT; j++) {
        u32 id = tid + j * LIN_THREADS, r = id >> 2, c = id & 3;
        bool real = col0 + r < out;
        b_src[j] = (const u8*)Wt + (real ? (u64)(col0 + r) * row_bytes : 0) + c * 16;
        b_dst[j] = sbase + LIN_A_BYTES + r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
        b_lim[j] = real ? (int)in - 8 * (int)c : 0;
    }
    const u32 nk = (in + LIN_BK - 1) / LIN_BK;

    // the 16-byte pieces of the output tile this thread moves (R in, Y out): piece id = tid + j * THREADS of each
    // half (piece id % PIECES of half-row id / PIECES); worked out where used, outside the multiply loop
    const u64 out_row_bytes = (u64)out * 2;
#define LIN_OUT_PIECE(hf, j)                                                                        \
    const u32 id = tid + (j) * LIN_THREADS, r = id / LIN_OUT_PIECES, p = id % LIN_OUT_PIECES;        \
    const u32 place = r * (LIN_BN * 2) + ((p ^ (r & 7)) << 4);                                      \
    const u64 tile_row = row0 + (hf) * (LIN_BM / 2) + r;                                            \
    const bool real = tile_row < n && col0 + p * 8 < out;                                           \
    const u64 off = real ? tile_row * out_row_bytes + ((u64)col0 * 2 + p * 16) : 0;

    // The copies of one step are issued one at a time between the multiplies of the step before (a burst of them
    // fills the SM's memory queue and the warp, tensor cores included, waits for it to drain).
    // copy j of an operand step: j < LIN_APT: a piece of the X tile, else a piece of the Wt tile
#define LIN_COPY_OPERAND(j, k0, so)                                                                              \
    if (LIN_EXP_ONLY_A && (j) >= LIN_APT) {}                                                                     \
    else if ((j) < LIN_APT) CP_ASYNC_16(a_dst[j] + (so), a_src[j] + 2 * (k0), ((k0) < a_lim[j]) ? 16 : 0);            \
    else CP_ASYNC_16(b_dst[(j) - LIN_APT] + (so), b_src[(j) - LIN_APT] + 2 * (k0), ((k0) < b_lim[(j) - LIN_APT]) ? 16 : 0);
    // copy j of a residual half (after the last operand step the freed stages take the two halves of the R tile:
    // "steps" nk and nk + 1)
#define LIN_COPY_RESIDUAL(j, hf, so)                                                                             \
    {                                                                                                            \
        LIN_OUT_PIECE(hf, j)                                                                                     \
        CP_ASYNC_16(sbase + (so) + place, (const u8*)R + off, real ? 16 : 0);                                    \
    }
#ifndef LIN_EXP_ONLY_A
#define LIN_EXP_ONLY_A 0  // (experiment: 1 = copy only the X tiles, half the copies)
#endif
#define LIN_NCOPY (LIN_APT + LIN_BPT)
static_assert(LIN_NCOPY == LIN_OUT_PT, "as many operand copies per step as residual copies per half");

    // ---- where this lane's ldmatrix addresses point (within a stage), for the first 16 inputs of a step ----
    // A fragment registers: (rows 0-7, k 0-7), (rows 8-15, k 0-7), (rows 0-7, k 8-15), (rows 8-15, k 8-15)
    // B fragment registers: (cols 0-7, k 0-7), (cols 0-7, k 8-15), (cols 8-15, k 0-7), (cols 8-15, k 8-15)
    const u32 q = lane >> 3, swz = (lane >> 1) & 3;
    const u32 a_row = warp_m * (LIN_BM / LIN_WM) + (lane & 7) + 8 * (q & 1), a_piece = q >> 1;
    const u32 b_row = warp_n * (LIN_BN / LIN_WN) + (lane & 7) + 8 * (q >> 1), b_piece = q & 1;
    const u32 a_off[2] = {sbase + a_row * 64 + ((a_piece ^ swz) << 4), sbase + a_row * 64 + (((a_piece + 2) ^ swz) << 4)};
    const u32 b_off[2] = {sbase + LIN_A_BYTES + b_row * 64 + ((b_piece ^ swz) << 4),
                          sbase + LIN_A_BYTES + b_row * 64 + (((b_piece + 2) ^ swz) << 4)};

    f32 acc[LIN_MT][LIN_NT][4];
    for (int mi = 0; mi < LIN_MT; mi++)
        for (int ni = 0; ni < LIN_NT; ni++) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

    // one step of the multiply on a stage: 2 x (LIN_MT + LIN_NT / 2) ldmatrix, 2 x LIN_MT x LIN_NT mma, in
    // 2 x LIN_NT / 2 groups; COPY(j) statements (LIN_NCOPY of them) are spread over the groups
#define LIN_GROUPS LIN_NT
#define LIN_STEP(stage, COPY)                                                                                       \
    {                                                                                                               \
        const u32 so = (stage) * LIN_STAGE_BYTES;                                                                   \
        _Pragma("unroll") for (int ks = 0; ks < 2; ks++) {                                                          \
            u32 a[LIN_MT][4];                                                                                       \
            const u32 ao = so + a_off[ks], bo = so + b_off[ks];                                                     \
            _Pragma("unroll") for (int mi = 0; mi < LIN_MT; mi++)                                                   \
                LDMATRIX_X4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], ao + mi * 16 * 64);                             \
            _Pragma("unroll") for (int np = 0; np < LIN_NT / 2; np++) {                                             \
                u32 b[2][2];                                                                                        \
                LDMATRIX_X4(b[0][0], b[0][1], b[1][0], b[1][1], bo + np * 16 * 64);                                 \
                _Pragma("unroll") for (int mi = 0; mi < LIN_MT; mi++) {                                             \
                    MMA_16x8x16(acc[mi][2 * np], a[mi], b[0]);                                                      \
                    MMA_16x8x16(acc[mi][2 * np + 1], a[mi], b[1]);                                                  \
                }                                                                                                   \
                const int group = ks * (LIN_NT / 2) + np;                                                           \
                _Pragma("unroll") for (int j = group * LIN_NCOPY / LIN_GROUPS; j < (group + 1) * LIN_NCOPY / LIN_GROUPS; j++) { COPY(j) } \
            }                                                                                                       \
        }                                                                                                           \
    }
#define LIN_NEXT(s) (((s) + 1 == LIN_STAGES) ? 0 : (s) + 1)
#define LIN_NO_COPY(j)

    for (u32 s = 0; s < LIN_STAGES - 1; s++) {
        if (s < nk) {
            _Pragma("unroll") for (int j = 0; j < LIN_NCOPY; j++) { LIN_COPY_OPERAND(j, (int)(s * LIN_BK), s * LIN_STAGE_BYTES) }
        } else if (R) {
            _Pragma("unroll") for (int j = 0; j < LIN_NCOPY; j++) LIN_COPY_RESIDUAL(j, s - nk, s * LIN_STAGE_BYTES)
        }
        CP_ASYNC_COMMIT();
    }
    u32 stage = 0, load_stage = LIN_STAGES - 1, kc = 0;
    for (; kc + (LIN_STAGES - 1) < nk; kc++) {  // the steps that still have operands to fetch
        LIN_WAIT();  // the copies of step kc have landed (the later steps may still be in flight)
        __syncthreads();
        const int k0 = (int)((kc + LIN_STAGES - 1) * LIN_BK);
        const u32 lo_ = load_stage * LIN_STAGE_BYTES;
#ifndef LIN_EXP_NOCOPY  // (experiment: the multiply loop alone, on whatever is in shared memory)
#define LIN_COPY_HERE(j) LIN_COPY_OPERAND(j, k0, lo_)
#else
#define LIN_COPY_HERE(j)
#endif
        LIN_STEP(stage, LIN_COPY_HERE);
        CP_ASYNC_COMMIT();
        stage = LIN_NEXT(stage), load_stage = LIN_NEXT(load_stage);
    }
    for (; kc < nk; kc++) {  // the last LIN_STAGES - 1 steps: the freed stages take R
        LIN_WAIT();
        __syncthreads();
        const u32 hf = kc + (LIN_STAGES - 1) - nk, lo_ = load_stage * LIN_STAGE_BYTES;
        if (R && hf < 2) {
#define LIN_COPY_R_HERE(j) LIN_COPY_RESIDUAL(j, hf, lo_)
            LIN_STEP(stage, LIN_COPY_R_HERE);
        } else {
            LIN_STEP(stage, LIN_NO_COPY);
        }
        CP_ASYNC_COMMIT();
        stage = LIN_NEXT(stage), load_stage = LIN_NEXT(load_stage);
    }

    // ---- epilogue: scale, bias, activation, residual in FP32; one rounding to FP16; out through shared memory ----
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();  // R has landed; nobody reads the operand stages any more
    const u8* tile0 = smem + (nk % LIN_STAGES) * LIN_STAGE_BYTES;
    const u8* tile1 = smem + ((nk + 1) % LIN_STAGES) * LIN_STAGE_BYTES;
    const u32 warp_row = warp_m * (LIN_BM / LIN_WM), warp_col = warp_n * (LIN_BN / LIN_WN);
    if (R) {
        if (act == 0) lin_epilogue<0, true>(acc, scale, bias, tile0, tile1, warp_row, col0, warp_col, out);
        else if (act == 1) lin_epilogue<1, true>(acc, scale, bias, tile0, tile1, warp_row, col0, warp_col, out);
        else lin_epilogue<2, true>(acc, scale, bias, tile0, tile1, warp_row, col0, warp_col, out);
    } else {
        if (act == 0) lin_epilogue<0, false>(acc, scale, bias, tile0, tile1, warp_row, col0, warp_col, out);
        else if (act == 1) lin_epilogue<1, false>(acc, scale, bias, tile0, tile1, warp_row, col0, warp_col, out);
        else lin_epilogue<2, false>(acc, scale, bias, tile0, tile1, warp_row, col0, warp_col, out);
    }
    __syncthreads();
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
        const u8* tile = hf ? tile1 : tile0;
#pragma unroll
        for (int j = 0; j < LIN_OUT_PT; j++) {
            LIN_OUT_PIECE(hf, j)
            if (real) *(V16*)((u8*)Y + off) = *(const V16*)(tile + place);
        }
    }
}
