// linear_sm90.cu: the H100 (sm_90a) matrix multiply of finch, entry point `linear`.
//
//   Y[t][o] = act(scale[o] * sum_k X[t][k] Wt[o][k] + bias[o]) + (R ? R[t][o] : 0)
//   X f16[n x in], Wt f16[out x in] (the int8 weights widened; any FP16 values work), scale, bias f32[out],
//   R f16[n x out] or null, Y f16[n x out] (Y may be R). FP32 accumulation and epilogue, one rounding to FP16.
//   act: 0 none, 1 GELU tanh form, 2 GELU erf form.
//
// Build: nvcc -ptx -arch=sm_90a -O3 -std=c++17 [-DFINCH_SM=90] linear_sm90.cu: PTX text for cuModuleLoadData, no runtime
// library calls. With -DFINCH_SM=80 the file is empty (the sm_80 set takes `linear` from the mma.sync kernel).
//
// ---- What the host must do (driver API; the numbers are the values of the cuda.h names) --------------------------------
// Arguments of `linear`, in order (the first ten are the table in kernels/DESIGN.md, then four tensor maps by value):
//   const half* X, const half* Wt, const float* scale, const float* bias, const half* R, half* Y,
//   u32 n, u32 in, u32 out, u32 act, CUtensorMap tmX, CUtensorMap tmW, CUtensorMap tmR, CUtensorMap tmY
// A CUtensorMap is 128 opaque bytes (16 x u64) that must sit at a 64-byte-aligned address when it is encoded; for
// cuLaunchKernel pass a pointer to it in kernelParams like any other argument (the driver copies 128 bytes).
// The kernel reads X, Wt, R and writes Y only through the maps; the pointers X and Wt themselves are unused.
// Tensor maps, made on the host with cuTensorMapEncodeTiled(&map, 6 /*FLOAT16*/, 2 /*rank*/, address, globalDim,
// globalStrides, boxDim, elementStrides = {1, 1}, 0 /*INTERLEAVE_NONE*/, 3 /*SWIZZLE_128B*/, 0 /*L2_PROMOTION_NONE*/,
// 0 /*FLOAT_OOB_FILL_NONE*/), all arrays u64 except boxDim and elementStrides (u32):
//   tmX: address X,  globalDim {in, n},    globalStrides {2 * in},  boxDim {64, 128}
//   tmW: address Wt, globalDim {in, out},  globalStrides {2 * in},  boxDim {64, 256}
//   tmR: address R,  globalDim {out, n},   globalStrides {2 * out}, boxDim {64, 64}     (R null: any 128 bytes, e.g. zeros)
//   tmY: address Y,  globalDim {out, n},   globalStrides {2 * out}, boxDim {64, 64}
// A map depends only on (address, row count, row length): one per buffer and batch is enough (tmY = tmR when Y is R),
// tmW once per weight shape if the widened weights always land in the same scratch buffer.
// Launch: cuFuncSetAttribute(f, 8 /*CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES*/, 217176) once, then
//   cuLaunchKernel(f, grid, 1, 1,  320, 1, 1,  217176 /*dynamic shared memory bytes*/, stream, params, 0)
//   tiles = ceil(n / 128) * ceil(out / 256); sms = number of SMs (device attribute 16, MULTIPROCESSOR_COUNT; 132 on H100);
//   per = ceil(tiles / sms); grid = ceil(tiles / per)
// (a block is persistent: it works through tiles b, b + grid, b + 2 grid, ...; any grid >= 1 is correct. This rule is the
// fewest blocks that keep the largest number of tiles per block minimal: 3-5 % faster than min(tiles, sms) when the
// tiles do not divide evenly, because the idle SMs leave more of the copy bandwidth to the others).
// Requirements: n >= 1; in and out multiples of 16 (as tested; out = 40 also passes; the tensor maps need multiples of 8); X, Wt, R, Y 16-byte
// aligned; scale and bias readable as float[out]. No spare rows are needed: rows >= n are neither read nor written
// (TMA returns zeros for them on load and drops them on store). X and Wt must not overlap Y.
// Checked against FP64 for n = 1 .. 65,535, in = 16 .. 12,800, out = 16 .. 10,240, every act, with and without R, in place.
// Speed is meant for the encoder layers (out a multiple of 256, n in the thousands); column tiles that reach past `out`
// (out % 256 != 0, e.g. the head's 8,752) take a slow masked path for that last tile only.
//
// Clusters (CL > 1, not the product): __cluster_dims__(CL, 1, 1) is in the PTX and plain cuLaunchKernel honours it; the
// grid must be CL x clusters and tmW's boxDim {64, 256 / CL}. Measured on H100: CL 2 equals CL 1; CL 4 and 8 are 6-8 %
// faster per SM (cuBLAS 13, cluster 8, reads 40 % fewer L2 sectors than this kernel with CL 2), but at most 30 clusters
// of 4 (15 of 8) run at once, i.e. 120 of the 132 SMs,
// and one cluster more makes the launch about 1.6 times slower (it waits for a whole cluster to finish).
//
// ---- Structure ----------------------------------------------------------------------------------------------------------
// One persistent block per SM, 320 threads:
//   threads   0..127  consumer warpgroup 0: rows  0..63  of the current 128 x 256 output tile
//   threads 128..255  consumer warpgroup 1: rows 64..127 of the same tile
//   thread  256       producer: TMA copies (cp.async.bulk.tensor) of the X and W tiles into a ring of 3 shared-memory stages
//   thread  288       epilogue copies: scale, bias and R of a tile into the epilogue buffers, the finished tile out to Y
// A stage holds X[128 x 64] and W[256 x 64] (K-major, 128-byte swizzle: the layout wgmma reads) and has an mbarrier pair:
// `full` (completed by the copies' byte counts) and `empty` (one arrival per warpgroup). The multiply is wgmma.mma_async
// m64n256k16 (FP16 x FP16 -> FP32), four per stage, accumulators in 128 registers per thread for the whole tile.
// Epilogue, per warpgroup and tile, in shared memory only: R arrives by TMA as four 64 x 64 boxes (swizzled, so the 32
// threads of a warp touch 32 different banks), scale and bias as two bulk copies; each thread computes
// act(scale * acc + bias) + R in FP32, rounds once and overwrites the R box; the boxes leave for Y by TMA.
// Shared memory: 3 x 49,152 (stages) + 2 x 34,816 (epilogue buffers) + 88 (11 barriers) = 217,176 bytes.
// Registers: 167 per thread (ptxas); a block of more than 256 threads can have at most 170 (65,536 per 384 threads).

#if !defined(FINCH_SM) || FINCH_SM == 90

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
struct __align__(64) TMap { u64 q[16]; };   // CUtensorMap: 128 opaque bytes, 64-byte aligned, passed by value

#ifndef STAGES
#define STAGES 3      // ring of shared-memory stages (3 x 48 KB; 4 do not fit next to the epilogue buffers)
#endif
#ifndef CL
#define CL 1          // blocks per cluster. 1 is the product. With 2, 4 or 8 the blocks of a cluster take adjacent 128-row
#endif                // bands of one column tile and each copies 1/CL of every W stage to all of them (multicast): measured
                      // no faster (see the header), and it changes the launch (grid in whole clusters, tmW box 256 / CL rows).
#ifndef ECH
#define ECH 2         // column blocks (of 8) the epilogue loads ahead of computing: more needs more registers (limit 168)
#endif
#ifndef KPRE
#define KPRE 3        // stages before the end of a tile at which its epilogue inputs (scale, bias, R) are requested; 0: at its start
#endif
#ifndef XSLICE
#define XSLICE (12u << 20)   // bytes of X the blocks sweep column tile by column tile before moving down (stays in the L2 cache)
#endif
#ifndef ROWCLIP
#define ROWCLIP 1     // tiles that reach past row n take the fast path: TMA fills rows >= n with zeros on load and drops them on store
#endif
#ifndef DBG_NOEPI
#define DBG_NOEPI 0   // experiments only: no epilogue (the accumulators are summed so that the multiply is not optimized away)
#endif
#ifndef DBG_TRACE
#define DBG_TRACE 0   // experiments only: block 0 records %clock64 at the phases of each tile (extra kernel argument)
                      // KNOWN: DBG_TRACE >= 2 with KPRE != 0 never arrives at `reqb` (its per-stage loop below skips the
                      // request), so the epilogue thread waits for ever: build traces with -DKPRE=0 until that is fixed.
#endif
#define BM 128
#define BN 256
#define BK 64
#define A_BYTES (BM * BK * 2)
#define B_BYTES (BN * BK * 2)
#define STAGE_BYTES (A_BYTES + B_BYTES)
#define STAGE_DESC 3072                     // STAGE_BYTES / 16: one stage further in a matrix descriptor
#define BOX_BYTES 8192                      // epilogue box: 64 rows x 64 columns of FP16
#define EB_BYTES (4 * BOX_BYTES + 2048)     // per warpgroup: 4 boxes, scale[256], bias[256]

// ---- verbatim hardware instructions -------------------------------------------------------------------------------
#define WG_REGS "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}"
#define WG_OPS(d) "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
// The multiply loop of one warpgroup over `cnt` consecutive stages of the ring, hand-written in PTX. (With one C statement
// per wgmma the compiler put a full wait, WARPGROUP.DEPBAR.LE gsb0, in front of every wgmma, because the accumulators
// passed through the statement boundaries; here the 128 accumulators stay in place.) Per stage:
//   wait for the stage's copies (full barrier, parity ph);
//   D[64 x 256] += A[64 x 16] B[16 x 256], four times over the stage's K = 64, operands in shared memory through
//   descriptors (wgmma.mma_async m64n256k16, FP16 x FP16 -> FP32), committed as one group;
//   wait for the group and release the stage at once (empty barrier), so that its slot is refilled as early as possible:
//   the kernel is limited by the copies, not by the tensor cores, and waiting one stage longer costs 2-3 %.
// s: ring slot, ph: its phase parity (both carried from tile to tile). cnt > 0.
#define WG_ONE " wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 " WG_REGS ", da, db, 1, 1, 1, 0, 0;\n"
#define WG_NEXT " add.u64 da, da, 2;\n add.u64 db, db, 2;\n"      /* next K = 16: 32 bytes further along the 128-byte rows */
#define STR_(x) #x
#define STR(x) STR_(x)
/* the other blocks of the cluster wait for this warpgroup too: their copies of W land in this block's slot */
#define REMOTE_ARRIVE(i) " add.u32 a, e, %" #i ";\n @pf mbarrier.arrive.shared::cluster.b64 _, [a];\n"
#if CL == 1
#define REMOTE_ARRIVES
#elif CL == 2
#define REMOTE_ARRIVES REMOTE_ARRIVE(136)
#elif CL == 4
#define REMOTE_ARRIVES REMOTE_ARRIVE(136) REMOTE_ARRIVE(137) REMOTE_ARRIVE(138)
#elif CL == 8
#define REMOTE_ARRIVES REMOTE_ARRIVE(136) REMOTE_ARRIVE(137) REMOTE_ARRIVE(138) REMOTE_ARRIVE(139) REMOTE_ARRIVE(140) REMOTE_ARRIVE(141) REMOTE_ARRIVE(142)
#endif
#define MAINLOOP(d, s, ph, cnt, full, empty, dA0, dB0, first, rem) asm volatile( \
  "{\n .reg .pred pw, pf, pc;\n .reg .b32 a, e;\n .reg .b64 da, db, off;\n" \
  " setp.ne.u32 pf, %135, 0;\n" \
  "LOOP:\n" \
  " shl.b32 a, %128, 3;\n add.u32 a, a, %131;\n" \
  "WAIT:\n" \
  " mbarrier.try_wait.parity.shared::cta.b64 pw, [a], %129;\n" \
  " @!pw bra WAIT;\n" \
  " wgmma.fence.sync.aligned;\n" \
  " mul.wide.u32 off, %128, " STR(STAGE_DESC) ";\n add.u64 da, %133, off;\n add.u64 db, %134, off;\n" \
  WG_ONE WG_NEXT WG_ONE WG_NEXT WG_ONE WG_NEXT WG_ONE \
  " wgmma.commit_group.sync.aligned;\n" \
  " wgmma.wait_group.sync.aligned 0;\n" \
  " shl.b32 e, %128, 3;\n add.u32 a, e, %132;\n" \
  " @pf mbarrier.arrive.shared::cta.b64 _, [a];\n" \
  REMOTE_ARRIVES \
  " add.u32 %128, %128, 1;\n" \
  " setp.eq.u32 pc, %128, " STR(STAGES) ";\n" \
  " selp.u32 %128, 0, %128, pc;\n" \
  " @pc xor.b32 %129, %129, 1;\n" \
  " sub.u32 %130, %130, 1;\n" \
  " setp.ne.u32 pc, %130, 0;\n" \
  " @pc bra LOOP;\n" \
  "}\n" \
  : WG_OPS(d), "+r"(s), "+r"(ph), "+r"(cnt) \
  : "r"(full), "r"(empty), "l"(dA0), "l"(dB0), "r"(first), "r"(rem[0]), "r"(rem[1]), "r"(rem[2]), "r"(rem[3]), "r"(rem[4]), "r"(rem[5]), "r"(rem[6]) : "memory")

static __device__ __forceinline__ void bar_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
static __device__ __forceinline__ void bar_wait(u32 bar, u32 parity) {
  asm volatile("{\n .reg .pred p;\n WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @p bra DONE;\n bra WAIT;\n DONE:\n}"
               :: "r"(bar), "r"(parity) : "memory");
}
static __device__ __forceinline__ void bar_arrive(u32 bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
static __device__ __forceinline__ void bar_arrive_expect(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
static __device__ __forceinline__ void tma_load(u32 dst, const TMap* map, u32 bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
// one copy from global memory delivered to the same shared-memory offset (and the same barrier offset) in every block of the mask
static __device__ __forceinline__ void tma_load_multicast(u32 dst, const TMap* map, u32 bar, int c0, int c1, u16 mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "h"(mask) : "memory");
}
static __device__ __forceinline__ u32 remote_addr(u32 local, u32 rank) {       // the same shared-memory offset in block `rank` of the cluster
  u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank)); return r;
}
static __device__ __forceinline__ void bulk_load(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
static __device__ __forceinline__ void tma_store(const TMap* map, u32 src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
#if DBG_TRACE
#define TR(e) if (first && blockIdx.x == 0 && ti < 64) { u64 c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)); trace[(wg * 64 + ti) * 8 + e] = c; }
#ifndef DBG_TS
#define DBG_TS 8
#endif
#define TRS(k) if (DBG_TRACE >= 2 && first && blockIdx.x == 0 && ti >= DBG_TS && ti < DBG_TS + 4 && k < 255) { u64 c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)); trace[1024 + (wg * 4 + ti - DBG_TS) * 256 + k] = c; }
#else
#define TR(e)
#define TRS(k)
#endif
static __device__ __forceinline__ float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
static __device__ __forceinline__ u16 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
static __device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
static __device__ __forceinline__ float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

// GELU, tanh form: 0.5 v (1 + tanh(u)), u = sqrt(2/pi) (v + 0.044715 v^3)  ==  v / (1 + exp(-2u)) = v / (1 + 2^(v (c1 + c3 v^2)))
// with c1 = -2 sqrt(2/pi) log2(e), c3 = 0.044715 c1: 3 multiplies, 1 multiply-add, 1 add, exp2 and reciprocal per element.
static __device__ __forceinline__ float gelu_tanh(float v) {
  const float c1 = -2.302208198144325f, c3 = -0.1029432395800235f;
  return v * rcp(1.0f + ex2(v * (v * v * c3 + c1)));
}
// GELU, erf form: 0.5 v (1 + erf(v / sqrt 2)) == 0.5 v erfc(-v / sqrt 2)   (erfc keeps relative accuracy in the tail)
static __device__ __forceinline__ float gelu_erf(float v) { return 0.5f * v * erfcf(-0.70710678118654752f * v); }

// ---- epilogue ------------------------------------------------------------------------------------------------------
// Accumulator layout (checked by kernels/dev/probe): thread (warp w of the warpgroup, lane l) holds, for column block j,
//   d[4j+0], d[4j+1]: row 16w + l/4,     columns 8j + 2(l%4) + {0, 1}
//   d[4j+2], d[4j+3]: row 16w + l/4 + 8, same columns.
//
// Interior tiles: nothing but shared memory is touched by the consumer threads. The warpgroup's half tile of R (if any)
// was copied in by TMA as four 64-column boxes with the 128-byte swizzle (so the 32 threads of a warp hit 32 different
// banks); scale and bias for the tile's 256 columns were copied in next to it. The results overwrite the R boxes and
// one thread sends the four boxes to Y by TMA.   ACT: 0 none, 1 GELU tanh, 2 GELU erf. RES: residual present.
template <int ACT, int RES>
static __device__ __forceinline__ void epilogue_smem(float* d, unsigned char* eb, u32 wig, u32 lane) {
  const u32 q = lane >> 2, c4 = lane & 3;
  const float2* sc = (const float2*)(eb + 4 * BOX_BYTES + c4 * 8);
  const float2* bi = (const float2*)(eb + 4 * BOX_BYTES + 1024 + c4 * 8);
  unsigned char* row = eb + (wig * 16 + q) * 128 + c4 * 4;      // second row of the thread: + 8 rows = + 1024 B
  u32* px[8];
#pragma unroll
  for (int jj = 0; jj < 8; jj++) px[jj] = (u32*)(row + ((jj ^ q) << 4));   // swizzled 16-byte chunk of column block jj
#pragma unroll
  for (int h = 0; h < 32 / ECH; h++) {
    u32 ra[ECH], rb[ECH]; float2 s[ECH], b[ECH];
#pragma unroll
    for (int i = 0; i < ECH; i++) {
      int j = h * ECH + i; s[i] = sc[4 * j]; b[i] = bi[4 * j];
      if (RES) { ra[i] = px[j & 7][(j >> 3) * (BOX_BYTES / 4)]; rb[i] = px[j & 7][(j >> 3) * (BOX_BYTES / 4) + 256]; }
    }
#pragma unroll
    for (int i = 0; i < ECH; i++) {
      int j = h * ECH + i;
      float v0 = d[4 * j + 0] * s[i].x + b[i].x, v1 = d[4 * j + 1] * s[i].y + b[i].y;
      float v2 = d[4 * j + 2] * s[i].x + b[i].x, v3 = d[4 * j + 3] * s[i].y + b[i].y;
      if (ACT == 1) { v0 = gelu_tanh(v0); v1 = gelu_tanh(v1); v2 = gelu_tanh(v2); v3 = gelu_tanh(v3); }
      if (ACT == 2) { v0 = gelu_erf(v0); v1 = gelu_erf(v1); v2 = gelu_erf(v2); v3 = gelu_erf(v3); }
      if (RES) { v0 += h2f((u16)ra[i]); v1 += h2f((u16)(ra[i] >> 16)); v2 += h2f((u16)rb[i]); v3 += h2f((u16)(rb[i] >> 16)); }
      px[j & 7][(j >> 3) * (BOX_BYTES / 4)] = (u32)f2h(v0) | ((u32)f2h(v1) << 16);
      px[j & 7][(j >> 3) * (BOX_BYTES / 4) + 256] = (u32)f2h(v2) | ((u32)f2h(v3) << 16);
    }
  }
}

// Edge tiles (rows >= n or columns >= out): direct, masked global loads and stores; everything decided at run time.
static __device__ __forceinline__ void epilogue_edge(float* d, const float* scale, const float* bias, const u16* R, u16* Y,
                                          u32 n, u32 out, u32 act, u32 row0, u32 col0) {
  bool p0 = row0 < n, p1 = row0 + 8 < n;
#pragma unroll
  for (int j = 0; j < 32; j++) {
    u32 c = col0 + 8 * j;
    if (c < out) {                          // out is even: a column pair is inside or outside as a whole
      float2 s = *(const float2*)(scale + c), b = *(const float2*)(bias + c);
      float v0 = d[4 * j + 0] * s.x + b.x, v1 = d[4 * j + 1] * s.y + b.y;
      float v2 = d[4 * j + 2] * s.x + b.x, v3 = d[4 * j + 3] * s.y + b.y;
      if (act == 1) { v0 = gelu_tanh(v0); v1 = gelu_tanh(v1); v2 = gelu_tanh(v2); v3 = gelu_tanh(v3); }
      else if (act == 2) { v0 = gelu_erf(v0); v1 = gelu_erf(v1); v2 = gelu_erf(v2); v3 = gelu_erf(v3); }
      if (p0) {
        u32* y = (u32*)(Y + (u64)row0 * out + c);
        if (R) { u32 r = *(const u32*)(R + (u64)row0 * out + c); v0 += h2f((u16)r); v1 += h2f((u16)(r >> 16)); }
        *y = (u32)f2h(v0) | ((u32)f2h(v1) << 16);
      }
      if (p1) {
        u32* y = (u32*)(Y + (u64)(row0 + 8) * out + c);
        if (R) { u32 r = *(const u32*)(R + (u64)(row0 + 8) * out + c); v2 += h2f((u16)r); v3 += h2f((u16)(r >> 16)); }
        *y = (u32)f2h(v2) | ((u32)f2h(v3) << 16);
      }
    }
  }
}

// ---- kernel --------------------------------------------------------------------------------------------------------
// Tile order. Tiles are 128 rows x 256 columns. Rows of tiles are grouped RB at a time (so that the X rows of a group,
// XSLICE bytes, stay in the L2 cache); inside a group the order is column tile by column tile. Block b takes the
// positions b, b + blocks, b + 2 blocks, ... of that order. Position p -> (row of tiles ms, column tile nt):
struct Tiling { u32 ntn, ns, rb, total; };
static __device__ __forceinline__ void tile_at(const Tiling& T, u32 p, u32& ms, u32& nt) {
  const u32 per = T.rb * T.ntn, sr = p / per, rem = p - sr * per;
  const u32 left = T.ns - sr * T.rb, rows = left < T.rb ? left : T.rb;
  nt = rem / rows; ms = sr * T.rb + (rem - nt * rows);
}
// A tile takes the shared-memory epilogue when all its 256 columns exist (and, without ROWCLIP, all its 128 rows).
static __device__ __forceinline__ bool is_interior(u32 m0, u32 n0, u32 n, u32 out) {
  return n0 + BN <= out && (ROWCLIP || m0 + BM <= n);
}

extern "C" __global__ void
#if CL > 1
__cluster_dims__(CL, 1, 1)
#endif
linear(const u16* X, const u16* Wt, const float* scale, const float* bias, const u16* R, u16* Y, u32 n, u32 in, u32 out, u32 act,
       const __grid_constant__ TMap tmX, const __grid_constant__ TMap tmW,
       const __grid_constant__ TMap tmR, const __grid_constant__ TMap tmY
#if DBG_TRACE
       , u64* trace
#endif
       ) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const u32 base = (u32)__cvta_generic_to_shared(sm);
  const u32 ebs = base + STAGES * STAGE_BYTES;         // epilogue buffers of the two warpgroups
  const u32 fullb = ebs + 2 * EB_BYTES;                // barriers: full[STAGES], empty[STAGES], ready[2], done[2]
  const u32 emptyb = fullb + 8 * STAGES, readyb = emptyb + 8 * STAGES, doneb = readyb + 16, reqb = doneb + 16;
  const u32 tid = threadIdx.x;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; s++) { bar_init(fullb + 8 * s, 1); bar_init(emptyb + 8 * s, 2 * CL); }
#pragma unroll
    for (int w = 0; w < 2; w++) { bar_init(readyb + 8 * w, 1); bar_init(doneb + 8 * w, 128); }
    bar_init(reqb, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#if CL > 1
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");     // every block's barriers exist before anyone signals them
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#else
  __syncthreads();
#endif

  Tiling T;
  T.ntn = (out + BN - 1) / BN; T.ns = (n + CL * BM - 1) / (CL * BM); T.total = T.ntn * T.ns;
  { u32 rb = XSLICE / (CL * BM * 2 * in); T.rb = rb < 1 ? 1 : rb > T.ns ? T.ns : rb; }
  const u32 kst = (in + BK - 1) / BK;
  const u32 rank = blockIdx.x % CL, p0 = blockIdx.x / CL, pstep = gridDim.x / CL;   // block in its cluster, cluster, clusters

  if (tid >= 256) {
    if (tid == 256) {
      // ---- producer: the X and W tiles of every stage, by TMA, into the ring
      u32 s = 0, ph = 0;
      for (u32 p = p0; p < T.total; p += pstep) {
        u32 ms, nt; tile_at(T, p, ms, nt);
        const int m0 = (ms * CL + rank) * BM, n0 = nt * BN;
        for (u32 ks = 0; ks < kst; ks++) {
          bar_wait(emptyb + 8 * s, ph ^ 1);            // slot released by both warpgroups (true at once the first time round)
          bar_arrive_expect(fullb + 8 * s, STAGE_BYTES);
          tma_load(base + s * STAGE_BYTES, &tmX, fullb + 8 * s, ks * BK, m0);
#if CL > 1      // this block's 1/CL of the W tile, to every block of the cluster
          tma_load_multicast(base + s * STAGE_BYTES + A_BYTES + rank * (B_BYTES / CL), &tmW, fullb + 8 * s, ks * BK, n0 + rank * (BN / CL), (u16)((1 << CL) - 1));
#else
          tma_load(base + s * STAGE_BYTES + A_BYTES, &tmW, fullb + 8 * s, ks * BK, n0);
#endif
          if (++s == STAGES) { s = 0; ph ^= 1; }
        }
      }
    } else if (tid == 288 && !DBG_NOEPI) {
      // ---- epilogue copies: per tile, scale, bias and R into the two epilogue buffers, later the results out to Y
      u32 dph = 0;
      for (u32 p = p0; p < T.total; p += pstep) {
        u32 ms, nt; tile_at(T, p, ms, nt);
        const u32 m0 = (ms * CL + rank) * BM, n0 = nt * BN;
        if (!is_interior(m0, n0, n, out)) continue;
        if (KPRE) bar_wait(reqb, dph);                 // warpgroup 0 is KPRE stages from the end of the tile
#pragma unroll
        for (int w = 0; w < 2; w++) {
          const u32 eb = ebs + w * EB_BYTES, rb = readyb + 8 * w;
          bar_arrive_expect(rb, 2048 + (R ? 4 * BOX_BYTES : 0));
          bulk_load(eb + 4 * BOX_BYTES, scale + n0, 1024, rb);
          bulk_load(eb + 4 * BOX_BYTES + 1024, bias + n0, 1024, rb);
          if (R) {
#pragma unroll
            for (int b = 0; b < 4; b++) tma_load(eb + b * BOX_BYTES, &tmR, rb, n0 + 64 * b, m0 + 64 * w);
          }
        }
#pragma unroll
        for (int w = 0; w < 2; w++) {
          const u32 eb = ebs + w * EB_BYTES;
          bar_wait(doneb + 8 * w, dph);                // all 128 threads of the warpgroup have written their results
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
          for (int b = 0; b < 4; b++) tma_store(&tmY, eb + b * BOX_BYTES, n0 + 64 * b, m0 + 64 * w);
        }
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");     // the buffers are free for the next tile
        dph ^= 1;
      }
    }
  } else {
  // ---- consumers
  const u32 wg = tid >> 7, lane = tid & 31, wig = (tid >> 5) & 3;
  const u32 first = (tid & 127) == 0;                  // the thread of each warpgroup that releases the stages
  // descriptors: start address / 16, leading offset (unused with swizzle) 1, stride of 8 rows = 1024 B, 128-byte swizzle
  const u64 dflags = (1ull << 16) | (64ull << 32) | (1ull << 62);
  const u64 dA0 = (u64)(((base + wg * (A_BYTES / 2)) & 0x3FFFF) >> 4) | dflags;      // stage 0; + STAGE_DESC per stage
  const u64 dB0 = (u64)(((base + A_BYTES) & 0x3FFFF) >> 4) | dflags;
  unsigned char* ebp = sm + STAGES * STAGE_BYTES + wg * EB_BYTES;
  // the empty barriers of the other blocks of the cluster
  u32 rem[7];
#pragma unroll
  for (int i = 0; i < 7; i++) rem[i] = i + 1 < CL ? remote_addr(emptyb, (rank + i + 1) % CL) : 0;
  float d[128];
  u32 s = 0, ph = 0, rph = 0, ti = 0;
  for (u32 p = p0; p < T.total; p += pstep, ti++) {
    u32 ms, nt; tile_at(T, p, ms, nt);
    TR(0)
    const u32 m0 = (ms * CL + rank) * BM, n0 = nt * BN;
#pragma unroll
    for (int i = 0; i < 128; i++) d[i] = 0.f;
#if DBG_TRACE >= 2
    for (u32 k = 0; k < kst; k++) { u32 cnt = 1; MAINLOOP(d, s, ph, cnt, fullb, emptyb, dA0, dB0, first, rem); TRS(k) }
#else
    {
      u32 cnt = kst > KPRE ? kst - KPRE : 0;
      if (cnt) MAINLOOP(d, s, ph, cnt, fullb, emptyb, dA0, dB0, first, rem);
      if (KPRE && wg == 0 && first && is_interior(m0, n0, n, out) && !DBG_NOEPI) bar_arrive(reqb);
      cnt = kst > KPRE ? KPRE : kst;
      if (cnt) MAINLOOP(d, s, ph, cnt, fullb, emptyb, dA0, dB0, first, rem);
    }
#endif
    TR(1)
    if (DBG_NOEPI) {
      float t = 0;
#pragma unroll
      for (int i = 0; i < 128; i++) t += d[i];
      *(float*)(ebp + (tid & 127) * 4) = t;
    } else if (is_interior(m0, n0, n, out)) {
      bar_wait(readyb + 8 * wg, rph); rph ^= 1;         // scale, bias and R of this tile are in the buffer
      TR(2)
      if (R) { if (act == 0) epilogue_smem<0, 1>(d, ebp, wig, lane); else if (act == 1) epilogue_smem<1, 1>(d, ebp, wig, lane); else epilogue_smem<2, 1>(d, ebp, wig, lane); }
      else   { if (act == 0) epilogue_smem<0, 0>(d, ebp, wig, lane); else if (act == 1) epilogue_smem<1, 0>(d, ebp, wig, lane); else epilogue_smem<2, 0>(d, ebp, wig, lane); }
      TR(3)
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      bar_arrive(doneb + 8 * wg);
      TR(4)
    } else {
      const u32 row0 = m0 + wg * 64 + wig * 16 + (lane >> 2), col0 = n0 + (lane & 3) * 2;
      epilogue_edge(d, scale, bias, R, Y, n, out, act, row0, col0);
    }
  }
  }
#if CL > 1
  // No block may leave (and give up its shared memory) while another block of the cluster can still signal its barriers.
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif
}

#endif  // FINCH_SM == 90
