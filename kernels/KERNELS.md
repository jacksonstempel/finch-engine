# Optimized CUDA kernels: launch table and developer notes

Sources: `rows.cu` (embed, layernorm, widen, blend, pool, sigmoid), `linear_mma.cu` (linear, `mma.sync` core),
`attention.cu`. Signatures are exactly those of DESIGN.md ("Entry-point signatures"). Every file compiles alone with
`nvcc -ptx` for `sm_80` and `sm_90a` and references no external code (`build.sh` checks: no `.extern`, no `call`).

## Launch table (rows for `KERNELS` in `src/cuda.rs`)

Grid = `(ceil(X / ux), ceil(Y / uy), 1)`, 1 where `u` is 0; no kernel needs dynamic shared memory (all static, at most
48 KB, so no `cuFuncSetAttribute`).

| entry | file | block | per (ux, uy) | X, Y | usable when |
|---|---|---|---|---|---|
| `embed` | rows | (256, 1) | (8, 0) | T, W | W % 8 == 0 |
| `layernorm` | rows | (256, 1) | (8, 0) | n, W | W % 8 == 0 |
| `widen` | rows | (256, 1) | (4096, 0) | n | always |
| `linear` | linear_mma | (128, 1) | (128, 128) | n, out | in % 16 == 0 and out % 16 == 0 |
| `attention` | attention | (256, 1) | grid (tiles x heads, 1) | tiles of the host's list | W / heads == 64 |
| `blend` | rows | (256, 1) | (64, 0) | R, W | W % 8 == 0 |
| `pool` | rows | (320, 1) | (1, 0) | P, E | W % 8 == 0, W <= 2560, pool_heads <= 4 |
| `sigmoid` | rows | (256, 1) | (2048, 0) | n | always |

What the kernels rely on: pointers 16-byte aligned (DESIGN.md gives 256). No kernel reads or writes outside the arrays
of its signature: the spare rows of DESIGN.md are not needed (edge tiles of `linear` and keys outside a block's windows
in `attention` are zero-filled by zero-length `cp.async` copies, stores are per row). `scale`, `bias`, `pos`, `win`,
`tok_res`, `tok_w`, `res`, `key`, gains: exact sizes.

Notes for the host:

- `linear` needs the grid to be exactly `(ceil(n / 128), ceil(out / 128))` (the table's rule); which tile a block
  computes follows from its linear index `blockIdx.x + blockIdx.y * gridDim.x`, in an order that keeps a slab of the
  weights in the L2 cache. The slab size is a compile-time constant, `LIN_L2_BYTES`: 16 MB in the sm_90a text
  (measured on the H100), 4 MB in the sm_80 text, a guess for the 3 to 6 MB L2 caches of RTX 30 cards that could
  not be measured here.
- `linear_mma.cu` is the `mma.sync` core for both sets; on the H100 it is the fallback and the comparison for the
  `wgmma` core (about half of cuBLAS there, see below).
- `blend` skips tokens of weight 0 and finds a row's tokens by scanning `tok_res` in every block (64 rows per block):
  work grows as T * R / 64. Fine at today's sizes (0.1 ms at T = 32,768); a host-built list of the tokens of each
  row would make it a pure gather.
- `pool`: one block per protein, limits W <= 2560 and pool_heads <= 4 (the "usable when" above). With `att` (focus
  wanted) the thread that finishes head j of a step of 4 rows also stores their 4 scores (FP32, 4 bytes each: 16 bytes
  per residue at 4 heads); the step's loop is otherwise the same. The stores raise the kernel's registers from 128 to
  161 on the H100 (sm_90a text; the sm_80 text stays at 128), still one block of 320 threads per multiprocessor.
  Measured (H100, 650M, 5,000 proteins, `FINCH_TIMERS`): `pool` 46.6 ms in all without the scores, 47.6 ms with;
  the run with focus 4% slower in all (285,000 -> 275,000 residues/s; before, focus meant downloading the residue
  states and no pipelining: 93,000).
- Both PTX sets are the same source; the compilers differ as in `./dev.sh ptx` (sm_80: CUDA 12.4, PTX 8.4; sm_90a:
  CUDA 13.0), and `build.sh` uses the same ones. Both texts pass every check below on the H100 and run at the same
  speed. No RTX card exists here: the sm_80 text was assembled for sm_86 with `ptxas` and its machine code read
  (same instructions in the loops, no spills), but never run on such a card.

## Measured on one H100 (job with nothing else on the card)

`linear` (TFLOP/s = 2 n in out / time; the layer's own epilogue; cuBLAS = `torch.matmul` FP16, no epilogue). The
sm_80 text (CUDA 12.4, 4 MB slab) at both n, the sm_90a text (CUDA 13.0, 16 MB slab) at n = 16,384:

| in -> out | sm_80, n = 16,384 | sm_80, n = 65,536 | sm_90a, 16,384 | cuBLAS 16,384 | cuBLAS 65,536 |
|---|---|---|---|---|---|
| 1280 -> 3840 | 330 | 332 | 335 | 637 | 590 |
| 1280 -> 1280, + R | 306 | 313 | 306 | 581 | 583 |
| 1280 -> 5120, GELU | 319 | 320 | 326 | 616 | 590 |
| 5120 -> 1280, + R | 331 | 335 | 340 | 652 | 630 |
| 2560 -> 7680 | 342 | 344 | 347 | 638 | 624 |
| 2560 -> 2560, + R | 325 | 329 | 333 | 643 | 636 |
| 2560 -> 10240, GELU | 334 | 336 | 341 | 665 | 620 |
| 10240 -> 2560, + R | 338 | 346 | 341 | 674 | 655 |

So this core runs at 50 to 55% of cuBLAS on the H100. Machine code of a step of 32 inputs per thread: 64
`HMMA.16816.F32`, 16 `LDSM.16.M88.4`, 8 `LDGSTS.E.BYPASS.128`, accumulators in registers (247 registers per thread, 2
blocks = 8 warps per SM by registers and by shared memory; local memory is used only by the erf epilogue of the head).
`ncu` on this build: tensor pipe 59-65% busy, 1.2-1.3 instructions issued per cycle; stalls per issued instruction
(5120 -> 1280 / 1280 -> 3840): fixed-latency wait 2.2 / 2.1, memory-queue throttle 1.0 / 0.8, barrier 0.75 / 0.5,
tensor-pipe throttle 0.7 / 0.5, global-memory wait 0.3; L2 hit rate 73% / 90%; 1.1% of the shared-memory accesses
meet a bank conflict. What the copies cost: the same loop with no copies runs at 548 TFLOP/s (tensor pipe 84%), with
half the copies at 409. Tried without gain: 16 warps per SM (64 x 32 warp tiles), 3 blocks per SM, 256 x 128 and
128 x 256 tiles, 4 to 8 stages, `cp.async.ca`, operands that never miss the L2 cache. So on the H100 this core is bound
by issuing the `cp.async` and `ldmatrix` instructions next to the multiplies, which is what `wgmma` (operands straight
from shared memory) removes; on an RTX 30/40 card the tensor pipe is slower relative to the rest and the same code
should sit closer to the card's limit (not measured: no such card here).

`attention` (per layer; equivalent TFLOP/s counts 256 FLOP per query-key pair and head; `bench_attention.py`; "before"
= the kernel up to commit 744ce3c, blocks of 128 consecutive tokens of the batch, "tiles" = the window-local tiles below):

| batch | 650M before | 650M tiles | 3B before | 3B tiles |
|---|---|---|---|---|
| 64 windows of 300-600 tokens (T = 28,986) | 0.52 ms, 133 | 0.46 ms, 152 | 1.02 ms, 137 | 0.90 ms, 155 |
| 16 windows of 1,024 tokens | 0.44 ms, 195 | 0.44 ms, 197 | 0.88 ms, 196 | 0.86 ms, 199 |
| 80 windows of 412 tokens | 0.54 ms, 129 | 0.50 ms, 139 | 1.05 ms, 132 | 0.99 ms, 141 |
| 2,000 windows of 3-40 tokens (T = 43,832) | 0.35 ms, 18 | 0.30 ms, 20 | 0.68 ms, 18 | 0.59 ms, 21 |
| first dev batch in input order (76 windows, T = 32,766) | | 0.63 ms, 176 | | 1.27 ms, 177 |

**Window-local tiles (December 4).** The host (`attention_tiles` in `src/cuda.rs`, the same rule in
`kernels/dev/launch.py`) cuts the batch into tiles of at most 128 query rows and uploads the list once per batch
(`tiles`: pairs first token, rows; T pairs of room, since one-token windows are legal): a window of 128 tokens or more
is cut from its own first token (the last tile shorter), a run of consecutive shorter windows is packed into one tile
while it fits. Block b takes tile b / heads, head b % heads (grid = tiles x heads, one dimension), so the heads of a
tile run side by side and share its K and V rows in L2. Key stages start at the first token of the tile's first
window, not at multiples of 64 of the batch. The list is sorted by the keys a tile walks, most first (longest-first:
the long blocks start first, the short ones fill the tail): 1.5-2% faster than input order over 8 dev batches
(5.05 against 5.14 ms per layer at 650M, 10.10 against 10.25 at 3B). Whole pass, 2,500 dev proteins (`FINCH_TIMERS`):
`cuda_attention` 994 -> 856 ms (650M), 2,288 -> 2,039 ms (3B); proteins/s 659 -> 674 and 193 -> 196. A tile that is
the short tail of a long window still holds a block of 8 warps for the whole key walk (12.7% of the warp slots of
the dev set are rows past a tile's end); 64-row tiles would halve that but double the K/V traffic (not tried).
What the remaining time is (ncu, first dev batch, 650M): issue slots 44% busy, 1.77 instructions per cycle, 4 warps
per scheduler (registers: 128 per thread, 2 blocks per SM); stalls per issued instruction: wait 1.96, long
scoreboard 1.56 (the rotation's `cos`/`sin` loads and the queries' set-up), short scoreboard 0.92, barrier 0.91; the
loop's back edge (barrier) holds 8% of the stall samples, the rotation's loads about 7%. An experiment build with no
K rotation runs the dev batch in 0.548 ms instead of 0.634 (-14%): the rotation is worth moving out of the loop, but
a separate pass over K costs about as much as it saves (0.065 ms at 650M); it belongs in the QKV linear's
epilogue. Fetching the next stage's `cos`/`sin` into registers before the multiply spills (128-register cap) and
is 10% slower; taking the position from the window start instead of loading `pos` changes nothing.

For scale: PyTorch's `scaled_dot_product_attention` in FP16 on the same card (no rotary, uniform lengths): 0.31 ms
(280) for 16 x 1,024 and 0.44 ms (158) for 80 x 412 at 650M. Machine code of a key stage per warp: 68 `HMMA` (32
scores, 32 probabilities x V, 4 for the denominators), 32 `LDSM` (16 plain for K, 16 transposed for V), 32 `MUFU.EX2`,
16 `F2FP` packs; 128 registers per thread, 2 blocks = 16 warps per SM. `ncu` (first batch): tensor pipe 25% busy,
1.69 instructions per cycle; stalls per issued instruction: wait 1.9, global-memory wait 1.8, barrier 1.3,
shared-memory wait 1.0; 11% of the shared-memory accesses meet a bank conflict (not traced to an instruction). Mixed
lengths cost about 1.5 times the aligned case: a block of 128 rows that straddles two windows walks the keys of both
(each warp working on one), and stages are aligned to multiples of 64 in the global token list. With the `wgmma`
`linear`, attention's share of a pass about doubles (below), so this is the next place to look.

Row kernels (GB/s = bytes read + written / time; plain copy kernel and `cuMemcpyDtoD`: 2,860 GB/s):

| kernel | 650M (T = 32,768) | 3B (T = 16,384) | machine code of the loop; `ncu` (650M) |
|---|---|---|---|
| `embed` | 2,790 (98%) | 2,780 (97%) | one `LDG.E.128`, one `STG.E.128` per piece; DRAM 64% of peak, stall: memory wait |
| `layernorm` | 2,595 (91%) | 2,030 (71%) | 128-bit loads in 3 sweeps (the 2nd and 3rd from the L1 cache: hit rate 79%), 10 `SHFL` per row, 128-bit stores; DRAM 73% of peak, stall: memory wait |
| `widen`, 256 M values | 2,850 (100%) | same | one `LDG.E.128`, two `STG.E.128` per 16 values (byte loads only in the tail) |
| `sigmoid`, 64 M values | 2,660 (93%) | same | one `LDG.E.128`, 8 `MUFU.EX2` + 8 `MUFU.RCP`, two `STG.E.128` |
| `blend` | 1,450 (51%) | 1,535 (54%) | scan of `tok_res` with one shared-memory atomic per hit, then 128-bit gathers; DRAM 40% of peak, stall: memory wait (latency, not bandwidth) |
| `pool` (79 / 39 proteins of 410) | 373 (13%) | 346 (12%) | 80 `SHFL` and 4 barriers per 4 rows; DRAM 10% of peak, stalls: barrier, shared memory |

Not near copy speed, plainly: `pool` (one block per protein, two barriers and 80 shuffles per step of 4 rows),
`blend` (the scan), and `layernorm` at W = 2560 (the row no longer stays in the L1 cache between sweeps; holding it
in registers would fix that). At the sizes of a real batch `widen` (15 to 79 MB per call: 68 to 88% of copy) and
`sigmoid` (2 to 4 MB: 7 us) are bound by the launch itself. `pool`, `blend` and `sigmoid` together take 0.35 to 0.5 ms once
per batch. Share of a whole pass (64 windows of 300-600 tokens, 650M, 134 ms of kernel time, 217,000 tokens/s):
`linear` 80%, `attention` 14%, `layernorm` 3.6%, `widen` 2.0%, everything else 0.4% (3B: 87%, 8%, 2.5%, 1.9%).

PTX text and the driver's compile at first load (empty compile cache; later loads take under 10 ms): `rows` 119 KB,
0.17 s; `linear_mma` 527 KB, 0.56 s; `attention` 87 KB, 0.11 s; per set.

Against PyTorch's goldens (`test_model.py`, limits `TOL['cuda']`): 650M whole model as one mixed batch (17 windows of
3 to 1,024 tokens): hidden rel 2.7e-3, 1 - cos 8.8e-5, pooled rel 9.1e-4, logits 0.059, scores 3.1e-3, no call
flipped; 3B: 4.6e-3, 1.7e-5, 7.9e-4, 0.039, 1.8e-3. (The 650M logit figure moves with rounding details: 0.037 with
the first attention kernel, 0.059 with the present one while hidden, cosine and pooled improved; FP16 storage alone
gives 0.056 in the host's emulation, the reference kernels 0.050.)

## FP16 weights kept on the card (December 4)

`Gpu::resident` in `src/cuda.rs`: when the FP16 copies of every linear layer (650M 1.3 GB, 3B 5.6 GB, with the head)
fit next to the buffers of a full batch and a margin (the largest of 1 GB, a tenth of the card, and the batch
buffers again, so that `batch_tokens` keeps 32,768), they are widened once at start-up and `widen` no longer runs per
layer; otherwise (an RTX 3050 Ti's 4 GB, or `FINCH_CUDA_RESIDENT=0`) the weights are widened before every use as
before. `FINCH_DEBUG=1` prints the decision. Alternating runs on the H100: 650M within noise (+0.5% on average,
`widen` 69 ms gone but `linear` about 20 ms slower: the widen used to leave W in L2 right before its multiply), 3B
+1.1% (195.6 -> 197.7 proteins/s; `widen` 166 ms gone, `linear` about 90 ms slower). Scores bit-identical.

## `linear` on the H100: `linear_sm90.cu` (`wgmma` + TMA; sm_90a set only)

Not a row of the launch table above: the launch contract (four tensor maps made with `cuTensorMapEncodeTiled`, 217,176
bytes of dynamic shared memory, block of 320 threads, a one-row grid of persistent blocks
`ceil(tiles / ceil(tiles / SMs))` with `tiles = ceil(n / 128) * ceil(out / 256)`) is the header of the file and the
note under the signature table of DESIGN.md. `linear_mma` takes the calls it refuses (out not a multiple of 256 goes
there by the host's choice: the head's last layer) and every call of the sm_80 set.

Structure: one persistent block per SM; two consumer warpgroups (64 rows each of a 128 x 256 output tile), one
producer thread issuing TMA copies of X[128 x 64] and W[256 x 64] into a ring of 3 shared-memory stages, one thread
for the epilogue copies. Four `wgmma.mma_async` m64n256k16 per stage; the multiply loop is hand-written PTX (the
compiler put a wait in front of every `wgmma`). Epilogue entirely in shared memory: R in and Y out by TMA as swizzled
64 x 64 boxes, scale and bias by bulk copy.

TFLOP/s on one H100 (`kernels/dev/bench.cpp vs`, one process, kernel and cuBLAS 13.0.2 `cublasHgemm` alternating, 1 s
warm-up, medians of 9 batches of 0.1 s; kernel = with its epilogue, gemm = bare product, into Y = cuBLAS with
beta != 0; run-to-run about 2-3%):

| in -> out (epilogue) | kernel, n = 16,384 | gemm | into Y | kernel, n = 65,536 | gemm | into Y |
|---|---|---|---|---|---|---|
| 1280 -> 3840 | 635 | 654 | | 651 | 709 | |
| 1280 -> 1280, + R | 557 | 651 | 591 | 572 | 654 | 609 |
| 1280 -> 5120, GELU | 565 | 704 | | 588 | 713 | |
| 5120 -> 1280, + R | 657 | 699 | 640 | 654 | 687 | 699 |
| 2560 -> 7680 | 685 | 704 | | 692 | 699 | |
| 2560 -> 2560, + R | 620 | 673 | 662 | 643 | 684 | 688 |
| 2560 -> 10240, GELU | 662 | 706 | | 657 | 707 | |
| 10240 -> 2560, + R | 697 | 689 | 687 | 707 | 709 | 724 |

Without an epilogue the kernel runs at 675-712 (cuBLAS about 700); the multiply-only ceiling of this layout (no
copies) is 891. PyTorch FP16 for the same layer (product then GELU, or `addmm_`), n = 16,384: 432 (1280 -> 1280),
475 (1280 -> 5120), 602 (5120 -> 1280), 543 (2560 -> 2560), 592 (2560 -> 10240), 640 (10240 -> 2560).

Against n (kernel / cuBLAS gemm): below about 8,000 rows the kernel falls behind where `out` is 1280 or 2560 (few
128 x 256 tiles per SM: at n = 2,000, out = 1280 there are 80 tiles for 132 SMs): 1280 -> 1280: 377/388 at 2,000,
430/545 at 4,096, 475/543 at 8,192; 5120 -> 1280: 440/632, 464/622, 571/670; 2560 -> 2560: 444/605, 560/610, 624/623.

What limits it: bytes copied into shared memory (about 43 B per cycle and SM): a stage takes 1,120-1,200 cycles
against 1,000 for the tensor cores; loading half of X or half of W reaches the ceiling. GELU takes about 5,300 cycles
per tile, more than the 3-stage ring absorbs (the producer idles about 2,000 cycles per K = 1280 tile). `ncu` at
1280 -> 3840, n = 16,384 (ours from a cluster-of-2 build): tensor pipe busy 77% (cuBLAS 13: 86%), L2 hit rate 85%
(96.6%), L2 sectors read 41.9 M (24.2 M), DRAM read 111 MB (66 MB). cuBLAS 13's kernel there:
`sm90_xmma_gemm_f16f16_f16f16_f16_tn_n_tilesize128x256x32`, cluster 8, grid 120, block 384, 168 registers, 231 KB
shared memory. Machine code of the shipped loop per stage: full-barrier wait, `WARPGROUP.ARRIVE`, three
`HGMMA.64x256x16.F32` with only descriptor updates between them, a fourth with `gsb0`, `WARPGROUP.DEPBAR.LE`,
empty-barrier arrive; 167 registers.

Measured dead ends: direct global stores for Y (-19%); cluster multicast of W (2 blocks: 0; 4 or 8: +6-8% per SM but
only 120 SMs run and launches wait for whole clusters: net slightly negative); a fourth stage without epilogue (0);
L2 promotion (0); staggered warpgroups (0 or negative). `widen` before the multiply: 0.7-4.4% of a layer at
n = 16,384, within noise at 65,536.

Not tried, most promising first: (1) cuBLAS 13's layout: K = 32 stages (about 9 slots in 231 KB), cluster 8 on 120
SMs, no 70 KB of epilogue staging; (2) explain and remove the L2 re-reads (the Y store stream probably evicts X and
W); (3) int8 W in the load path (halves the W bytes copied, removes `widen`; needs conversion in the SM; an
experiment that loaded half of each W stage ran 4-14% faster: an upper bound); (4) a fourth stage for tiles without
R, with half-size Y staging, so the producer does not idle during GELU (estimated +4% on 650M fc1); (5) 64-row work
units for n below about 8,000; (6) a 192 x 256 tile with three consumer warpgroups (20% fewer bytes per flop; needs
about 270 KB of shared memory without a smaller epilogue buffer).

## Developer harness (`kernels/dev/`, not shipped)

Python + ctypes on `libcuda.so.1`: loads the PTX with `cuModuleLoadData` and launches with `cuLaunchKernel`, as finch
does; references are numpy float64 (`ref.py`, the definitions of `src/ops.rs`).

    echo JOBID > scratch/jobid            # a job made with: sbatch ... --gres=gpu:1 --wrap "sleep infinity"
    kernels/dev/job.sh kernels/build.sh sass                 # PTX -> scratch/build, machine code next to it
    kernels/dev/job.sh bash -c '$PY kernels/dev/test_rows.py && $PY kernels/dev/test_linear.py && $PY kernels/dev/test_attention.py'
    kernels/dev/job.sh bash -c '$PY kernels/dev/test_model.py 650m && $PY kernels/dev/test_model.py 3b'      # goldens
    kernels/dev/job.sh bash -c '$PY kernels/dev/bench_linear.py; $PY kernels/dev/bench_linear.py --torch'  # also bench_attention, bench_rows, bench_model
    kernels/dev/job.sh kernels/dev/ncu.sh linear --section WarpStateStats -- kernels/dev/bench_linear.py --n 16384

`FINCH_SET=sm90a` in front of a test or benchmark runs the other PTX set.

`job.sh` runs a command inside the job with `HOME` and the driver's PTX cache pointed into `scratch/` (nothing is
written under /home).
