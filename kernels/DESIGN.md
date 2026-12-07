# CUDA backend: design

One forward pass for NVIDIA cards that stays on the card from tokens to scores, written as one piece. The Vulkan FP32
path stays for other GPUs; the CPU path is unchanged. Semantics are those of `src/ops.rs` (`encode`, `pool`, `head`);
this file fixes the data layout and the kernel interfaces so the kernels and the host code fit without negotiation.

## Goals (set by the user, December 3, 2026)

- H100 first, RTX cards second. Targets on one H100, 2,500 development proteins (about 410 residues on average),
  start-up reported separately: **1000 proteins/s (650M), 250 proteins/s (3B)**. Pass mark: the PyTorch training-code
  path, 393 and 168.
- No dependencies: kernels are compiled at build time to PTX text and to machine code for compute capability 9.0 and
  8.x, both embedded in `finch`; at run time `finch` loads the CUDA library that the NVIDIA driver installs
  (`libcuda.so.1`, `nvcuda.dll`) and hands it the machine code, or else the PTX (driver API:
  `cuInit`, `cuModuleLoadData`, `cuLaunchKernel`). No cuBLAS, no CUTLASS in the product.
- Weights stay int8 in the file and in card memory. Arithmetic: FP16 operands, FP32 accumulation.

## Measured facts the design rests on (H100, driver 595.71.05)

- cuBLAS FP16/BF16 matrix multiply at our layer shapes: 700-770 TFLOP/s; FP32: about 45; nominal FP16 peak 989.
  PyTorch attention-shaped products (head width 64): 56 TFLOP/s at 412 residues, 148 at 1,024.
- Work per 410-residue protein: about 0.56 TFLOP (650M), 2.4 TFLOP (3B); attention is about 5% and 2.6% of it.
  So 1000/s and 250/s mean about 560-600 TFLOP/s sustained over the whole pass.
- `tools/precision_test.py` (650M, 2,500 proteins, against FP32): every stored tensor rounded to FP16, layer norm and
  softmax computed in FP32: mean 7e-7, 99.9% within 0.00017, worst 0.011, 5 calls of 21.8 M flipped at 0.5. Everything in
  FP16 including layer-norm and softmax arithmetic: worst 0.036, 30 flips. So: **store FP16, compute layer norm, softmax,
  GELU and the epilogue in FP32.**
- PTX specification (text copy: `scratch/ptx/ptx_isa.txt`, from docs.nvidia.com): `wgmma.mma_async` (H100 only,
  `sm_90a`): D[64 x N] += A[64 x 16] B[16 x N], FP16 x FP16 with FP32 accumulate allowed, B only from shared memory
  through a descriptor, A from shared memory or registers. `mma.sync` (m16n8k16, FP16 x FP16 -> FP32) is the instruction
  for RTX 30 and later; papers report it capped near 63% of peak on H100 (not measured by us). Hence two multiply cores.
- Tools on the cluster: `nvcc` 13.0 (`/usr/local/cuda/bin`, stamps PTX `.version 9.0`) and 12.4 (`module load cuda/12.4`);
  `cuobjdump -sass` / `nvdisasm` show the machine code the card runs; `ncu` (hardware counters) works inside a job.

## How kernels are written

CUDA C++ supplies loops, constants and index arithmetic. The hot inner loops (the two multiply cores, attention) are
straight-line code where each statement is one named hardware instruction, written verbatim (`asm volatile`): tensor-core
multiply, matrix loads, asynchronous copies. No library templates. For every hot loop, read the machine code
(`cuobjdump -sass`) and the `ncu` counters as soon as it runs; where the compiled loop is not what was written, replace
that loop with hand-written PTX.

Two PTX modules are embedded: `sm_90a` (H100: `wgmma` multiply core) and `sm_80` (RTX 30 and later: `mma.sync` core,
also the fallback on any card where the first does not load). Everything except the multiply core is shared source.

## Data on the card

T = tokens in the batch (every window with its `<cls>` and `<eos>`, concatenated, no padding), W = width, F = FFN width,
S = windows, R = residues in the batch (tokens without cls/eos, after blending overlapping windows), P = proteins.
All matrices are row-major, one row per token.

| buffer | type and shape | what |
|---|---|---|
| `ids` | u32[T] | token ids |
| `pos` | u16[T] | position of the token inside its window (0 = cls), for the rotary step |
| `win` | u32[S + 1] | first token of each window, and T |
| `h` | f16[T x W] | residual stream |
| `x` | f16[T x W] | layer-norm output |
| `qkv` | f16[T x 3W] | Q, K, V rows (Q already carries head_dim^-0.5: folded into the scale by `tools/pack.py`) |
| `ctx` | f16[T x W] | attention output before the `out` linear |
| `ff` | f16[T x F] | FFN hidden |
| `w16` | f16[max(out x in)] | one layer's weights widened from int8 (scratch) |
| weights | i8[out x in], f32 scale[out], f32 bias[out] | as in the file (`FORMAT.md`); layer-norm gain and bias f32[W] |
| `tok_res` | u32[T], f32 `tok_w`[T] | residue row of each token in `hb` (cls/eos: weight 0) and its blend weight |
| `hb` | f16[R x W] | blended final hidden states, one row per residue |
| `res` | u32[P + 1] | first residue row of each protein, and R |
| `scores` | f32[P x terms] | sigmoid outputs (downloaded; ontology propagation stays on the host, `src/go.rs`) |

The window layout and blend weights are inputs: any overlap scheme (see
`reports/experiments/DISTILL-DEPLOY-001/overlap_windows/` in the NODES repository) is a different `win`, `tok_res`,
`tok_w` and needs no kernel change. The host takes them from `seq::windows` and `seq::join_weights` (the weights of
`seq::join`, which joins the windows on the CPU and Vulkan paths): overlapping 1,022-residue windows, each handing
over to the next across 256 residues; a residue a window holds without contributing has weight 0.

## Kernels (entry points, `extern "C"`, same names in both modules)

1. `embed(ids, table f16[vocab x W]) -> h`.
2. `layernorm(in f16[n x W], gain, bias, eps) -> out f16[n x W]`: FP32 inside, one pass per row.
3. `widen(i8[n]) -> f16[n]`: exact (|q| <= 127).
4. `linear(X f16[n x in], W f16[out x in], scale f32[out], bias f32[out], act, R f16[n x out] or null) -> Y f16[n x out]`:
   `Y = act(scale * (X W^T) + bias) + R`, FP32 accumulate and epilogue, `act` in {none, GELU tanh form, GELU erf form}.
   `Y` may be the same buffer as `R` (the residual updates are `h = linear(...) + h`). Any n, in, out that the models use
   (in, out multiples of 16; n arbitrary: the edge tile is handled in the kernel).
5. `attention(qkv, pos, win, cos, sin, heads) -> ctx`: per window and head, rotary on Q and K as they are loaded,
   scores, softmax in FP32, times V. Windows never attend across each other.
6. `blend(h f16[T x W], tok_res, tok_w) -> hb f16[R x W]`: `hb[tok_res[t]] += tok_w[t] * h[t]` (FP32 sums).
7. `pool(hb, res, key f32[pool_heads x W]) -> pooled f16[P x (1 + pool_heads) W]`: mean and attention slots, as
   `ops::pool`, FP32 inside; when the attention focus is wanted also `att f32[R x pool_heads]`, the heads' scores
   `hb_r . key_j` (16 bytes per residue at 4 heads), which come down with the scores; the host makes the focus of them
   (`ops::focus_from_scores`, with the CPU path's `ops::Focus`).
8. Head: `layernorm`, `linear` (GELU erf), `linear`, then `sigmoid -> scores f32`.

Per encoder layer: `layernorm(h) -> x`; `widen` + `linear(x, qkv) -> qkv`; `attention -> ctx`;
`widen` + `linear(ctx, out, R = h) -> h`; `layernorm(h) -> x`; `widen` + `linear(x, fc1, GELU tanh) -> ff`;
`widen` + `linear(ff, fc2, R = h) -> h`. Then `layernorm(final) -> h`, `blend`, `pool`, head. The host queues the whole
batch and synchronises once, when it downloads `scores` (and `att`, with focus).

`widen` per use is the first, simplest way to keep int8 on the card and the multiply core standard; measure its share and
move the widening into the multiply's load path only if that share is material.

## Checks and timing

- Per-layer references: `tools/golden.py` tensors (from the int8-rounded weights), compared with `tools/compare.py`
  through `--dump` (the option was removed after 0.8.1: these comparisons need a build up to 0.8.1); tolerances for this path are wider than the FP32 ones (FP16 storage): set from
  `tools/precision_test.py`, not by eye. (Done: `TOL['cuda']` in `tools/compare.py` is 3 times what
  `tools/golden.py --store16`, PyTorch in FP64 with every stored tensor rounded to FP16, shows on the 650M goldens.)
- Final scores: the self-test stored in the weights file, and fidelity against PyTorch FP32 on the 2,500.
- Timing: per-kernel wall time from the host (`FINCH_TIMERS`), `ncu` per kernel, on a GPU job that runs nothing else.

## Entry-point signatures

The contract between the kernels (`kernels/*.cu`) and the host (`src/cuda.rs`). Every entry point is
`extern "C" __global__ void NAME(...)` with exactly these arguments in this order. `half` = IEEE 16-bit float
(`__half`), `u32` = `unsigned int`, `u16` = `unsigned short`, `i8` = `signed char`; every size is a `u32`, `eps` a
`float`; pointers are device pointers. Index arithmetic must be 64-bit (`size_t`): `n * out` passes 2^32.

| entry | arguments (in order) | what it computes |
|---|---|---|
| `embed` | `const u32 *ids, const half *table, half *h, u32 T, u32 W` | `h[t][c] = table[ids[t]][c]`; `table` is f16[vocab x W] |
| `layernorm` | `const half *in, const float *gain, const float *bias, half *out, u32 n, u32 W, float eps` | per row of `W`: `out = (in - mean) / sqrt(var + eps) * gain + bias`, FP32 inside (population variance) |
| `widen` | `const i8 *in, half *out, u32 n` | `out[i] = (half) in[i]` (exact) |
| `linear` | `const half *X, const half *Wt, const float *scale, const float *bias, const half *R, half *Y, u32 n, u32 in, u32 out, u32 act` | `Y[t][o] = act(scale[o] * sum_k X[t][k] Wt[o][k] + bias[o]) + (R ? R[t][o] : 0)`; `X` is [n x in], `Wt` [out x in], `R`, `Y` [n x out]; FP32 sum and epilogue, one rounding to f16 at the end; `act`: 0 none, 1 GELU tanh form, 2 GELU erf form; `R` is null (0) or the residual |
| `attention` | `const half *qkv, const u16 *pos, const u32 *win, const float *cos, const float *sin, half *ctx, const u32 *tiles, u32 T, u32 S, u32 W, u32 heads` | per window `s` (tokens `win[s] .. win[s+1]`, at most 1024) and head `a` (`hd = W / heads`): `ctx[t][a hd + d] = sum_j softmax_j(q'_t . k'_j) v_j[d]` over the tokens `j` of `t`'s window; row `t` of `qkv` is `[q | k | v]`, each `W` wide; `q'`, `k'` = rotary by `pos[t]`: with `half = hd / 2`, `c = cos[pos half + d]`, `s = sin[pos half + d]`: `x'[d] = x[d] c - x[d + half] s`, `x'[d + half] = x[d + half] c + x[d] s`; `cos`, `sin` are f32[1024 x hd/2]; `win` is u32[S + 1]; softmax in FP32; `tiles`: the host's work list for `attention.cu` (pairs first token, rows; `attention_tiles` in `src/cuda.rs`), ignored by the reference kernel |
| `blend` | `const half *h, const u32 *tok_res, const float *tok_w, half *hb, u32 T, u32 R, u32 W` | `hb[r][c] = sum over tokens t with tok_res[t] = r of tok_w[t] * h[t][c]`: every one of the `R` rows is written (overwritten, not added to), each sum in FP32 with one rounding; tokens with `tok_w = 0` (cls, eos, residues that another window supplies) contribute nothing; at most 8 tokens with a non-zero weight share a row; several tokens of one row are in different windows, so not adjacent: no data race allowed |
| `pool` | `const half *hb, const u32 *res, const float *key, half *pooled, float *att, u32 P, u32 W, u32 pool_heads` | protein `p` owns rows `res[p] .. res[p+1]` of `hb` (`res` is u32[P + 1], at least one row each); `pooled[p]` is `[mean | slot 0 | .. | slot pool_heads-1]`, each `W` wide: the mean of the rows, and `slot j = sum_i softmax_i(hb_i . key_j) hb_i`; `key` is f32[pool_heads x W]; FP32 inside; `att` is null (0) or f32[R x pool_heads]: then `att[r][j] = hb_r . key_j` (the FP32 score, before the softmax) for every row `r` |
| `sigmoid` | `const half *logits, float *scores, u32 n` | `scores[i] = 1 / (1 + exp(-logits[i]))`, f32 out |

**One extension (December 3):** the H100's `linear` (`kernels/linear_sm90.cu`, the first choice in the sm_90a set)
takes the ten arguments above and then four `CUtensorMap` by value (X, Wt, R, Y; made by the host with
`cuTensorMapEncodeTiled` at every launch), needs 217,176 bytes of dynamic shared memory, and is launched as one row of
persistent blocks, at most one per multiprocessor; its header is the contract. Every other kernel, the `linear` of
`linear_mma.cu` and the reference included, has exactly the signatures of the table.

What the host guarantees:

- **Order**: all kernels of a pass are launched on one stream in program order; a kernel starts after the previous one
  has finished.
- **Aliasing**: the only aliasing is `Y == R` in `linear` (`h = linear(..) + h`). `in`/`out` of `layernorm` and `X`/`Y`
  of `linear` are always different buffers.
- **Alignment and slack**: every pointer is 256-byte aligned. Every f16 matrix (`h`, `x`, `qkv`, `ctx`, `ff`, `hb`,
  `pooled`, the head's buffers, `w16`) is allocated at least 128 rows longer than its row count: a kernel may read and
  write those spare rows (their contents mean nothing), so an edge tile needs no special case for the row dimension.
- **`linear` shapes**: `in` and `out` are multiples of 16 in every call. The head's last layer has 8739 outputs (tiny:
  50): the host pads it to the next multiple of 16 (8752; 64) with zero weights, scale and bias, and drops the padded
  columns after the download; `logits` and `scores` are that wide on the card.
- **Calls** (W = width, F = FFN width, T tokens, P proteins, `E = (1 + pool_heads) W`, `terms16` = padded terms):

  | entry | called with |
  |---|---|
  | `embed` | `n = T` once |
  | `layernorm` | `(n = T, W, eps = ln_eps)` twice per layer and once at the end; head: `(n = P, W = E, eps = 1e-5)` |
  | `widen` | `n = out * in` before every `linear` (into `w16`) |
  | `linear` | per layer `(n = T)`: `in W, out 3W`; `in W, out W, R = h`; `in W, out F, act 1`; `in F, out W, R = h`. Head `(n = P)`: `in E, out head_hidden, act 2`; `in head_hidden, out terms16` |
  | `attention` | once per layer, all windows of the batch |
  | `blend`, `pool`, `sigmoid` | once per batch; `sigmoid` with `n = P * terms16` |

  650M: W 1280, 20 heads (hd 64), F 5120, E 6400, head_hidden 2048, terms 8739. 3B: W 2560, 40 heads (hd 64), F 10240,
  E 12800, head_hidden 2048, terms 8739. Tiny test model: W 64, 4 heads (**hd 16**), F 256, E 320, head_hidden 32,
  terms 50. T is up to a few tens of thousands per batch (whole proteins; a 35,000-residue protein is one batch).

### Source files, modules, and the launch table

- `./dev.sh ptx` compiles every `kernels/NAME.cu` twice, `nvcc -ptx -O3 -std=c++17 -arch=sm_90a -DFINCH_SM=90` and
  `-arch=sm_80 -DFINCH_SM=80`, into `kernels/ptx/NAME_sm90a.ptx` and `NAME_sm80.ptx` (checked in; `finch` embeds them).
  Shared source needs nothing; a multiply core chooses with `#if FINCH_SM == 90`. The `sm_90a` files are compiled
  with CUDA 13.0 (PTX version 9.0: NVIDIA driver 580 or later), the `sm_80` files with CUDA 12.4 (PTX 8.4: driver 550
  or later), because a driver refuses PTX newer than itself and the `sm_80` set is the one for people's RTX cards
  (`NVCC_SM90A`, `NVCC_SM80` choose other compilers).
- Each PTX file is loaded as its own CUDA module, so `kernels/reference.cu` (a plain kernel for every entry point, the
  on-card oracle) and an optimized file can both define `linear`. "The sm_90a module" of this design is the set of
  `*_sm90a.ptx` files: on compute capability 9.0 that set is tried first, else the `sm_80` set; if any file of a set
  fails to load, the other set is tried as a whole; then there is no CUDA device.
- **Launch geometry is not part of the signature.** One table in `src/cuda.rs` (`KERNELS`) has, per entry point and per
  set, one row: the source file, `block = (bx, by)` threads, dynamic shared-memory bytes, `per = (ux, uy)`, and a
  "usable when" condition on the call's sizes (otherwise that call goes to the reference kernel: the tiny model has
  hd 16). The grid is `(ceil(X / ux), ceil(Y / uy), 1)`, and 1 in a dimension whose `u` is 0, with the extents below.
  The token dimension is X because grid.y is limited to 65535. A kernel that needs another rule: say so; the row can
  hold any function of the sizes.

  | entry | X | Y | reference kernel: block, per |
  |---|---|---|---|
  | `embed` | T | W | (8, 32), (8, 32): one thread per element |
  | `layernorm` | n | W | (64, 1), (64, 0): one thread per row |
  | `widen` | n | - | (256, 1), (256, 0) |
  | `linear` | n | out | (8, 32), (8, 32): one thread per output element |
  | `attention` | T | heads | (16, 4), (16, 4): one thread per (token, head) (`attention.cu`: grid = tiles x heads, see KERNELS.md) |
  | `blend` | R | W | (64, 1), (64, 0): one thread per residue row |
  | `pool` | P | E | (1, 256), (1, 256): one thread per output element |
  | `sigmoid` | n | - | (256, 1), (256, 0) |

  In the reference kernels thread (x, y) of block (X, Y) handles row `blockIdx.x * blockDim.x + threadIdx.x` and column
  (or head) `blockIdx.y * blockDim.y + threadIdx.y`.
  The rows of the optimized kernels (`rows.cu`, `linear_mma.cu`, `attention.cu`) and their "usable when" limits are
  in `KERNELS.md`; they are what `KERNELS` holds now. Per entry point and set the table names two kernels: the second
  takes the calls whose sizes the first refuses, the reference kernel those that both refuse. `linear` in the sm_90a
  set: `linear_sm90`, then `linear_mma`; in the sm_80 set: `linear_mma`.
- `FINCH_CUDA_REF=1` (or a list of entry names) makes `finch` use the reference kernels for those entry points:
  `finch test` of both runs then compares an optimized kernel with the oracle (up to 0.8.1, `--dump` of both runs
  and `tools/compare.py` compared them tensor by tensor).
