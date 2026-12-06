//! The fast CPU kernels: the three `Kernels` operations in FP32 on all cores, from int8 weights that are never
//! expanded as a whole (a block of weights becomes f32 only while it is being multiplied).
//!
//! Layout: fast/gemm.rs is the one hot loop (C += A . B on a packed panel of B), fast/pool.rs the threads; this
//! file cuts each operation into items (blocks of output columns, (window, head) pairs, blocks of rows) that the
//! threads take one by one, and holds the vector math (exp, GELU). Everything is plain Rust written once, generic
//! over V (f32 per vector register), MR (rows per micro-kernel) and FMA, and compiled once per instruction set
//! (`instantiate!` below); `cpu::Isa` picks the copy at run time.
//!
//! Results depend on the instruction set only (FMA or not, lanes per sum): not on the number of threads, and not
//! on what else is in the batch.
use crate::cpu::Isa;
use crate::math;
use crate::ops::{Act, Kernels, Span};
use crate::timer::Timer;
use crate::weights::{Linear, Model, Norm};
use std::cell::RefCell;
use std::sync::Mutex;

mod gemm;
mod igemm;
mod pool;
use gemm::{fma, mul_panel, Micro, KC};
use igemm::{imul_panel, IMicro};

/// Output columns of a linear layer per item at most: its f32 panel (KC x COLUMNS, 256 KB) stays in the L2 cache.
const COLUMNS: usize = 256;
/// Rows, and blocks of 2V columns, per item of a linear layer at least, where possible (see `Fast::grid`).
const ROWS: usize = 512;
const NARROW: usize = 5;
/// Items per thread, so that a thread on a faster or less busy core finds more to do when it is done.
const ITEMS: usize = 4;
/// Attention scores (f32) computed, normalized and used at a time, per thread: 256 KB.
const SCORES: usize = 1 << 16;

pub struct Fast {
    isa: Isa,
    pool: pool::Pool,
    /// The int16 path's quantized input of the current linear layer: pairs of i16 per row, and each row's scale.
    xq: Mutex<(Vec<u32>, Vec<f32>)>,
}

/// (description, kernels) for `threads` threads on instruction set `isa`. The encoder's linear layers multiply 16-bit
/// integer inputs (a scale per row, from the row) by the int8 weights with 32-bit integer sums (fast/igemm.rs); the
/// head's in f32 (int8 weights widened to f32), which keeps the scores' last step exact.
pub fn kernels(threads: usize, isa: Isa) -> (String, Box<dyn Kernels>) {
    assert!(isa.available(), "CPU does not support {}", isa.name());
    let name = match isa {
        Isa::Avx512Vnni => "AVX-512+VNNI",
        Isa::Avx512 => "AVX-512",
        Isa::Avx2Vnni => "AVX2+VNNI",
        Isa::Avx2 => "AVX2",
        Isa::NeonI8mm => "NEON+I8MM",
        Isa::NeonDot => "NEON+DOT",
        Isa::Neon => "NEON",
        Isa::Scalar => "baseline",
    };
    let threads = threads.max(1);
    let fast = Fast { isa, pool: pool::Pool::new(threads), xq: Mutex::new((Vec::new(), Vec::new())) };
    (format!("CPU ({name}, {threads} thread{})", if threads == 1 { "" } else { "s" }), Box::new(fast))
}

// ---- vector math: branch-free, so that loops over it become vector code; no platform libm ----

/// e^x to about 2e-7 relative; x is clamped to -87 .. 88 (the f32 range). Constants as published (Cephes expf).
#[inline(always)]
#[allow(clippy::excessive_precision)]
fn exp<const FMA: bool>(x: f32) -> f32 {
    const ROUND: f32 = 12582912.0; // 1.5 * 2^23: adding it rounds to a whole number, which then sits in the low bits
    let x = if x < -87.0 { -87.0 } else { x };
    let x = if x > 88.0 { 88.0 } else { x };
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND; // x = n ln 2 + r, |r| <= ln 2 / 2
    let r = fma::<FMA>(n, 2.12194440e-4, fma::<FMA>(n, -0.693359375, x)); // ln 2 in two parts
    let mut p = 1.9875691500e-4; // e^r = 1 + r + r^2 p(r)
    for c in [1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1] {
        p = fma::<FMA>(p, r, c);
    }
    let two_n = f32::from_bits(shifted.to_bits().wrapping_sub(ROUND.to_bits()).wrapping_add(127) << 23);
    (fma::<FMA>(p, r * r, r) + 1.0) * two_n
}

/// GELU with the tanh approximation: x/2 (1 + tanh u) = x / (1 + e^(-2u)), u = sqrt(2/pi) (x + 0.044715 x^3).
#[inline(always)]
#[allow(clippy::excessive_precision)]
fn gelu<const FMA: bool>(x: f32) -> f32 {
    if x < -14.0 {
        return 0.0;
    }
    const A: f32 = -1.595_769_121_605_731; // -2 sqrt(2/pi)
    if x < -14.0 {
        return 0.0;
    }
    x / (1.0 + exp::<FMA>(x * fma::<FMA>(x * x, 0.044715 * A, A)))
}

/// `join` over map(x[i]): V running values side by side (one vector register), joined at the end.
#[inline(always)]
fn lanes<const V: usize>(x: &[f32], start: f32, map: impl Fn(f32) -> f32, join: impl Fn(f32, f32) -> f32) -> f32 {
    let mut acc = [start; V];
    let (chunks, rest) = x.as_chunks::<V>();
    for c in chunks {
        for l in 0..V {
            acc[l] = join(acc[l], map(c[l]));
        }
    }
    for (l, &v) in rest.iter().enumerate() {
        acc[l] = join(acc[l], map(v));
    }
    acc.iter().fold(start, |a, &b| join(a, b))
}

// ---- shared pieces ----

/// An output matrix that several threads fill, each its own part.
struct Out<'a, T = f32>(*mut T, usize, std::marker::PhantomData<&'a mut [T]>);

// SAFETY: see `part`.
unsafe impl<T: Send> Sync for Out<'_, T> {}

impl<'a, T> Out<'a, T> {
    fn new(y: &'a mut [T]) -> Out<'a, T> {
        Out(y.as_mut_ptr(), y.len(), std::marker::PhantomData)
    }
    /// SAFETY: the parts taken by different threads must not overlap.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, at: usize, n: usize) -> &mut [T] {
        assert!(at.checked_add(n).is_some_and(|end| end <= self.1));
        std::slice::from_raw_parts_mut(self.0.add(at), n)
    }
}

thread_local! {
    /// Each thread's work space (panels, sums); grows to the largest item and is reused.
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Cuts the work space into pieces of the given sizes, each starting on a cache line; contents are left-overs.
fn carve<const N: usize>(buf: &mut Vec<f32>, sizes: [usize; N]) -> [&mut [f32]; N] {
    let padded = |n: usize| n.div_ceil(16) * 16;
    let total = 16 + sizes.iter().map(|&n| padded(n)).sum::<usize>();
    if buf.len() < total {
        buf.resize(total, 0.0);
    }
    let skip = buf.as_ptr().align_offset(64).min(15);
    let mut rest = &mut buf[skip..];
    sizes.map(|n| {
        let (piece, tail) = std::mem::take(&mut rest).split_at_mut(padded(n));
        rest = tail;
        &mut piece[..n]
    })
}

// ---- linear: one item = a block of output columns for a block of rows ----

struct LinearJob<'a> {
    x: &'a [f32],
    lin: &'a Linear,
    act: Act,
    add: bool,
    y: Out<'a>,
    rows: usize,
    grid: (usize, usize), // items: blocks of rows x blocks of columns
}

/// Transposes 8 x 8 bytes held as 8 little-endian words (byte k of word i <-> byte i of word k), by swapping
/// ever larger groups of bytes between pairs of words.
#[inline(always)]
fn transpose8(r: &mut [u64; 8]) {
    for (step, mask) in [(1, 0x00FF_00FF_00FF_00FFu64), (2, 0x0000_FFFF_0000_FFFF), (4, 0x0000_0000_FFFF_FFFF)] {
        for first in (0..8).step_by(2 * step) {
            for i in first..first + step {
                let t = ((r[i] >> (8 * step)) ^ r[i + step]) & mask;
                r[i + step] ^= t;
                r[i] ^= t << (8 * step);
            }
        }
    }
}

/// The panel of weights [j0 .. j0 + n) x [p0 .. p0 + kc) as f32, in the micro-kernel's layout: blocks of nr outputs,
/// each kc rows of nr values (panel[block][p][c] = w[j0 + block * nr + c][p0 + p]); zero past the last output.
/// The weights are stored the other way round (one output after the other), so they are transposed as bytes,
/// 8 x 8 at a time in integer registers, and then converted, which is plain vector code.
#[inline(always)]
fn dequantize(lin: &Linear, j0: usize, n: usize, p0: usize, kc: usize, nr: usize, panel: &mut [f32]) {
    let mut bytes = [[0u8; 32]; KC]; // one block of the panel: [p][c]
    for (s, block) in panel.chunks_exact_mut(kc * nr).enumerate() {
        transpose_block(lin, j0 + s * nr, nr.min(n - s * nr), p0, kc, nr, &mut bytes);
        for (dst, src) in block.chunks_exact_mut(nr).zip(&bytes) {
            for c in 0..nr {
                dst[c] = src[c] as i8 as f32;
            }
        }
    }
}

/// The int16 path's panel of weights [j0 .. j0 + n) x [p0 .. p0 + kc): like `dequantize`, but as pairs of i16 in
/// 32-bit lanes (panel[block][p][c] = w[.][p0 + 2p] | w[.][p0 + 2p + 1] << 16), kc / 2 rows (rounded up: the term
/// past an odd kc is zero).
#[inline(always)]
fn widen(lin: &Linear, j0: usize, n: usize, p0: usize, kc: usize, nr: usize, panel: &mut [u32]) {
    let mut bytes = [[0u8; 32]; KC]; // one block of the panel: [p][c]
    let pairs = kc.div_ceil(2);
    for (s, block) in panel.chunks_exact_mut(pairs * nr).enumerate() {
        transpose_block(lin, j0 + s * nr, nr.min(n - s * nr), p0, kc, nr, &mut bytes);
        if kc % 2 == 1 {
            bytes[kc] = [0; 32];
        }
        for (dst, src) in block.chunks_exact_mut(nr).zip(bytes.chunks_exact(2)) {
            for c in 0..nr {
                dst[c] = (src[0][c] as i8 as i16 as u16 as u32) | ((src[1][c] as i8 as i16 as u16 as u32) << 16);
            }
        }
    }
}

/// Packs int8 weights [j0 .. j0 + n) x [p0 .. p0 + kc) for ARM64 `sdot` (G = 4, 1 u32/col) or
/// `smmla`/`usmmla` (G = 8, 2 u32/col): each block of `nr` outputs holds `kc.div_ceil(G)` groups of
/// `G` consecutive `k`-terms per output, zero-padded past `kc` and past `n`.
#[inline(always)]
fn pack_i8<const G: usize>(lin: &Linear, j0: usize, n: usize, p0: usize, kc: usize, nr: usize, panel: &mut [u32]) {
    let words = G / 4;
    let groups = kc.div_ceil(G);
    for (s, block) in panel.chunks_exact_mut(groups * nr * words).enumerate() {
        let cols = nr.min(n.saturating_sub(s * nr));
        for c in 0..cols {
            let base = (j0 + s * nr + c) * lin.n_in + p0;
            let w = &lin.w[base..base + kc];
            for (q, chunk) in w.chunks_exact(G).enumerate() {
                for u in 0..words {
                    let b = &chunk[4 * u..4 * u + 4];
                    block[(q * nr + c) * words + u] = u32::from_le_bytes([b[0] as u8, b[1] as u8, b[2] as u8, b[3] as u8]);
                }
            }
            let rem = kc % G;
            if rem > 0 {
                let mut tail = [0u8; G];
                for (k, &v) in w[kc - rem..].iter().enumerate() {
                    tail[k] = v as u8;
                }
                let q = kc / G;
                for u in 0..words {
                    let b = &tail[4 * u..4 * u + 4];
                    block[(q * nr + c) * words + u] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
        }
        if cols < nr {
            for q in 0..groups {
                block[(q * nr + cols) * words..(q * nr + nr) * words].fill(0);
            }
        }
    }
}

/// bytes[p][c] = the weight of output j0 + c for term p0 + p, for c < columns and p < kc; zero for columns .. nr.
#[inline(always)]
fn transpose_block(lin: &Linear, j0: usize, columns: usize, p0: usize, kc: usize, nr: usize, bytes: &mut [[u8; 32]; KC]) {
    assert!(nr <= 32 && nr.is_multiple_of(8));
    let weight = |c: usize, p: usize| (j0 + c) * lin.n_in + p0 + p; // index of column c's weight for term p
    for c0 in (0..nr).step_by(8) {
        for p8 in (0..kc / 8 * 8).step_by(8) {
            let mut r = [0u64; 8];
            for (c, word) in (c0..columns).zip(&mut r) {
                let w: [i8; 8] = lin.w[weight(c, p8)..weight(c, p8) + 8].try_into().unwrap();
                *word = u64::from_le_bytes(w.map(|v| v as u8));
            }
            transpose8(&mut r);
            for (row, word) in bytes[p8..p8 + 8].iter_mut().zip(r) {
                row[c0..c0 + 8].copy_from_slice(&word.to_le_bytes());
            }
        }
    }
    for p in kc / 8 * 8..kc {
        // the last terms when kc is not a multiple of 8, one by one
        bytes[p] = [0; 32];
        (0..columns).for_each(|c| bytes[p][c] = lin.w[weight(c, p)] as u8);
    }
}

/// y = act(sums * scale + bias), or y += that.
#[inline(always)]
fn finish<const FMA: bool>(sums: &[f32], scale: &[f32], bias: &[f32], act: Act, add: bool, y: &mut [f32]) {
    let n = y.len();
    let (sums, scale, bias) = (&sums[..n], &scale[..n], &bias[..n]);
    macro_rules! each {
        ($act:expr) => {
            for i in 0..n {
                let v = $act(fma::<FMA>(sums[i], scale[i], bias[i]));
                y[i] = if add { y[i] + v } else { v };
            }
        };
    }
    match act {
        Act::None => each!(|v| v),
        Act::GeluTanh => each!(gelu::<FMA>),
        Act::GeluErf => each!(|v| math::gelu_erf(v as f64) as f32),
    }
}

#[inline(always)]
fn linear_item<const V: usize, const MR: usize, const FMA: bool>(micro: Micro<MR>, job: &LinearJob, item: usize, scratch: &mut Vec<f32>) {
    let (lin, nr) = (job.lin, 2 * V);
    // this item's share of the rows (in blocks of MR) and of the outputs (in blocks of nr)
    let share = |all: usize, i: usize, of: usize| (i * all / of, (i + 1) * all / of);
    let (r0, r1) = share(job.rows.div_ceil(MR), item / job.grid.1, job.grid.0);
    let (s0, s1) = share(lin.n_out.div_ceil(nr), item % job.grid.1, job.grid.1);
    let (t0, rows) = (r0 * MR, (r1 * MR).min(job.rows) - r0 * MR);
    let (j0, slices) = (s0 * nr, s1 - s0);
    let (n, width) = ((slices * nr).min(lin.n_out - j0), slices * nr);
    let [panel, sums] = carve(scratch, [slices * KC * nr, (r1 - r0) * MR * width]);
    sums.fill(0.0);
    for p0 in (0..lin.n_in).step_by(KC) {
        let kc = KC.min(lin.n_in - p0);
        let panel = &mut panel[..slices * kc * nr];
        dequantize(lin, j0, n, p0, kc, nr, panel);
        // SAFETY: called from an `#[target_feature]` function after `isa.available()` was checked.
        unsafe { mul_panel(micro, nr, &job.x[t0 * lin.n_in + p0..], lin.n_in, rows, kc, panel, slices, sums) };
    }
    let (scale, bias) = (&lin.scale[j0..j0 + n], &lin.bias[j0..j0 + n]);
    for t in 0..rows {
        // SAFETY: these rows of columns j0 .. j0 + n belong to this item alone.
        let y = unsafe { job.y.part((t0 + t) * lin.n_out + j0, n) };
        finish::<FMA>(&sums[t * width..], scale, bias, job.act, job.add, y);
    }
}

// ---- the int16 path's linear: quantize the input (one item = a block of rows), then multiply (items as above) ----

/// The largest |value| of a 16-bit input: -32768 is never used, so the grid is symmetric.
const I16_TOP: f32 = 32767.0;

struct QuantJob<'a> {
    x: &'a [f32],
    n_in: usize,
    xq: Out<'a, u32>, // rows of n_in.div_ceil(2) pairs
    xs: Out<'a, f32>, // the rows' scales
    rows: usize,
    items: usize,
}

/// Row t of x as 16-bit integers q = round(x * 32767 / max |x|) (to nearest, ties to even; |q| <= 32767), with
/// scale max |x| / 32767 (x = q * scale); an all-zero row has scale 0, a row with a NaN or infinity scale NaN, so
/// that the layer's outputs are NaN as the FP32 path's would be.
#[inline(always)]
fn quantize_item<const V: usize>(job: &QuantJob, item: usize) {
    let (n, pairs) = (job.n_in, job.n_in.div_ceil(2));
    for t in item * job.rows / job.items..(item + 1) * job.rows / job.items {
        let x = &job.x[t * n..(t + 1) * n];
        // SAFETY: row t belongs to this item alone; a pair of i16 is a u32 (lo first, as the kernels read it).
        let (q, scale) = unsafe {
            let q = job.xq.part(t * pairs, pairs);
            (std::slice::from_raw_parts_mut(q.as_mut_ptr() as *mut i16, 2 * pairs), &mut job.xs.part(t, 1)[0])
        };
        let top = lanes::<V>(x, 0.0, |v| v.abs(), |a, b| if b > a { b } else { a });
        let finite = lanes::<V>(x, 0.0, |v| v - v, |a, b| a + b) == 0.0; // NaN for a NaN or an infinity
        let raw_inv = if top > 0.0 { I16_TOP / top } else { 0.0 };
        let inv = if raw_inv.is_finite() { raw_inv } else { 0.0 };
        *scale = if !finite { f32::NAN } else if inv == 0.0 { 0.0 } else { top / I16_TOP };
        // round to nearest, ties to even, by adding 1.5 * 2^23: the sum's last 16 bits are the level (two's
        // complement) for |level| < 2^22; plain float arithmetic, so the loop becomes vector code on every set
        const ROUND: f32 = 12582912.0;
        for (dst, &v) in q.iter_mut().zip(x) {
            let y = (v * inv).max(-I16_TOP).min(I16_TOP);
            *dst = (y + ROUND).to_bits() as u16 as i16;
        }
        if n % 2 == 1 {
            q[n] = 0;
        }
    }
}

struct ILinearJob<'a> {
    xq: &'a [u32],
    xs: &'a [f32],
    lin: &'a Linear,
    act: Act,
    add: bool,
    y: Out<'a>,
    rows: usize,
    grid: (usize, usize),
}

#[inline(always)]
fn ilinear_item<const V: usize, const MR: usize, const FMA: bool, const PACK: usize>(
    micro: IMicro<MR>, job: &ILinearJob, item: usize, scratch: &mut Vec<f32>,
) {
    let (lin, nr, stride) = (job.lin, 2 * V, job.lin.n_in.div_ceil(2));
    let share = |all: usize, i: usize, of: usize| (i * all / of, (i + 1) * all / of);
    let (r0, r1) = share(job.rows.div_ceil(MR), item / job.grid.1, job.grid.0);
    let (s0, s1) = share(lin.n_out.div_ceil(nr), item % job.grid.1, job.grid.1);
    let (t0, rows) = (r0 * MR, (r1 * MR).min(job.rows) - r0 * MR);
    let (j0, slices) = (s0 * nr, s1 - s0);
    let (n, width) = ((slices * nr).min(lin.n_out - j0), slices * nr);
    let panel_words = if PACK == 2 { igemm::PAIRS * nr } else { KC / 4 * nr };
    let [panel, sums] = carve(scratch, [slices * panel_words, (r1 - r0) * MR * width]);
    // SAFETY: u32 and f32 have the same size and alignment, and every bit pattern is valid for both.
    let panel = unsafe { std::slice::from_raw_parts_mut(panel.as_mut_ptr() as *mut u32, panel.len()) };
    sums.fill(0.0);
    for p0 in (0..lin.n_in).step_by(KC) {
        let kc = KC.min(lin.n_in - p0);
        let pairs = kc.div_ceil(2);
        let slice_words = match PACK {
            4 => kc.div_ceil(4) * nr,
            8 => kc.div_ceil(8) * 2 * nr,
            _ => pairs * nr,
        };
        let panel = &mut panel[..slices * slice_words];
        match PACK {
            4 => pack_i8::<4>(lin, j0, n, p0, kc, nr, panel),
            8 => pack_i8::<8>(lin, j0, n, p0, kc, nr, panel),
            _ => widen(lin, j0, n, p0, kc, nr, panel),
        }
        // SAFETY: called from an `#[target_feature]` function after `isa.available()` was checked.
        unsafe { imul_panel(micro, nr, &job.xq[t0 * stride + p0 / 2..], stride, rows, pairs, panel, slice_words, slices, sums) };
    }
    let (scale, bias) = (&lin.scale[j0..j0 + n], &lin.bias[j0..j0 + n]);
    for t in 0..rows {
        let row = &mut sums[t * width..t * width + n];
        let xs = job.xs[t0 + t];
        row.iter_mut().for_each(|v| *v *= xs);
        // SAFETY: these rows of columns j0 .. j0 + n belong to this item alone.
        let y = unsafe { job.y.part((t0 + t) * lin.n_out + j0, n) };
        finish::<FMA>(row, scale, bias, job.act, job.add, y);
    }
}

// ---- layer normalization: one item = a block of rows ----

struct NormJob<'a> {
    x: &'a [f32],
    norm: &'a Norm,
    eps: f32,
    y: Out<'a>,
    rows: usize,
    items: usize,
}

#[inline(always)]
fn layernorm_item<const V: usize, const FMA: bool>(job: &NormJob, item: usize) {
    let (gain, bias) = (&job.norm.gain[..], &job.norm.bias[..]);
    let n = gain.len();
    let bias = &bias[..n];
    for t in item * job.rows / job.items..(item + 1) * job.rows / job.items {
        // SAFETY: row t belongs to this item alone.
        let (x, y) = (&job.x[t * n..(t + 1) * n], unsafe { job.y.part(t * n, n) });
        let mean = lanes::<V>(x, 0.0, |v| v, |a, b| a + b) / n as f32;
        let var = lanes::<V>(x, 0.0, |v| (v - mean) * (v - mean), |a, b| a + b) / n as f32;
        let inv = 1.0 / (var + job.eps).sqrt();
        for i in 0..n {
            y[i] = fma::<FMA>((x[i] - mean) * inv, gain[i], bias[i]);
        }
    }
}

// ---- attention: one item = one head of one window ----

struct AttentionJob<'a> {
    qkv: &'a [f32],
    m: &'a Model,
    spans: &'a [Span],
    out: Out<'a>,
}

/// Two products with the micro-kernel: scores = Q . K^T (rotated queries and keys), then, after the softmax of each
/// row, out = P . V. Done for a block of query rows at a time, so the block's scores stay in the L2 cache.
#[inline(always)]
fn attention_item<const V: usize, const MR: usize, const FMA: bool>(micro: Micro<MR>, job: &AttentionJob, item: usize, scratch: &mut Vec<f32>) {
    let m = job.m;
    let (w, hd, half, nr) = (m.width, m.head_dim, m.head_dim / 2, 2 * V);
    let (span, h) = (job.spans[item / m.heads], item % m.heads);
    let n = span.len;
    let (n_slices, d_slices) = (n.div_ceil(nr), hd.div_ceil(nr));
    let (n_wide, d_wide) = (n_slices * nr, d_slices * nr);
    let block = (SCORES / n_wide / MR).max(1) * MR; // query rows at a time
    let [q, keys, values, scores, sums, inv] =
        carve(scratch, [n * hd, n_slices * hd * nr, d_slices * n * nr, block * n_wide, block * d_wide, block]);
    let token = |t: usize| &job.qkv[(span.start + t) * 3 * w..(span.start + t + 1) * 3 * w];

    // rotated queries as rows; rotated keys as the panel of K^T (key t is column t: every nr-th value of its block)
    keys[(n_slices - 1) * hd * nr..].fill(0.0);
    for t in 0..n {
        let (cos, sin) = (&m.cos[t * half..(t + 1) * half], &m.sin[t * half..(t + 1) * half]);
        let (qa, qb) = token(t)[h * hd..(h + 1) * hd].split_at(half);
        let (ka, kb) = token(t)[w + h * hd..w + (h + 1) * hd].split_at(half);
        let (q0, q1) = q[t * hd..(t + 1) * hd].split_at_mut(half);
        let key = &mut keys[(t / nr) * hd * nr + t % nr..];
        for d in 0..half {
            q0[d] = qa[d] * cos[d] - qb[d] * sin[d];
            q1[d] = qb[d] * cos[d] + qa[d] * sin[d];
            key[d * nr] = ka[d] * cos[d] - kb[d] * sin[d];
            key[(half + d) * nr] = kb[d] * cos[d] + ka[d] * sin[d];
        }
    }
    // the panel of V: per KC tokens, blocks of nr of the head's columns
    for p0 in (0..n).step_by(KC) {
        let kc = KC.min(n - p0);
        for (s, block) in values[d_slices * nr * p0..d_slices * nr * (p0 + kc)].chunks_exact_mut(kc * nr).enumerate() {
            let cols = nr.min(hd - s * nr);
            for (p, dst) in block.chunks_exact_mut(nr).enumerate() {
                dst[..cols].copy_from_slice(&token(p0 + p)[2 * w + h * hd + s * nr..2 * w + h * hd + s * nr + cols]);
                dst[cols..].fill(0.0);
            }
        }
    }
    for r0 in (0..n).step_by(block) {
        let rn = block.min(n - r0);
        let padded = rn.div_ceil(MR) * MR;
        let scores = &mut scores[..padded * n_wide];
        scores.fill(0.0);
        // SAFETY: called from an `#[target_feature]` function after `isa.available()` was checked.
        unsafe { mul_panel(micro, nr, &q[r0 * hd..], hd, rn, hd, keys, n_slices, scores) };
        for i in 0..rn {
            let s = &mut scores[i * n_wide..i * n_wide + n];
            let top = lanes::<V>(s, f32::NEG_INFINITY, |v| v, |a, b| if b > a { b } else { a });
            for v in s.iter_mut() {
                *v = exp::<FMA>(*v - top);
            }
            inv[i] = 1.0 / lanes::<V>(s, 0.0, |v| v, |a, b| a + b);
        }
        let sums = &mut sums[..padded * d_wide];
        sums.fill(0.0);
        for p0 in (0..n).step_by(KC) {
            let kc = KC.min(n - p0);
            // SAFETY: called from an `#[target_feature]` function after `isa.available()` was checked.
            unsafe { mul_panel(micro, nr, &scores[p0..], n_wide, rn, kc, &values[d_slices * nr * p0..], d_slices, sums) };
        }
        for i in 0..rn {
            // SAFETY: this head's columns of this window's rows belong to this item alone.
            let out = unsafe { job.out.part((span.start + r0 + i) * w + h * hd, hd) };
            for d in 0..hd {
                out[d] = sums[i * d_wide + d] * inv[i];
            }
        }
    }
}

// ---- one copy of the items per instruction set ----

macro_rules! instantiate {
    ($isa:ident: $micro:ident, $imicro:ident, V = $v:literal, MR = $mr:literal, FMA = $fma:literal, PACK = $pack:literal $(, $features:literal)?) => {
        mod $isa {
            use super::*;
            pub const V: usize = $v;
            $(#[target_feature(enable = $features)])?
            pub unsafe fn linear(job: &LinearJob, item: usize, scratch: &mut Vec<f32>) {
                linear_item::<$v, $mr, $fma>(gemm::$micro, job, item, scratch)
            }
            $(#[target_feature(enable = $features)])?
            pub unsafe fn ilinear(job: &ILinearJob, item: usize, scratch: &mut Vec<f32>) {
                ilinear_item::<$v, $mr, $fma, $pack>(igemm::$imicro, job, item, scratch)
            }
            $(#[target_feature(enable = $features)])?
            pub unsafe fn quantize(job: &QuantJob, item: usize, _scratch: &mut Vec<f32>) {
                quantize_item::<$v>(job, item)
            }
            /// GFLOP/s of the micro-kernel alone on one thread, with A and B in the L1 cache.
            pub unsafe fn microbench(int16: bool) -> f64 {
                let a = [[0x0003_0001u32; igemm::PAIRS]; $mr];
                let b = vec![0x0001_0002u32; igemm::PAIRS * 2 * $v];
                let (af, bf) = ([[0.5f32; KC]; $mr], vec![0.25f32; KC * 2 * $v]);
                let mut c = vec![0f32; $mr * 2 * $v];
                let calls = 20_000;
                let (start, mut best) = (std::time::Instant::now(), f64::INFINITY);
                while start.elapsed().as_secs_f64() < 0.5 {
                    let t = std::time::Instant::now();
                    for _ in 0..calls {
                        if int16 {
                            igemm::$imicro(std::hint::black_box(&a), &b, &mut c, 2 * $v, igemm::PAIRS);
                        } else {
                            gemm::$micro(std::hint::black_box(&af), &bf, &mut c, 2 * $v);
                        }
                    }
                    best = best.min(t.elapsed().as_secs_f64());
                }
                std::hint::black_box(&c);
                2.0 * (calls * $mr * 2 * $v * KC) as f64 / best / 1e9
            }
            $(#[target_feature(enable = $features)])?
            pub unsafe fn layernorm(job: &NormJob, item: usize, _scratch: &mut Vec<f32>) {
                layernorm_item::<$v, $fma>(job, item)
            }
            $(#[target_feature(enable = $features)])?
            pub unsafe fn attention(job: &AttentionJob, item: usize, scratch: &mut Vec<f32>) {
                attention_item::<$v, $mr, $fma>(gemm::$micro, job, item, scratch)
            }
        }
    };
}

// V: f32 per vector register; MR: rows per micro-kernel (fast/gemm.rs has the same numbers)
// (the VNNI sets differ only in the integer micro-kernel)
instantiate!(scalar: micro_scalar, imicro_scalar, V = 4, MR = 6, FMA = false, PACK = 2); // the build's baseline (x86-64: SSE2)
#[cfg(target_arch = "aarch64")]
instantiate!(neon: micro_neon, imicro_neon, V = 4, MR = 8, FMA = true, PACK = 2, "neon");
#[cfg(target_arch = "aarch64")]
instantiate!(neondot: micro_neon, imicro_neon_dot, V = 4, MR = 8, FMA = true, PACK = 4, "neon,dotprod");
#[cfg(target_arch = "aarch64")]
instantiate!(neoni8mm: micro_neon, imicro_neon_i8mm, V = 4, MR = 8, FMA = true, PACK = 8, "neon,i8mm");
#[cfg(target_arch = "x86_64")]
instantiate!(avx2: micro_avx2, imicro_avx2, V = 8, MR = 6, FMA = true, PACK = 2, "avx2,fma");
#[cfg(target_arch = "x86_64")]
instantiate!(avx2vnni: micro_avx2, imicro_avx2vnni, V = 8, MR = 6, FMA = true, PACK = 2, "avx2,fma,avxvnni");
#[cfg(target_arch = "x86_64")]
instantiate!(avx512: micro_avx512, imicro_avx512, V = 16, MR = 12, FMA = true, PACK = 2, "avx512f,avx512bw,avx512vl");
#[cfg(target_arch = "x86_64")]
instantiate!(avx512vnni: micro_avx512, imicro_avx512vnni, V = 16, MR = 12, FMA = true, PACK = 2, "avx512f,avx512bw,avx512vl,avx512vnni");

macro_rules! on_isa {
    ($isa:expr, $($item:tt)*) => {
        match $isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512Vnni => avx512vnni::$($item)*,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => avx512::$($item)*,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2Vnni => avx2vnni::$($item)*,
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => avx2::$($item)*,
            #[cfg(target_arch = "aarch64")]
            Isa::NeonI8mm => neoni8mm::$($item)*,
            #[cfg(target_arch = "aarch64")]
            Isa::NeonDot => neondot::$($item)*,
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => neon::$($item)*,
            _ => scalar::$($item)*,
        }
    };
}

impl Fast {
    /// Runs items 0 .. n of `f` on the threads, each with its thread's work space.
    fn run(&self, n: usize, f: &(dyn Fn(usize, &mut Vec<f32>) + Sync)) {
        self.pool.run(n, &|i| SCRATCH.with(|s| f(i, &mut s.borrow_mut())));
    }
    /// The number of items for `units` units of work with at most `most` units each: a multiple of the number of
    /// threads (equal shares when the cores are equal), `per_thread` each or more.
    fn items(&self, units: usize, most: usize, per_thread: usize) -> usize {
        let threads = self.pool.threads();
        let per_thread = if threads > 1 { per_thread } else { 1 };
        (threads * per_thread.max(units.div_ceil(most * threads))).min(units).max(1)
    }
    /// Items of a linear layer over `slices` blocks of columns: (blocks of rows, blocks of columns).
    /// Every item reads its rows of the input once per pass, so narrow items mean more memory traffic: columns are
    /// cut down to NARROW slices; below that only when threads would have nothing to do. Every item also converts
    /// its weights, which is cheap only next to the arithmetic of ROWS rows: rows are cut down to that.
    fn grid(&self, rows: usize, slices: usize, most: usize) -> (usize, usize) {
        let threads = self.pool.threads();
        let (wide, most_rows) = (slices.div_ceil(most), (rows / ROWS).max(1));
        let room = most_rows * (slices / NARROW).max(1); // items of ROWS x NARROW or more
        let per_thread = if threads > 1 { (room / threads).clamp(1, ITEMS) } else { 1 };
        let want = (threads * per_thread).max(wide);
        let by_rows = want.div_ceil(wide).min(most_rows);
        let mut by_columns = want.div_ceil(by_rows).max(wide).min(slices);
        while (by_rows * by_columns) % threads != 0 && by_columns < slices {
            by_columns += 1;
        }
        (by_rows, by_columns)
    }
}

// SAFETY of the `unsafe` calls below: `cpu::Isa::select` only hands out instruction sets that this CPU has.
impl Fast {
    fn linear_with(&self, int16: bool, x: &[f32], lin: &Linear, act: Act, add: bool, y: &mut [f32]) {
        let _t = Timer::start("cpu.linear");
        let rows = x.len() / lin.n_in;
        assert!(x.len() == rows * lin.n_in && y.len() == rows * lin.n_out);
        let nr = 2 * on_isa!(self.isa, V);
        let grid = self.grid(rows, lin.n_out.div_ceil(nr), COLUMNS / nr);
        if !int16 {
            let job = LinearJob { x, lin, act, add, y: Out::new(y), rows, grid };
            return self.run(grid.0 * grid.1, &|i, scratch| unsafe { on_isa!(self.isa, linear(&job, i, scratch)) });
        }
        let mut buffers = self.xq.lock().unwrap_or_else(|e| e.into_inner());
        let (xq, xs) = &mut *buffers;
        let pairs = lin.n_in.div_ceil(2);
        if xq.len() < rows * pairs {
            xq.resize(rows * pairs, 0);
        }
        if xs.len() < rows {
            xs.resize(rows, 0.0);
        }
        {
            let _t = Timer::start("cpu.quantize");
            let items = self.items(rows.div_ceil(64), 1, ITEMS);
            let job = QuantJob { x, n_in: lin.n_in, xq: Out::new(&mut xq[..rows * pairs]), xs: Out::new(&mut xs[..rows]), rows, items };
            self.run(items, &|i, scratch| unsafe { on_isa!(self.isa, quantize(&job, i, scratch)) });
        }
        let job = ILinearJob { xq: &xq[..rows * pairs], xs: &xs[..rows], lin, act, add, y: Out::new(y), rows, grid };
        self.run(grid.0 * grid.1, &|i, scratch| unsafe { on_isa!(self.isa, ilinear(&job, i, scratch)) });
    }
}

impl Kernels for Fast {
    fn linear(&self, x: &[f32], lin: &Linear, act: Act, add: bool, y: &mut [f32]) {
        self.linear_with(true, x, lin, act, add, y)
    }

    fn linear_head(&self, x: &[f32], lin: &Linear, act: Act, y: &mut [f32]) {
        self.linear_with(false, x, lin, act, false, y)
    }

    fn layernorm(&self, x: &[f32], norm: &Norm, eps: f32, y: &mut [f32]) {
        let _t = Timer::start("cpu.layernorm");
        let rows = x.len() / norm.gain.len();
        assert!(x.len() == rows * norm.gain.len() && y.len() == x.len() && norm.bias.len() == norm.gain.len());
        let items = self.items(rows.div_ceil(64), 1, ITEMS); // 64 rows or more each: less is not worth a thread
        let job = NormJob { x, norm, eps, y: Out::new(y), rows, items };
        self.run(items, &|i, scratch| unsafe { on_isa!(self.isa, layernorm(&job, i, scratch)) });
    }

    fn attention(&self, qkv: &[f32], m: &Model, spans: &[Span], out: &mut [f32]) {
        let _t = Timer::start("cpu.attention");
        assert!(m.width > 0 && m.head_dim > 0 && m.heads.checked_mul(m.head_dim) == Some(m.width));
        let stride = 3 * m.width;
        let rows = qkv.len() / stride;
        assert!(qkv.len() == rows * stride && out.len() == rows * m.width && m.head_dim <= KC && m.head_dim.is_multiple_of(2));
        assert!(spans.iter().all(|s| s.len >= 1 && s.len <= 1024 && s.start.checked_add(s.len).is_some_and(|e| e <= rows)));
        if spans.len() > 1 {
            let mut ordered: Vec<(usize, usize)> = spans.iter().map(|s| (s.start, s.start + s.len)).collect();
            ordered.sort_unstable();
            assert!(ordered.windows(2).all(|w| w[0].1 <= w[1].0), "attention spans must not overlap");
        }
        let job = AttentionJob { qkv, m, spans, out: Out::new(out) };
        self.run(spans.len() * m.heads, &|i, scratch| unsafe { on_isa!(self.isa, attention(&job, i, scratch)) });
    }
}

/// `finch abench`: the speed of attention (10 windows of 412 tokens, as in a batch of typical proteins) and of
/// layer normalization on the model's shapes (random inputs; the best of the runs within a second).
pub fn abench(m: &Model, k: &dyn Kernels) {
    let mut seed = 7u64;
    let mut random = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let (n, windows, w) = (412, 10, m.width);
    let spans: Vec<Span> = (0..windows).map(|i| Span { start: i * n, len: n }).collect();
    let qkv: Vec<f32> = (0..windows * n * 3 * w).map(|_| 4.0 * random()).collect();
    let mut out = vec![0f32; windows * n * w];
    let best = |f: &mut dyn FnMut()| {
        let (start, mut best, mut runs) = (std::time::Instant::now(), f64::INFINITY, 0);
        while runs < 3 || start.elapsed().as_secs_f64() < 1.0 {
            let t = std::time::Instant::now();
            f();
            best = best.min(t.elapsed().as_secs_f64());
            runs += 1;
        }
        best
    };
    let t = best(&mut || k.attention(&qkv, m, &spans, &mut out));
    println!("attention {windows} x {n} tokens, width {w}, {} heads: {:7.1} GFLOP/s, {:8.3} ms", m.heads, 4.0 * (windows * n * n * w) as f64 / t / 1e9, t * 1e3);
    let x = &qkv[..windows * n * w];
    let t = best(&mut || k.layernorm(x, &m.layers[0].ln1, m.eps, &mut out));
    println!("layernorm {} x {w}: {:8.3} ms, {:6.1} GB/s", windows * n, t * 1e3, 8.0 * x.len() as f64 / t / 1e9);
}

/// `finch kbench`: the speed of the linear kernel on the models' layer shapes (random weights; one protein of 400
/// residues and a full batch; the best of the runs within a second).
pub fn kbench(threads: usize, isa: Isa) {
    assert!(isa.available(), "instruction set {isa:?} is not supported on this CPU");
    let (name, k) = kernels(threads, isa);
    println!("{name}");
    // SAFETY: `isa` came from `Isa::select`, which only hands out instruction sets that this CPU has.
    for (what, int16) in [("int16 (the encoder)", true), ("f32 (the head)", false)] {
        println!("micro-kernel alone, {what}, 1 thread, data in L1: {:7.1} GFLOP/s", unsafe { on_isa!(isa, microbench(int16)) });
    }
    let mut seed = 1u64;
    let mut random = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    for rows in [402, 4096] {
        for (n_in, n_out, act) in [(1280, 3840, Act::None), (1280, 5120, Act::GeluTanh), (5120, 1280, Act::None), (2560, 10240, Act::None)] {
            let w = (0..n_out * n_in).map(|_| (random() * 254.0) as i8).collect();
            let lin = Linear { n_out, n_in, w, scale: vec![1e-3; n_out], bias: vec![0.0; n_out] };
            let x: Vec<f32> = (0..rows * n_in).map(|_| random()).collect();
            let mut y = vec![0f32; rows * n_out];
            let (start, mut best, mut runs) = (std::time::Instant::now(), f64::INFINITY, 0);
            while runs < 3 || start.elapsed().as_secs_f64() < 1.0 {
                let t = std::time::Instant::now();
                k.linear(&x, &lin, act, false, &mut y);
                best = best.min(t.elapsed().as_secs_f64());
                runs += 1;
            }
            let gelu = if act == Act::GeluTanh { " + GELU" } else { "" };
            println!("linear rows {rows:5} {n_in:5} -> {n_out:5}: {:7.1} GFLOP/s, {:8.3} ms{gelu}", 2.0 * (rows * n_in * n_out) as f64 / best / 1e9, best * 1e3);
        }
    }
}

#[cfg(test)]
mod tests;
