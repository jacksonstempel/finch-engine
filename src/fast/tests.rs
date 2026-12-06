//! Every operation of every instruction set this machine has, against `ops::Reference` on random inputs.
use super::*;
use crate::ops::Reference;

struct Random(u64);

impl Random {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0 // -1 .. 1
    }
    fn vec(&mut self, n: usize, size: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * size).collect()
    }
    /// Random int8 weights; the first rows are all 127, all -127 and alternating extremes.
    fn linear(&mut self, n_in: usize, n_out: usize) -> Linear {
        let mut w: Vec<i8> = (0..n_out * n_in).map(|_| (self.unit() * 127.0).round() as i8).collect();
        for (o, row) in w.chunks_exact_mut(n_in).enumerate().take(3) {
            row.iter_mut().enumerate().for_each(|(k, v)| *v = [127, -127, if k % 2 == 0 { 127 } else { -127 }][o]);
        }
        Linear { n_out, n_in, w: w.into(), scale: self.vec(n_out, 0.02), bias: self.vec(n_out, 1.0) }
    }
}

/// The kernels with every linear layer in f32, as the head runs (`linear_head`), so that `linear` is tested against
/// the reference on the f32 path too (with `add` and every activation).
struct F32(Fast);

impl Kernels for F32 {
    fn linear(&self, x: &[f32], lin: &Linear, act: Act, add: bool, y: &mut [f32]) {
        self.0.linear_with(false, x, lin, act, add, y)
    }
    fn layernorm(&self, x: &[f32], norm: &Norm, eps: f32, y: &mut [f32]) {
        self.0.layernorm(x, norm, eps, y)
    }
    fn attention(&self, qkv: &[f32], m: &Model, spans: &[Span], out: &mut [f32]) {
        self.0.attention(qkv, m, spans, out)
    }
}

fn f32_kernels(threads: usize, isa: Isa) -> (String, Box<dyn Kernels>) {
    let fast = Fast { isa, pool: pool::Pool::new(threads), xq: Mutex::new((Vec::new(), Vec::new())) };
    (format!("{isa:?} f32, {threads} threads"), Box::new(F32(fast)))
}

/// The kernels to test: every instruction set of this machine, with one thread and with several.
fn variants() -> Vec<(String, Box<dyn Kernels>)> {
    isas().flat_map(|isa| [1, 5].map(|threads| f32_kernels(threads, isa))).collect()
}

/// Every instruction set of this machine.
fn isas() -> impl Iterator<Item = Isa> {
    Isa::ALL.into_iter().filter(|isa| isa.available())
}

/// Largest difference, relative to `size` (the magnitude of the values that went into the result).
fn difference(got: &[f32], want: &[f32], size: f32) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).map(|(g, w)| (g - w).abs()).fold(0.0, |a, b| if b.is_nan() { f32::INFINITY } else { a.max(b) }) / size
}

fn largest(x: &[f32]) -> f32 {
    x.iter().fold(1e-30, |a, b| a.max(b.abs()))
}

#[test]
fn exp_and_gelu_are_accurate() {
    for i in -100_000..=100_000 {
        let x = i as f32 * 1e-3;
        for (e, g) in [(exp::<true>(x), gelu::<true>(x)), (exp::<false>(x), gelu::<false>(x))] {
            let want = (x as f64).exp();
            assert!(x.abs() > 87.0 || (e as f64 - want).abs() <= 3e-7 * want, "exp({x}) = {e}, not {want}");
            let want = math::gelu_tanh(x as f64);
            assert!((g as f64 - want).abs() <= 1e-6 + 2e-7 * want.abs(), "gelu({x}) = {g}, not {want}");
        }
    }
    assert_eq!(exp::<false>(-1000.0), exp::<false>(-87.0));
    assert!(exp::<false>(1000.0).is_finite() && gelu::<false>(-1e30).abs() < 1e-6 && gelu::<false>(1e30) == 1e30);
}

#[test]
fn linear_matches_reference() {
    let mut r = Random(1);
    let variants = variants();
    let sizes = [1, 7, 63, 65, 320, 1280];
    for rows in [1, 2, 3, 17, 130, 1100] {
        for (a, &n_in) in sizes.iter().enumerate() {
            for (b, &n_out) in sizes.iter().enumerate() {
                if rows >= 130 && n_in * n_out > 65 * 320 {
                    continue; // rows >= 130 tests multi-row-block work-stealing; small/medium layers cover that without huge scalar refs
                }
                let lin = r.linear(n_in, n_out);
                let x = r.vec(rows * n_in, 2.0);
                let y0 = r.vec(rows * n_out, 50.0);
                // every activation and both `add` on the small cases; one combination each on the large ones
                let all = [(Act::None, false), (Act::None, true), (Act::GeluTanh, false), (Act::GeluTanh, true), (Act::GeluErf, false), (Act::GeluErf, true)];
                let some = [all[(rows + a + b) % 6]];
                let mut plain = vec![0f32; rows * n_out]; // the size of the sums: the yardstick for the differences
                Reference.linear(&x, &lin, Act::None, false, &mut plain);
                for &(act, add) in if rows * n_in * n_out <= 17 * 65 * 320 { &all[..] } else { &some[..] } {
                    let mut want = y0.clone();
                    Reference.linear(&x, &lin, act, add, &mut want);
                    for (name, k) in &variants {
                        let mut got = y0.clone();
                        k.linear(&x, &lin, act, add, &mut got);
                        let d = difference(&got, &want, largest(&plain) + if add { largest(&y0) } else { 0.0 });
                        assert!(d <= 1e-5, "{name}: linear rows {rows} {n_in} -> {n_out} {act:?} add {add}: {d:e}");
                    }
                }
            }
        }
    }
}

#[test]
fn layernorm_matches_reference() {
    let mut r = Random(2);
    let variants = variants();
    for rows in [1, 2, 3, 17, 130] {
        for n in [1, 7, 63, 65, 320, 1280, 6400] {
            let norm = Norm { gain: r.vec(n, 2.0), bias: r.vec(n, 1.0) };
            let x: Vec<f32> = r.vec(rows * n, 3.0).iter().map(|v| v + 5.0).collect();
            let mut want = vec![0f32; rows * n];
            Reference.layernorm(&x, &norm, 1e-5, &mut want);
            for (name, k) in &variants {
                let mut got = vec![0f32; rows * n];
                k.layernorm(&x, &norm, 1e-5, &mut got);
                let d = difference(&got, &want, largest(&want));
                assert!(d <= 1e-5, "{name}: layernorm rows {rows} n {n}: {d:e}");
            }
        }
    }
}

/// The tiny model with another width and number of heads (attention only reads these and the rotary tables).
fn model(width: usize, heads: usize) -> Model {
    let mut m = Model::load(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/tiny/finch-tiny.safetensors"))).unwrap();
    let half = width / heads / 2;
    let angle = |i: usize| (i / half) as f64 * 10000f64.powf(-((i % half) as f64) / half as f64);
    (m.width, m.heads, m.head_dim) = (width, heads, 2 * half);
    m.cos = (0..1024 * half).map(|i| angle(i).cos() as f32).collect();
    m.sin = (0..1024 * half).map(|i| angle(i).sin() as f32).collect();
    m
}

fn spans(lengths: &[usize]) -> Vec<Span> {
    let mut start = 0;
    lengths.iter().map(|&len| {
        start += len;
        Span { start: start - len, len }
    }).collect()
}

#[test]
fn attention_matches_reference() {
    let mut r = Random(3);
    let variants = variants();
    for (width, heads) in [(64, 4), (128, 2), (48, 2), (60, 6)] {
        let m = model(width, heads);
        let spans = spans(&[3, 1024, 1, 17, 130, 2, 400, 33]);
        let tokens: usize = spans.iter().map(|s| s.len).sum();
        let qkv = r.vec(tokens * 3 * width, 1.5); // scores of a few units: sharp but not one-hot attention
        let mut want = vec![0f32; tokens * width];
        Reference.attention(&qkv, &m, &spans, &mut want);
        for (name, k) in &variants {
            let mut got = vec![0f32; tokens * width];
            k.attention(&qkv, &m, &spans, &mut got);
            let d = difference(&got, &want, largest(&want));
            assert!(d <= 1e-5, "{name}: attention width {width} heads {heads}: {d:e}");
        }
    }
}

/// A window's results are bit-identical alone, inside a batch, and with any number of threads.
#[test]
fn results_do_not_depend_on_batch_or_threads() {
    let mut r = Random(4);
    let m = model(128, 2);
    let (lin, norm) = (r.linear(128, 384), Norm { gain: r.vec(128, 2.0), bias: r.vec(128, 1.0) });
    let lengths = [5, 300, 1, 77];
    let (all, tokens) = (spans(&lengths), lengths.iter().sum::<usize>());
    let x = r.vec(tokens * 128, 1.0);
    let run = |k: &dyn Kernels, x: &[f32], spans: &[Span]| {
        let rows = x.len() / 128;
        let (mut h, mut qkv, mut out) = (vec![0f32; rows * 128], vec![0f32; rows * 384], vec![0f32; rows * 128]);
        k.layernorm(x, &norm, 1e-5, &mut h);
        k.linear(&h, &lin, Act::GeluTanh, false, &mut qkv);
        k.attention(&qkv, &m, spans, &mut out);
        out
    };
    let make = |f32: bool, threads: usize, isa: Isa| if f32 { f32_kernels(threads, isa).1 } else { kernels(threads, isa).1 };
    for (isa, f32) in isas().flat_map(|isa| [(isa, true), (isa, false)]) {
        let batch = run(make(f32, 1, isa).as_ref(), &x, &all);
        for threads in [2, 7, 32] {
            assert!(batch == run(make(f32, threads, isa).as_ref(), &x, &all), "{isa:?} f32 {f32}: {threads} threads differ from 1");
        }
        for s in &all {
            let alone = run(make(f32, 3, isa).as_ref(), &x[s.start * 128..(s.start + s.len) * 128], &[Span { start: 0, len: s.len }]);
            assert!(alone == batch[s.start * 128..(s.start + s.len) * 128], "{isa:?} f32 {f32}: window of {} differs alone", s.len);
        }
    }
}

/// The int16 path's input as `quantize_item` makes it: (levels, the row's scale).
fn levels(row: &[f32]) -> (Vec<i64>, f32) {
    let top = row.iter().fold(0f32, |a, &v| if v.abs() > a { v.abs() } else { a });
    let finite = row.iter().all(|v| v.is_finite());
    let inv = if top > 0.0 { 32767.0 / top } else { 0.0 };
    let q = row.iter().map(|&v| (v * inv).round_ties_even().clamp(-32767.0, 32767.0) as i64).collect();
    (q, if finite { top / 32767.0 } else { f32::NAN })
}

/// What the int16 path must compute, bit for bit, without an activation: exact integer sums over each block of KC
/// terms, each converted to f32 and added in order, times the row's scale, then * scale + bias (fused with FMA).
fn int16_exact(x: &[f32], lin: &Linear, fused: bool, add: bool, y: &mut [f32]) {
    let n = lin.n_in;
    for (t, row) in x.chunks_exact(n).enumerate() {
        let (q, xs) = levels(row);
        for o in 0..lin.n_out {
            let w = &lin.w[o * n..(o + 1) * n];
            let mut sum = 0f32;
            for p0 in (0..n).step_by(KC) {
                let block: i64 = (p0..n.min(p0 + KC)).map(|k| q[k] * w[k] as i64).sum();
                assert!(block.abs() < 1 << 31);
                sum += block as f32;
            }
            let v = sum * xs;
            let v = if fused { v.mul_add(lin.scale[o], lin.bias[o]) } else { v * lin.scale[o] + lin.bias[o] };
            let dst = &mut y[t * lin.n_out + o];
            *dst = if add { *dst + v } else { v };
        }
    }
}

fn int16_variants() -> Vec<(Isa, String, Box<dyn Kernels>)> {
    isas().flat_map(|isa| [1, 5].map(|threads| { let (name, k) = kernels(threads, isa); (isa, name, k) })).collect()
}

/// The int16 kernels against exact integer arithmetic (bit for bit) on random rows and on the worst cases for
/// overflow: weights of +-127 and -128 against rows at the largest level, alternating signs; odd sizes, several
/// blocks of KC terms; and against the reference on the dequantized input for every activation.
#[test]
fn int16_linear_is_exact() {
    let mut r = Random(5);
    let variants = int16_variants();
    let sizes = [1, 2, 7, 63, 65, 255, 256, 257, 320, 1280, 2600];
    for rows in [1, 2, 3, 13, 130, 1100] {
        for (a, &n_in) in sizes.iter().enumerate() {
            for (b, &n_out) in [1usize, 7, 33, 65, 320].iter().enumerate() {
                if rows >= 130 && (n_in * n_out > 257 * 65 || (rows == 1100 && n_out < 33)) {
                    continue; // rows >= 130 tests multi-row-block work-stealing; large n_in/n_out already covered at rows <= 13
                }
                let mut lin = r.linear(n_in, n_out);
                if n_out >= 7 {
                    // the most negative int8 as well (outside the file format's -127..127, but an i8 can hold it)
                    lin.w[3 * n_in..4 * n_in].fill(-128);
                    lin.w[4 * n_in..5 * n_in].iter_mut().enumerate().for_each(|(k, v)| *v = if k % 2 == 0 { -128 } else { 127 });
                }
                let mut x = r.vec(rows * n_in, [1e-3, 1.0, 300.0][(rows + a) % 3]);
                // adversarial rows: all at the top level with one sign, alternating, and (row 2) one large outlier
                for (t, row) in x.chunks_exact_mut(n_in).enumerate().take(3) {
                    match t {
                        0 => row.fill(-7.5),
                        1 => row.iter_mut().enumerate().for_each(|(k, v)| *v = if k % 2 == 0 { 3.0 } else { -3.0 }),
                        _ => row[n_in / 2] = 1e4,
                    }
                }
                let y0 = r.vec(rows * n_out, 5.0);
                // Compute scalar exact reference once per (add, fused) instead of repeating for every (isa, threads) variant.
                for add in [false, true] {
                    let mut want_unfused = y0.clone();
                    let mut want_fused = y0.clone();
                    int16_exact(&x, &lin, false, add, &mut want_unfused);
                    int16_exact(&x, &lin, true, add, &mut want_fused);
                    for (isa, name, k) in &variants {
                        let want = if *isa != Isa::Scalar { &want_fused } else { &want_unfused };
                        let mut got = y0.clone();
                        k.linear(&x, &lin, Act::None, add, &mut got);
                        let bad = got.iter().zip(want).position(|(g, w)| g.to_bits() != w.to_bits());
                        assert!(bad.is_none(), "{name}: rows {rows} {n_in} -> {n_out} add {add}: at {bad:?} {} != {}",
                                got[bad.unwrap()], want[bad.unwrap()]);
                    }
                }
                // Activations against the reference on the dequantized input: both on small/medium shapes, alternating on huge ones.
                let deq: Vec<f32> = x.chunks_exact(n_in).flat_map(|row| { let (q, s) = levels(row); q.into_iter().map(move |v| v as f32 * s) }).collect();
                let mut plain = vec![0f32; rows * n_out];
                Reference.linear(&deq, &lin, Act::None, false, &mut plain);
                let both = [Act::GeluTanh, Act::GeluErf];
                let one = [both[(rows + a + b) % 2]];
                for &act in if rows * n_in * n_out <= 13 * 320 * 65 { &both[..] } else { &one[..] } {
                    let mut want = y0.clone();
                    Reference.linear(&deq, &lin, act, true, &mut want);
                    for (_, name, k) in &variants {
                        let mut got = y0.clone();
                        k.linear(&x, &lin, act, true, &mut got);
                        let d = difference(&got, &want, largest(&plain) + largest(&y0));
                        assert!(d <= 1e-5, "{name}: rows {rows} {n_in} -> {n_out} {act:?}: {d:e}");
                    }
                }
            }
        }
    }
}

/// Rows of zeros give the bias; a row with a NaN or an infinity gives NaN (as on the FP32 path), and leaves the
/// other rows alone.
#[test]
fn int16_linear_special_rows() {
    let mut r = Random(6);
    let lin = r.linear(300, 40);
    let mut x = r.vec(4 * 300, 1.0);
    x[..300].fill(0.0);
    x[300 + 17] = f32::NAN;
    x[600 + 5] = f32::INFINITY;
    for (_, name, k) in int16_variants() {
        let mut y = vec![0f32; 4 * 40];
        k.linear(&x, &lin, Act::None, false, &mut y);
        assert!(y[..40] == lin.bias[..], "{name}: zero row");
        assert!(y[40..120].iter().all(|v| v.is_nan()), "{name}: NaN / infinity rows");
        assert!(y[120..].iter().all(|v| v.is_finite()), "{name}: the normal row");
    }
}

#[test]
fn int16_quantize_tiny_row_and_gelu_extreme_negatives() {
    // Tiny/subnormal row where I16_TOP / top overflows to +inf must not quantize zeros to -32767.
    let mut r = Random(7);
    let lin = r.linear(64, 32);
    let mut x = vec![0.0f32; 64];
    x[3] = 1e-38;
    for (_, name, k) in int16_variants() {
        let mut y = vec![0f32; 32];
        k.linear(&x, &lin, Act::None, false, &mut y);
        for (o, (&g, &b)) in y.iter().zip(&lin.bias).enumerate() {
            assert!((g - b).abs() < 1e-6, "{name}: output {o}: {g} vs bias {b}");
        }
    }
    // gelu on large negative inputs must return 0.0, not diverge to -inf or -2.
    for x in [-15.0f32, -1e10, -1e35, -f32::MAX, f32::NEG_INFINITY] {
        assert_eq!(gelu::<false>(x), 0.0, "gelu<false>({x})");
        assert_eq!(gelu::<true>(x), 0.0, "gelu<true>({x})");
    }
}

#[test]
#[should_panic(expected = "attention spans must not overlap")]
fn attention_rejects_overlapping_spans() {
    let m = model(64, 2);
    let (_, k) = kernels(2, Isa::Scalar);
    let qkv = vec![0.0f32; 10 * 3 * 64];
    let mut out = vec![0.0f32; 10 * 64];
    k.attention(&qkv, &m, &[Span { start: 0, len: 6 }, Span { start: 4, len: 6 }], &mut out);
}

/// Verifies `imicro_neon`, `imicro_neon_dot`, and `imicro_neon_i8mm` directly over all 65,536 `i16` values
/// (including `-32768`, which `quantize_item` clamps out) and every `kc` tail mod 8 (`1..=16` and `255..=256`).
#[cfg(target_arch = "aarch64")]
#[test]
fn arm64_imicro_all_i16_and_tails() {
    let mut r = Random(99);
    // Test every kc tail modulo 8 plus KC extremes (255, 256) and all 65,536 i16 values across 256-term chunks.
    let mut cases: Vec<(usize, Vec<i16>, Vec<i8>)> = Vec::new();
    for kc in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 255, 256] {
        let mut a = vec![0i16; 8 * kc];
        for (idx, v) in a.iter_mut().enumerate() {
            *v = match idx % 7 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => -1,
                3 => 0,
                4 => 1,
                5 => -256,
                _ => (r.unit() * 32768.0).clamp(-32768.0, 32767.0) as i16,
            };
        }
        let mut w = vec![0i8; 8 * kc];
        for o in 0..8 {
            for k in 0..kc {
                w[o * kc + k] = match o {
                    0 => -128,
                    1 => 127,
                    2 => if k % 2 == 0 { -128 } else { 127 },
                    3 => 0,
                    _ => (r.unit() * 127.0).round() as i8,
                };
            }
        }
        cases.push((kc, a, w));
    }
    // Exhaustive sweep of all 65,536 i16 values in 32 blocks of 256 terms x 8 rows = 65,536 values.
    for block in 0..32 {
        let kc = 256;
        let mut a = vec![0i16; 8 * kc];
        for row in 0..8 {
            for k in 0..kc {
                a[row * kc + k] = ((block * 8 + row) * kc + k) as u16 as i16;
            }
        }
        let mut w = vec![0i8; 8 * kc];
        for o in 0..8 {
            for k in 0..kc {
                w[o * kc + k] = match o {
                    0 => -128,
                    1 => 127,
                    2 => -1,
                    3 => 1,
                    _ => (r.unit() * 127.0).round() as i8,
                };
            }
        }
        cases.push((kc, a, w));
    }

    let check_isa = |isa: Isa| {
        if !isa.available() {
            return;
        }
        for (kc, a_vals, w_vals) in &cases {
            let kc = *kc;
            let pairs = kc.div_ceil(2);
            let mut a_buf = [[0u32; igemm::PAIRS]; 8];
            for row in 0..8 {
                for p in 0..pairs {
                    let k0 = a_vals[row * kc + 2 * p] as u16 as u32;
                    let k1 = if 2 * p + 1 < kc { a_vals[row * kc + 2 * p + 1] as u16 as u32 } else { 0 };
                    a_buf[row][p] = k0 | (k1 << 16);
                }
            }
            let lin = Linear {
                n_out: 8,
                n_in: kc,
                w: w_vals.clone().into(),
                scale: vec![1.0; 8],
                bias: vec![0.0; 8],
            };
            let mut got = vec![1.25f32; 8 * 8];
            let mut want = got.clone();
            for row in 0..8 {
                for o in 0..8 {
                    let s: i64 = (0..kc).map(|k| a_vals[row * kc + k] as i64 * w_vals[o * kc + k] as i64).sum();
                    want[row * 8 + o] += s as f32;
                }
            }
            // SAFETY: checked `isa.available()` above; `b` is packed for `isa`.
            unsafe {
                match isa {
                    Isa::Neon => {
                        let mut b = vec![0u32; pairs * 8];
                        widen(&lin, 0, 8, 0, kc, 8, &mut b);
                        igemm::imicro_neon(&a_buf, &b, &mut got, 8, pairs);
                    }
                    Isa::NeonDot => {
                        let mut b = vec![0u32; kc.div_ceil(4) * 8];
                        pack_i8::<4>(&lin, 0, 8, 0, kc, 8, &mut b);
                        igemm::imicro_neon_dot(&a_buf, &b, &mut got, 8, pairs);
                    }
                    Isa::NeonI8mm => {
                        let mut b = vec![0u32; kc.div_ceil(8) * 16];
                        pack_i8::<8>(&lin, 0, 8, 0, kc, 8, &mut b);
                        igemm::imicro_neon_i8mm(&a_buf, &b, &mut got, 8, pairs);
                    }
                    _ => unreachable!(),
                }
            }
            for idx in 0..64 {
                assert_eq!(got[idx].to_bits(), want[idx].to_bits(), "{isa:?} kc={kc} idx={idx}: {} != {}", got[idx], want[idx]);
            }
        }
    };
    check_isa(Isa::Neon);
    check_isa(Isa::NeonDot);
    check_isa(Isa::NeonI8mm);
}
