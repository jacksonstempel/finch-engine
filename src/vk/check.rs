//! The GPU backend checked against the reference arithmetic (ops::Reference) on random models, and the speed of its
//! linear shader. Used by `vkcheck` (src/bin/vkcheck.rs) and its test; not by finch itself.
#![allow(dead_code)]
use super::*;
use crate::ops::{self, Act, Kernels, Reference};
use crate::weights::Layer;

struct Rng(u64);

impl Rng {
    /// Uniform in -1 .. 1.
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

/// A model with random weights and this encoder shape (no head, no ontology): what Gpu::open and ops::encode use.
pub fn random_model(width: usize, heads: usize, ffn: usize, layers: usize, seed: u64) -> Model {
    let mut r = Rng(seed);
    let hd = width / heads;
    let linear = |r: &mut Rng, n_out: usize, n_in: usize| Linear { n_out, n_in, w: (0..n_out * n_in).map(|_| (r.next() * 127.0) as i8).collect(),
        scale: r.vec(n_out, 1.0).iter().map(|s| (1.5 + s) / (70.0 * (n_in as f32).sqrt())).collect(), bias: r.vec(n_out, 0.3) };
    let norm = |r: &mut Rng, n: usize| Norm { gain: r.vec(n, 1.0).iter().map(|g| 1.0 + 0.5 * g).collect(), bias: r.vec(n, 0.3) };
    let angle = |i: usize| (i / (hd / 2)) as f64 * 10000f64.powf(-2.0 * (i % (hd / 2)) as f64 / hd as f64);
    Model {
        name: format!("random {width}x{layers}"), width, heads, head_dim: hd, ffn, pool_heads: 0, eps: 1e-5, window: 1022,
        embed: r.vec(33 * width, 1.0),
        layers: (0..layers).map(|_| Layer { ln1: norm(&mut r, width), qkv: linear(&mut r, 3 * width, width), out: linear(&mut r, width, width),
            ln2: norm(&mut r, width), fc1: linear(&mut r, ffn, width), fc2: linear(&mut r, width, ffn) }).collect(),
        final_ln: norm(&mut r, width),
        cos: (0..1024 * hd / 2).map(|i| angle(i).cos() as f32).collect(),
        sin: (0..1024 * hd / 2).map(|i| angle(i).sin() as f32).collect(),
        pool: Vec::new(), head_ln: Norm { gain: Vec::new(), bias: Vec::new() },
        head_dense: Linear { n_out: 0, n_in: 0, w: Vec::new().into(), scale: Vec::new(), bias: Vec::new() },
        head_out: Linear { n_out: 0, n_in: 0, w: Vec::new().into(), scale: Vec::new(), bias: Vec::new() },
        lut: [0; 128], cls: 0, eos: 2, unk: 3, terms: Vec::new(), names: Vec::new(), edges: Vec::new(),
        test_sequences: Vec::new(), test_scores: Vec::new(),
    }
}

/// A device's Vulkan version and the limits the backend depends on (what it needs is guaranteed by Vulkan 1.1; the
/// sizes of the batches follow from the memory and the largest binding).
pub fn limits(index: usize) -> String {
    let Ok((f, instance)) = instance() else { return String::new() };
    // SAFETY: a fresh instance, destroyed here
    unsafe {
        let all = physical_devices(&f, instance).unwrap_or_default();
        (f.vkDestroyInstance)(instance, null());
        let Some(p) = all.get(index) else { return String::new() };
        let (v, u) = (p.props.u32(OFF_API_VERSION), |off| p.props.u32(off));
        format!("Vulkan {}.{}.{}, binding {} MB, workgroups {} x {}, group size {} ({} x {}), shared memory {} KiB, storage buffers per shader {}, \
                 allocations {}, push constants {} B", v >> 22, (v >> 12) & 0x3ff, v & 0xfff, u(OFF_MAX_STORAGE_BUFFER_RANGE) >> 20, u(OFF_MAX_GROUP_COUNT),
                u(OFF_MAX_GROUP_COUNT + 4), u(OFF_MAX_GROUP_INVOCATIONS), u(OFF_MAX_GROUP_SIZE), u(OFF_MAX_GROUP_SIZE + 4), u(OFF_MAX_SHARED_MEMORY) >> 10,
                u(OFF_MAX_STAGE_STORAGE_BUFFERS), u(OFF_MAX_MEMORY_ALLOCATION_COUNT), u(OFF_MAX_PUSH_CONSTANTS_SIZE))
    }
}

/// max |a - b| / max |b|.
fn error(a: &[f32], b: &[f32]) -> f32 {
    let top = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
    if a.len() != b.len() { f32::INFINITY } else { diff / top.max(1e-30) }
}

/// Every GPU operation against the reference on a random model of this shape, over windows of these lengths; then
/// whole passes: against ops::encode, cut into the smallest dispatches, and window by window (the results must not
/// depend on how the work is cut). Returns (what, error relative to the reference's largest value) per check.
pub fn compare(pick: Option<&str>, width: usize, heads: usize, ffn: usize, lens: &[usize], seed: u64) -> Result<Vec<(&'static str, f32)>, String> {
    compare_tier(pick, width, heads, ffn, lens, seed).map(|(_, out)| out)
}

fn compare_tier(pick: Option<&str>, width: usize, heads: usize, ffn: usize, lens: &[usize], seed: u64) -> Result<(Tier, Vec<(&'static str, f32)>), String> {
    let m = random_model(width, heads, ffn, 2, seed);
    let mut g = Gpu::open_with(&m, pick, false)?;
    let tier = g.tier();
    let mut r = Rng(seed ^ 0x5555);
    let mut spans = Vec::new();
    for &len in lens {
        spans.push(Span { start: spans.last().map_or(0, |s: &Span| s.start + s.len), len });
    }
    let t: usize = lens.iter().sum();
    let ids: Vec<u32> = (0..t).map(|_| ((r.next() + 1.0) * 16.4) as u32).collect();
    let tok: Vec<u32> = spans.iter().flat_map(|s| std::iter::repeat([s.start as u32, s.len as u32]).take(s.len)).flatten().collect();
    let (l, k, w) = (&m.layers[0], Reference, width);
    let mut out = Vec::new();
    // SAFETY: as in Gpu::open
    unsafe {
        g.d.upload(g.bufs[IDS], 0, &ids)?;
        g.d.upload(g.bufs[TOK], 0, &tok)?;
        // each operation runs on what the previous one left in the buffers; the reference gets the same input
        let step = |g: &mut Gpu, ops: &[Op], buffer: usize, floats: usize| -> Result<Vec<f32>, String> {
            for &op in ops {
                g.run(op, 0, t, None)?;
            }
            g.flush()?;
            let mut out = Vec::new();
            g.d.download(g.bufs[buffer], t * floats, &mut out)?;
            Ok(out)
        };
        let (ops, embed) = (g.layers[0], g.embed);
        let x = step(&mut g, &[embed], X, w)?;
        let want: Vec<f32> = ids.iter().flat_map(|&id| &m.embed[id as usize * w..(id as usize + 1) * w]).copied().collect();
        out.push(("embed", error(&x, &want)));

        let h = step(&mut g, &ops[0..1], H, w)?;
        let mut want = vec![0f32; t * w];
        k.layernorm(&x, &l.ln1, m.eps, &mut want);
        out.push(("layernorm", error(&h, &want)));

        let qkv = step(&mut g, &ops[1..2], QKV, 3 * w)?;
        let mut want = vec![0f32; t * 3 * w];
        k.linear(&h, &l.qkv, Act::None, false, &mut want);
        out.push(("linear", error(&qkv, &want)));

        let ctx = step(&mut g, &ops[2..4], CTX, w)?;
        let mut want = vec![0f32; t * w];
        k.attention(&qkv, &m, &spans, &mut want);
        out.push(("attention", error(&ctx, &want)));

        let x2 = step(&mut g, &ops[4..5], X, w)?;
        let mut want = x.clone();
        k.linear(&ctx, &l.out, Act::None, true, &mut want);
        out.push(("linear, added", error(&x2, &want)));

        let h = step(&mut g, &ops[5..6], H, w)?;
        let f = step(&mut g, &ops[6..7], F, ffn)?;
        let mut want = vec![0f32; t * ffn];
        k.linear(&h, &l.fc1, Act::GeluTanh, false, &mut want);
        out.push(("linear, GELU", error(&f, &want)));

        let x3 = step(&mut g, &ops[7..8], X, w)?;
        let mut want = x2.clone();
        k.linear(&f, &l.fc2, Act::None, true, &mut want);
        out.push(("linear, wide input", error(&x3, &want)));
    }
    let whole = g.encode(&m, &ids, &spans, None)?;
    out.push(("encoder", error(&whole, &ops::encode(&k, &m, &ids, &spans, &mut |_, _| {}))));
    (g.budget, g.adapt) = (1.0, false); // one workgroup row per dispatch, one dispatch per submit
    out.push(("cut small", error(&g.encode(&m, &ids, &spans, None)?, &whole) * 1e9)); // must be identical
    let mut single = Vec::new();
    for s in &spans {
        single.extend(g.encode(&m, &ids[s.start..s.start + s.len], &[Span { start: 0, len: s.len }], None)?);
    }
    out.push(("window by window", error(&single, &whole) * 1e9));
    Ok((tier, out))
}

/// The shapes `check` runs: (width, heads, MLP width, window lengths). Rows 1, 3 and 17; widths that are not
/// multiples of the shaders' block sizes; windows of 3 and of 1024 tokens; several windows in one pass.
pub const SHAPES: [(usize, usize, usize, &[usize]); 5] = [
    (64, 4, 256, &[1]),
    (64, 4, 256, &[3]),
    (20, 1, 36, &[17]),
    (72, 6, 100, &[5, 3, 100, 1, 37]),
    (64, 4, 68, &[3, 1024, 17]),
];
const LIMIT: f32 = 1e-5; // for one operation (the whole encoder, where errors add up: ten times that)
const LIMIT_F16: f32 = 2e-3; // for FP16-quantized linear operations (10x for encoder)

/// Runs every shape on one device; prints a line per shape. False if any error is above the limit.
pub fn check(pick: &str) -> bool {
    let mut good = true;
    for (i, &(width, heads, ffn, lens)) in SHAPES.iter().enumerate() {
        match compare_tier(Some(pick), width, heads, ffn, lens, 1 + i as u64) {
            Ok((tier, errors)) => {
                let fp16_lim = if tier != Tier::Fp32 { LIMIT_F16 } else { LIMIT };
                let ok_op = |&(name, e): &(&'static str, f32)| -> bool {
                    if name == "encoder" { 0.1 * e <= fp16_lim }
                    else if name.starts_with("linear") { e <= fp16_lim }
                    else { e <= LIMIT }
                };
                let pass = errors.iter().all(ok_op);
                let list: Vec<String> = errors.iter().map(|(name, e)| format!("{name} {e:.0e}")).collect();
                println!("  [{}] width {width}, heads {heads}, mlp {ffn}, windows {lens:?}: {}  [{}]", tier.label(), if pass { "ok" } else { "FAIL" }, list.join(", "));
                good &= pass;
            }
            Err(e) => {
                println!("  width {width}, heads {heads}, mlp {ffn}, windows {lens:?}: FAIL: {e}");
                good = false;
            }
        }
    }
    good
}

/// Speed of the linear shader on the three big shapes of the 650M model, from GPU timestamps: a line per
/// (shape, rows) with TFLOP/s (one multiply-add = 2 operations).
pub fn bench_linear(pick: &str, rows: &[usize]) -> Result<(), String> {
    let m = random_model(1280, 20, 5120, 1, 7);
    let mut g = Gpu::open_with(&m, Some(pick), true)?;
    if g.d.query_pool == 0 {
        return Err("this device has no timestamps".into());
    }
    (g.budget, g.adapt) = (f64::INFINITY, false);
    let mut r = Rng(3);
    let input = r.vec(g.cap.min(8192) * 5120, 1.0);
    // SAFETY: as in Gpu::open
    unsafe {
        g.d.upload(g.bufs[H], 0, &input[..g.cap.min(8192) * 1280])?;
        g.d.upload(g.bufs[F], 0, &input)?;
        for (name, i) in [("1280 -> 3840", 1), ("1280 -> 5120, GELU", 6), ("5120 -> 1280, added", 7)] {
            let op = g.layers[0][i];
            for &rows in rows {
                let rows = rows.min(g.cap).min(8192);
                g.run(op, 0, rows, None)?; // warm
                g.flush()?;
                let (before, mut reps) = (g.times[Kind::Linear as usize], 0);
                let start = std::time::Instant::now();
                while reps < 3 || (start.elapsed().as_secs_f64() < 1.0 && reps < 200) {
                    g.run(op, 0, rows, None)?;
                    g.flush()?;
                    reps += 1;
                }
                let seconds = (g.times[Kind::Linear as usize] - before) / reps as f64;
                println!("  linear {name:20} rows {rows:5}: {:8.3} ms  {:6.2} TFLOP/s", seconds * 1e3, rows as f64 * op.cost / seconds / 1e12);
            }
        }
    }
    Ok(())
}
