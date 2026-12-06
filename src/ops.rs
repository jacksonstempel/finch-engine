//! The model's arithmetic. `Kernels` is the interface every CPU implementation provides (three operations);
//! `Reference` is the plain, slow, double-precision-accumulating implementation that every faster one is tested
//! against; `encode` is the encoder written once over `Kernels`; `pool` and `head` finish a protein.
use crate::math;
use crate::weights::{Linear, Model, Norm};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Act {
    None,
    GeluTanh,
    GeluErf,
}

/// One window in the token list of a batch: tokens start .. start + len, positions 0 .. len (len <= 1024).
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub start: usize,
    pub len: usize,
}

/// All matrices are row-major with one row per token; the number of rows is implied by the slice lengths.
pub trait Kernels {
    /// y[t][o] = act(scale[o] * sum_k w[o][k] * x[t][k] + bias[o]); with `add`, that is added to y instead of stored.
    fn linear(&self, x: &[f32], lin: &Linear, act: Act, add: bool, y: &mut [f32]);
    /// `linear` for the head (a row per protein: its cost does not matter), in the implementation's most accurate
    /// arithmetic (the CPU's int16 path does it in FP32).
    fn linear_head(&self, x: &[f32], lin: &Linear, act: Act, y: &mut [f32]) {
        self.linear(x, lin, act, false, y)
    }
    /// y[t] = (x[t] - mean) / sqrt(variance + eps) * gain + bias, over each row.
    fn layernorm(&self, x: &[f32], norm: &Norm, eps: f32, y: &mut [f32]);
    /// Self-attention within each span. qkv[t] = [q | k | v], each `width` wide = heads x head_dim; q already carries
    /// head_dim^-0.5. q and k are rotated by position (rotary, tables m.cos / m.sin); out[t] (width) is the
    /// softmax(q . k)-weighted mean of v over the tokens of t's span, per head.
    fn attention(&self, qkv: &[f32], m: &Model, spans: &[Span], out: &mut [f32]);
}

pub struct Reference;

/// Rotary position embedding of one head's vector at position `pos`: pairs (d, d + head_dim / 2) are rotated.
pub fn rotate(x: &[f32], pos: usize, m: &Model, out: &mut [f64]) {
    let half = m.head_dim / 2;
    for d in 0..half {
        let (c, s) = (m.cos[pos * half + d] as f64, m.sin[pos * half + d] as f64);
        let (a, b) = (x[d] as f64, x[d + half] as f64);
        out[d] = a * c - b * s;
        out[d + half] = b * c + a * s;
    }
}

impl Kernels for Reference {
    fn linear(&self, x: &[f32], lin: &Linear, act: Act, add: bool, y: &mut [f32]) {
        let (n_in, n_out) = (lin.n_in, lin.n_out);
        let rows = x.len() / n_in;
        assert_eq!(y.len(), rows * n_out);
        for t in 0..rows {
            let xt = &x[t * n_in..(t + 1) * n_in];
            for o in 0..n_out {
                let w = &lin.w[o * n_in..(o + 1) * n_in];
                let dot: f64 = w.iter().zip(xt).map(|(&w, &x)| w as f64 * x as f64).sum();
                let v = dot * lin.scale[o] as f64 + lin.bias[o] as f64;
                let v = match act {
                    Act::None => v,
                    Act::GeluTanh => math::gelu_tanh(v),
                    Act::GeluErf => math::gelu_erf(v),
                };
                let dst = &mut y[t * n_out + o];
                *dst = if add { (*dst as f64 + v) as f32 } else { v as f32 };
            }
        }
    }

    fn layernorm(&self, x: &[f32], norm: &Norm, eps: f32, y: &mut [f32]) {
        let n = norm.gain.len();
        for (xr, yr) in x.chunks_exact(n).zip(y.chunks_exact_mut(n)) {
            let mean = xr.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
            let var = xr.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();
            for i in 0..n {
                yr[i] = ((xr[i] as f64 - mean) * inv * norm.gain[i] as f64 + norm.bias[i] as f64) as f32;
            }
        }
    }

    fn attention(&self, qkv: &[f32], m: &Model, spans: &[Span], out: &mut [f32]) {
        let (w, hd) = (m.width, m.head_dim);
        for span in spans {
            let n = span.len;
            let (mut q, mut k) = (vec![0f64; n * hd], vec![0f64; n * hd]);
            let mut p = vec![0f64; n];
            for h in 0..m.heads {
                for i in 0..n {
                    let row = &qkv[(span.start + i) * 3 * w..];
                    rotate(&row[h * hd..(h + 1) * hd], i, m, &mut q[i * hd..(i + 1) * hd]);
                    rotate(&row[w + h * hd..w + (h + 1) * hd], i, m, &mut k[i * hd..(i + 1) * hd]);
                }
                for i in 0..n {
                    let qi = &q[i * hd..(i + 1) * hd];
                    for j in 0..n {
                        p[j] = qi.iter().zip(&k[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum();
                    }
                    let top = p.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    p.iter_mut().for_each(|s| *s = (*s - top).exp());
                    let total: f64 = p.iter().sum();
                    let dst = &mut out[(span.start + i) * w + h * hd..(span.start + i) * w + (h + 1) * hd];
                    for d in 0..hd {
                        let v: f64 = (0..n).map(|j| p[j] * qkv[(span.start + j) * 3 * w + 2 * w + h * hd + d] as f64).sum();
                        dst[d] = (v / total) as f32;
                    }
                }
            }
        }
    }
}

/// The page's STOP for the run in progress: seen between layers here, since a batch on a processor takes seconds (a
/// GPU's batch takes milliseconds, and its run sees STOP between batches). A run stopped this way unwinds with
/// `Stopped`, which the page's server catches.
pub static STOP: std::sync::Mutex<Option<std::sync::Arc<std::sync::atomic::AtomicBool>>> = std::sync::Mutex::new(None);
pub struct Stopped;

thread_local! {
    /// Called before each layer of an encode on this thread (the processor's arithmetic) with (layer, layers): the
    /// bench's progress inside a protein that takes seconds.
    pub static ON_LAYER: std::cell::RefCell<Option<Box<dyn FnMut(usize, usize)>>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn check_stop() {
    let stop = STOP.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|f| f.load(std::sync::atomic::Ordering::SeqCst));
    if stop {
        std::panic::resume_unwind(Box::new(Stopped));
    }
}

/// The inputs of one full-GPU pass (CUDA / Metal): whole proteins with their windows concatenated.
pub struct Batch {
    pub ids: Vec<u32>,     // token ids: every window as <cls> residues <eos>
    pub pos: Vec<u16>,     // position of each token in its window
    pub win: Vec<u32>,     // first token of each window
    pub tok_res: Vec<u32>, // residue row each token blends into
    pub tok_w: Vec<f32>,   // ... and its weight (cls, eos: 0)
    pub res: Vec<u32>,     // first residue row of each protein, and the total number of rows
}

impl Batch {
    pub fn new() -> Batch {
        Batch { ids: Vec::new(), pos: Vec::new(), win: Vec::new(), tok_res: Vec::new(), tok_w: Vec::new(), res: vec![0] }
    }
    /// Adds one protein: its residue tokens and its windows as `(first_residue, blend_weights)`.
    pub fn add(&mut self, m: &Model, tokens: &[u32], windows: &[(usize, Vec<f32>)]) {
        let first = self.res[self.res.len() - 1];
        let row = |i: usize| first + i as u32;
        for (start, weights) in windows {
            let n = weights.len();
            self.win.push(self.ids.len() as u32);
            self.ids.push(m.cls);
            self.ids.extend_from_slice(&tokens[*start..start + n]);
            self.ids.push(m.eos);
            self.pos.extend(0..n as u16 + 2);
            self.tok_res.push(row(*start));
            self.tok_res.extend((0..n).map(|i| row(start + i)));
            self.tok_res.push(row(start + n - 1));
            self.tok_w.push(0.0);
            self.tok_w.extend_from_slice(weights);
            self.tok_w.push(0.0);
        }
        self.res.push(row(tokens.len()));
    }
    pub fn proteins(&self) -> usize {
        self.res.len() - 1
    }
    /// Sub-batch of proteins `range` alone, as `add` would have built it (used when halving OOM GPU batches).
    pub fn part(&self, range: std::ops::Range<usize>) -> Batch {
        let (r0, r1) = (self.res[range.start], self.res[range.end]);
        let mut b = Batch::new();
        let mut tokens = None::<(usize, usize)>;
        for (i, &start) in self.win.iter().enumerate() {
            let row = self.tok_res[start as usize];
            if row >= r0 && row < r1 {
                let end = self.win.get(i + 1).map_or(self.ids.len(), |&e| e as usize);
                let first = tokens.map_or(start as usize, |t| t.0);
                b.win.push((start as usize - first) as u32);
                tokens = Some((first, end));
            }
        }
        if let Some((a, z)) = tokens {
            b.ids.extend_from_slice(&self.ids[a..z]);
            b.pos.extend_from_slice(&self.pos[a..z]);
            b.tok_res.extend(self.tok_res[a..z].iter().map(|&row| row - r0));
            b.tok_w.extend_from_slice(&self.tok_w[a..z]);
        }
        b.res = self.res[range.start..=range.end].iter().map(|&row| row - r0).collect();
        b
    }
}

/// The encoder: token ids (windows concatenated, each <cls> residues <eos>) -> final hidden states (tokens, width).
pub fn encode(k: &dyn Kernels, m: &Model, ids: &[u32], spans: &[Span]) -> Vec<f32> {
    let (t, w) = (ids.len(), m.width);
    let mut x = vec![0f32; t * w];
    for (row, &id) in x.chunks_exact_mut(w).zip(ids) {
        row.copy_from_slice(&m.embed[id as usize * w..(id as usize + 1) * w]);
    }
    let (mut h, mut qkv, mut ctx, mut f) = (vec![0f32; t * w], vec![0f32; t * 3 * w], vec![0f32; t * w], vec![0f32; t * m.ffn]);
    for (i, l) in m.layers.iter().enumerate() {
        check_stop();
        ON_LAYER.with(|h| if let Some(f) = h.borrow_mut().as_mut() { f(i, m.layers.len()) });
        k.layernorm(&x, &l.ln1, m.eps, &mut h);
        k.linear(&h, &l.qkv, Act::None, false, &mut qkv);
        k.attention(&qkv, m, spans, &mut ctx);
        k.linear(&ctx, &l.out, Act::None, true, &mut x);
        k.layernorm(&x, &l.ln2, m.eps, &mut h);
        k.linear(&h, &l.fc1, Act::GeluTanh, false, &mut f);
        k.linear(&f, &l.fc2, Act::None, true, &mut x);
    }
    k.layernorm(&x, &m.final_ln, m.eps, &mut h);
    h
}

/// Shared single-pass attention pooling and/or sharpness-weighted per-residue focus from residue states `h`.
/// Each pooling head `j` is weighted by `max(0.02, 1 - H_j / ln(n))^2` for focus, so mean(focus) == 1.0.
pub fn pool_and_focus(m: &Model, h: &[f32], want_pool: bool, want_focus: bool) -> (Vec<f32>, Vec<f32>) {
    let w = m.width;
    let n = if w == 0 { 0 } else { h.len() / w };
    let mut pooled = if want_pool { vec![0f64; (1 + m.pool_heads) * w] } else { Vec::new() };
    if want_pool && n > 0 {
        for row in h.chunks_exact(w) {
            pooled[..w].iter_mut().zip(row).for_each(|(o, &v)| *o += v as f64 / n as f64);
        }
    }
    let mut foc = if want_focus {
        if n <= 1 || m.pool_heads == 0 { vec![1.0f64; n] } else { vec![0.0f64; n] }
    } else {
        Vec::new()
    };
    let mut sw_sum = 0.0f64;
    let ln_n = if n > 1 { (n as f64).ln() } else { 1.0 };
    let mut a = vec![0f64; n];
    if want_pool || (want_focus && n > 1) {
        for j in 0..m.pool_heads {
            let key = &m.pool[j * w..(j + 1) * w];
            for (s, row) in a.iter_mut().zip(h.chunks_exact(w)) {
                *s = row.iter().zip(key).map(|(&x, &k)| x as f64 * k as f64).sum();
            }
            let top = a.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            a.iter_mut().for_each(|s| *s = (*s - top).exp());
            let total: f64 = a.iter().sum();
            let mut entropy = 0.0f64;
            if want_pool {
                let slot = &mut pooled[(1 + j) * w..(2 + j) * w];
                for (s, row) in a.iter_mut().zip(h.chunks_exact(w)) {
                    let p = *s / total;
                    if want_focus && p > 0.0 {
                        entropy -= p * p.ln();
                    }
                    slot.iter_mut().zip(row).for_each(|(o, &v)| *o += p * v as f64);
                    *s = p;
                }
            } else {
                for s in &mut a {
                    let p = *s / total;
                    if p > 0.0 {
                        entropy -= p * p.ln();
                    }
                    *s = p;
                }
            }
            if want_focus && n > 1 {
                let sw = (1.0 - (entropy / ln_n).clamp(0.0, 1.0)).max(0.02).powi(2);
                sw_sum += sw;
                let scale = sw * n as f64;
                for (f, &p) in foc.iter_mut().zip(&a) {
                    *f += p * scale;
                }
            }
        }
    }
    if want_focus && n > 1 && sw_sum > 0.0 {
        for f in &mut foc {
            *f /= sw_sum;
        }
    }
    (pooled.into_iter().map(|v| v as f32).collect(), foc.into_iter().map(|v| v as f32).collect())
}

#[cfg(test)]
pub fn pool(m: &Model, h: &[f32]) -> Vec<f32> {
    pool_and_focus(m, h, true, false).0
}

pub fn focus(m: &Model, h: &[f32]) -> Vec<f32> {
    pool_and_focus(m, h, false, true).1
}

/// Computes per-protein focus from a GPU batch's concatenated residue states `hb` (`res[p] * width`).
pub fn focus_from_batch(m: &Model, hb: &[f32], res: &[u32]) -> Vec<Vec<f32>> {
    let w = m.width;
    (0..res.len().saturating_sub(1)).map(|i| {
        focus(m, &hb[res[i] as usize * w..res[i + 1] as usize * w])
    }).collect()
}

/// Logits (terms) from the head input: LayerNorm -> Linear -> GELU -> Linear.
pub fn head(k: &dyn Kernels, m: &Model, pooled: &[f32]) -> Vec<f32> {
    let mut x = vec![0f32; pooled.len()];
    k.layernorm(pooled, &m.head_ln, 1e-5, &mut x);
    let mut hidden = vec![0f32; m.head_dense.n_out];
    k.linear_head(&x, &m.head_dense, Act::GeluErf, &mut hidden);
    let mut logits = vec![0f32; m.head_out.n_out];
    k.linear_head(&hidden, &m.head_out, Act::None, &mut logits);
    logits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_focus_and_batch_part() {
        let m = Model::load(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/tiny/finch-tiny.safetensors"))).unwrap();
        let w = m.width;
        let h1 = vec![0.25f32; w];
        assert_eq!(focus(&m, &h1), vec![1.0]);
        let n = 17usize;
        let h: Vec<f32> = (0..n * w).map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.05).collect();
        let (p_both, f_both) = pool_and_focus(&m, &h, true, true);
        assert!(p_both.iter().map(|x| x.to_bits()).eq(pool(&m, &h).iter().map(|x| x.to_bits())));
        assert!(f_both.iter().map(|x| x.to_bits()).eq(focus(&m, &h).iter().map(|x| x.to_bits())));
        let mean: f32 = f_both.iter().sum::<f32>() / n as f32;
        assert!((mean - 1.0).abs() < 1e-5, "mean focus {mean}");
        assert!(f_both.iter().all(|&x| x.is_finite() && x >= 0.0));

        // Batch::part(a..b) matches adding proteins a..b alone
        let mut all = Batch::new();
        let proteins: Vec<(Vec<u32>, Vec<(usize, Vec<f32>)>)> = [3usize, 15, 2, 9].iter().enumerate().map(|(k, &len)| {
            let toks: Vec<u32> = (0..len).map(|i| ((k * 5 + i) % 20 + 4) as u32).collect();
            let wins = if len > 10 {
                vec![(0, vec![0.5; 10]), (len - 10, vec![0.5; 10])]
            } else {
                vec![(0, vec![1.0; len])]
            };
            all.add(&m, &toks, &wins);
            (toks, wins)
        }).collect();
        for a in 0..proteins.len() {
            for b in a + 1..=proteins.len() {
                let part = all.part(a..b);
                let mut alone = Batch::new();
                for (toks, wins) in &proteins[a..b] {
                    alone.add(&m, toks, wins);
                }
                assert_eq!((&part.ids, &part.pos, &part.win, &part.tok_res, &part.tok_w, &part.res),
                           (&alone.ids, &alone.pos, &alone.win, &alone.tok_res, &alone.tok_w, &alone.res), "part {a}..{b}");
            }
        }
    }
}
