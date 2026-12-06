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

/// The encoder: token ids (windows concatenated, each <cls> residues <eos>) -> final hidden states (tokens, width).
/// `tap(name, tensor)` sees the intermediate tensors: "emb", "layerNN" (output of layer NN), "final_ln".
pub fn encode(k: &dyn Kernels, m: &Model, ids: &[u32], spans: &[Span], tap: &mut dyn FnMut(&str, &[f32])) -> Vec<f32> {
    let (t, w) = (ids.len(), m.width);
    let mut x = vec![0f32; t * w];
    for (row, &id) in x.chunks_exact_mut(w).zip(ids) {
        row.copy_from_slice(&m.embed[id as usize * w..(id as usize + 1) * w]);
    }
    tap("emb", &x);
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
        tap(&format!("layer{i:02}"), &x);
    }
    k.layernorm(&x, &m.final_ln, m.eps, &mut h);
    tap("final_ln", &h);
    h
}

/// Head input of one protein from its residue states h (residues, width): the residue mean, then one attention slot
/// per pooling head (softmax over residues of h . pool[j]; the slot is the weighted mean of h).
pub fn pool(m: &Model, h: &[f32]) -> Vec<f32> {
    let w = m.width;
    let n = h.len() / w;
    let mut out = vec![0f64; (1 + m.pool_heads) * w];
    for row in h.chunks_exact(w) {
        out[..w].iter_mut().zip(row).for_each(|(o, &v)| *o += v as f64 / n as f64);
    }
    let mut a = vec![0f64; n];
    for j in 0..m.pool_heads {
        let key = &m.pool[j * w..(j + 1) * w];
        for (s, row) in a.iter_mut().zip(h.chunks_exact(w)) {
            *s = row.iter().zip(key).map(|(&x, &k)| x as f64 * k as f64).sum();
        }
        let top = a.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        a.iter_mut().for_each(|s| *s = (*s - top).exp());
        let total: f64 = a.iter().sum();
        let slot = &mut out[(1 + j) * w..(2 + j) * w];
        for (s, row) in a.iter().zip(h.chunks_exact(w)) {
            slot.iter_mut().zip(row).for_each(|(o, &v)| *o += s / total * v as f64);
        }
    }
    out.iter().map(|&v| v as f32).collect()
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
