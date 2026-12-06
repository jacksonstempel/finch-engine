//! The Apple Metal GPU backend (macOS: Apple Silicon M1..M4 and Intel/AMD Mac GPUs).
//!
//! Full end-to-end GPU pass (`Batch` -> GO scores), matching `src/cuda.rs`:
//!   embed -> layers (layernorm, linear[_simd], rotary, attention[_tiled], residual, MLP)
//!         -> final_ln -> blend -> pool -> head_ln -> head_dense(erf-GELU) -> head_out -> sigmoid.
//!
//! Zero external crates: opens `Metal.framework` and `libobjc.A.dylib` dynamically at run time
//! (`src/metal/ffi.rs`) and compiles the embedded `shaders/metal/finch.metal` once via macOS's
//! built-in Metal runtime compiler. On Apple Silicon (`Apple7+`), uses hardware `simdgroup_matrix`
//! (`simdgroup_half8x8 -> simdgroup_float8x8`) for linear layers and 32x32 threadgroup-tiled
//! FlashAttention; on Intel/AMD Macs or when `FINCH_METAL_REF=1` is set, uses the portable FP32
//! kernels. Unified-memory `MTLResourceStorageModeShared` buffers eliminate host/device copies.

#[cfg(target_os = "macos")]
#[path = "metal/ffi.rs"]
mod ffi;

#[cfg(not(target_os = "macos"))]
use crate::cuda::Batch;
#[cfg(not(target_os = "macos"))]
use crate::weights::Model;

#[cfg(not(target_os = "macos"))]
pub struct Gpu {
    pub name: String,
    pub startup: String,
}

#[cfg(not(target_os = "macos"))]
pub fn devices() -> Vec<String> {
    Vec::new()
}

#[cfg(not(target_os = "macos"))]
impl Gpu {
    pub fn open(_m: &Model, _pick: Option<&str>) -> Result<Gpu, String> {
        Err("Metal is only available on macOS".into())
    }
    pub fn speed(&self) -> f64 { 0.0 }
    pub fn batch_tokens(&self) -> usize { 1024 }
    pub fn uses_simdgroup(&self) -> bool { false }
    pub fn forward(&mut self, _b: &Batch, _tap: Option<&mut dyn FnMut(&str, &[f32])>, _focus_model: Option<&Model>) -> Result<(Vec<f32>, Vec<Vec<f32>>), String> {
        Err("Metal is only available on macOS".into())
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::ffi::{MTLSize, Obj, Rt, GPU_FAMILY_APPLE7, GPU_FAMILY_APPLE8, GPU_FAMILY_APPLE9};
    use crate::cuda::Batch;
    use crate::ops::check_stop;
    use crate::weights::{Linear, Model, Norm};
    use std::time::Instant;

    const SHADER_SRC: &str = include_str!("../shaders/metal/finch.metal");

    const BATCH_SECONDS: f64 = 2.0;
    const MIN_FLOPS: f64 = 2e9;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EmbedParams { row0: u32, rows: u32, width: u32 }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NormParams { row0: u32, rows: u32, width: u32, eps: f32 }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LinearParams { row0: u32, rows: u32, n_in4: u32, n_out: u32, flags: u32 }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RotaryParams { row0: u32, rows: u32, width: u32, pairs: u32 }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AttentionParams { row0: u32, rows: u32, width4: u32, hd4: u32 }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BlendParams { residues: u32, width: u32 }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PoolParams { proteins: u32, width: u32, pool_heads: u32 }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SigmoidParams { count: u32 }

    #[derive(Clone, Copy)]
    struct LinBufs {
        w: usize,
        sb: usize,
        n_in: u32,
        n_out: u32,
    }

    #[derive(Clone, Copy)]
    struct LayerBufs {
        ln1: usize,
        qkv: LinBufs,
        out: LinBufs,
        ln2: usize,
        fc1: LinBufs,
        fc2: LinBufs,
    }

    // Pipeline indices
    const P_EMBED: usize = 0;
    const P_NORM: usize = 1;
    const P_LINEAR_SIMD: usize = 2;
    const P_LINEAR: usize = 3;
    const P_ROTARY: usize = 4;
    const P_ATTN_TILED: usize = 5;
    const P_ATTN: usize = 6;
    const P_BLEND: usize = 7;
    const P_POOL: usize = 8;
    const P_SIGMOID: usize = 9;
    const PIPE_COUNT: usize = 10;

    // Dynamic activation buffer indices
    const IDS: usize = 0;
    const TOK: usize = 1;
    const X: usize = 2;
    const H: usize = 3;
    const QKV: usize = 4;
    const CTX: usize = 5;
    const FFN: usize = 6;
    const RES_OFF: usize = 7;
    const RES_TOK: usize = 8;
    const RES_W: usize = 9;
    const HB: usize = 10;
    const PROT_RES: usize = 11;
    const POOLED: usize = 12;
    const HEAD_X: usize = 13;
    const HEAD_H: usize = 14;
    const LOGITS: usize = 15;
    const SCORES: usize = 16;
    const ACT_COUNT: usize = 17;

    pub struct Gpu {
        pub name: String,
        pub startup: String,
        rt: Rt,
        dev: Obj,
        queue: Obj,
        _lib: Obj,
        pipes: [Obj; PIPE_COUNT],
        acts: Vec<Obj>,
        cap: (usize, usize, usize), // (tokens, residues, proteins)
        max_cap_tokens: usize,
        weights: Vec<Obj>,
        embed_buf: usize,
        rot_buf: usize,
        final_ln_buf: usize,
        pool_key_buf: usize,
        head_ln_buf: usize,
        head_dense: LinBufs,
        head_out: LinBufs,
        layers: Vec<LayerBufs>,
        width: usize,
        heads: usize,
        head_dim: usize,
        ffn: usize,
        pool_heads: usize,
        pooled_w: usize,
        head_hidden: usize,
        terms: usize,
        vocab: usize,
        eps: f32,
        simdgroup: bool,
        force_ref: bool,
        speed_flops: f64,
        gpu_time_total: f64,
        timed: bool,
    }

    /// Apple GPU generation tag for `finch info`.
    unsafe fn family_tag(rt: &Rt, dev: super::ffi::Id) -> Option<&'static str> {
        if rt.device_supports_family(dev, GPU_FAMILY_APPLE9) {
            Some("Apple9, simdgroup_matrix")
        } else if rt.device_supports_family(dev, GPU_FAMILY_APPLE8) {
            Some("Apple8, simdgroup_matrix")
        } else if rt.device_supports_family(dev, GPU_FAMILY_APPLE7) {
            Some("Apple7, simdgroup_matrix")
        } else {
            None
        }
    }

    /// The Metal devices on this Mac, for `finch info`.
    pub fn devices() -> Vec<String> {
        let Ok(rt) = Rt::open() else { return Vec::new() };
        unsafe {
            rt.all_devices().into_iter().enumerate().map(|(i, d)| {
                let name = rt.device_name(d.ptr);
                let gb = rt.device_working_set(d.ptr) as f64 / (1u64 << 30) as f64;
                let kind = if rt.device_unified(d.ptr) { "unified memory" } else if rt.device_low_power(d.ptr) { "integrated" } else { "discrete" };
                match family_tag(&rt, d.ptr) {
                    Some(fam) => format!("{i}: {name} ({gb:.1} GB, {kind}, {fam})"),
                    None => format!("{i}: {name} ({gb:.1} GB, {kind})"),
                }
            }).collect()
        }
    }

    unsafe fn alloc_copy<T: Copy>(rt: &Rt, dev: &Obj, data: &[T]) -> Result<Obj, String> {
        let bytes = std::mem::size_of_val(data);
        let buf = rt.new_buffer(dev.ptr, bytes)?;
        if bytes > 0 {
            let dst = rt.buffer_contents(buf.ptr);
            std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, dst as *mut u8, bytes);
        }
        Ok(buf)
    }

    unsafe fn alloc_pair(rt: &Rt, dev: &Obj, a: &[f32], b: &[f32]) -> Result<Obj, String> {
        let mut both = Vec::with_capacity(a.len() + b.len());
        both.extend_from_slice(a);
        both.extend_from_slice(b);
        alloc_copy(rt, dev, &both)
    }

    impl Drop for Gpu {
        fn drop(&mut self) {
            if self.timed && self.gpu_time_total > 0.0 {
                eprintln!("metal GPU execution total: {:.3} s ({})", self.gpu_time_total,
                          if self.simdgroup && !self.force_ref { "simdgroup_matrix + tiled attention" } else { "FP32 reference kernels" });
            }
        }
    }

    impl Gpu {
        /// Opens a Metal GPU and uploads all encoder + pooling + head weights into unified memory.
        pub fn open(m: &Model, pick: Option<&str>) -> Result<Gpu, String> {
            let t_open = Instant::now();
            let (w, ffn, hd) = (m.width, m.ffn, m.head_dim);
            let pooled_w = (1 + m.pool_heads) * w;
            if w == 0 || ffn == 0 || hd == 0 || m.terms.is_empty() || m.head_dense.n_out == 0
                || !w.is_multiple_of(4) || !ffn.is_multiple_of(4) || !hd.is_multiple_of(4) || hd > 64
                || !m.head_dense.n_in.is_multiple_of(4) || !m.head_dense.n_out.is_multiple_of(4)
                || m.pool_heads > 8 {
                return Err("the Metal backend needs layer/head widths that are multiples of 4 (head size <= 64, pool heads <= 8)".into());
            }
            if m.embed.is_empty() || m.sin.len() != m.cos.len() {
                return Err("the Metal backend requires non-empty embeddings and matching rotary tables".into());
            }

            let rt = Rt::open()?;
            unsafe {
                let mut devs = rt.all_devices();
                if devs.is_empty() {
                    return Err("no Metal GPU on this computer".into());
                }
                let chosen_idx = match pick {
                    Some(text) => {
                        let lower = text.to_lowercase();
                        if let Ok(idx) = text.parse::<usize>() {
                            if idx < devs.len() { idx } else { return Err(format!("no Metal device at index {idx}")); }
                        } else {
                            devs.iter().position(|d| rt.device_name(d.ptr).to_lowercase().contains(&lower))
                                .ok_or_else(|| format!("no Metal device matches {text}"))?
                        }
                    }
                    None => devs.iter().position(|d| !rt.device_low_power(d.ptr)).unwrap_or(0),
                };
                let dev = devs.swap_remove(chosen_idx);
                let raw_name = rt.device_name(dev.ptr);
                let simdgroup = rt.device_supports_family(dev.ptr, GPU_FAMILY_APPLE7);
                let force_ref = std::env::var_os("FINCH_METAL_REF").is_some();
                let timed = std::env::var_os("FINCH_TIMERS").is_some();

                let queue = rt.new_command_queue(dev.ptr)?;
                let t_comp = Instant::now();
                let lib = rt.new_library(dev.ptr, SHADER_SRC)?;
                let pipes = [
                    rt.new_pipeline(dev.ptr, lib.ptr, "finch_embed")?,
                    rt.new_pipeline(dev.ptr, lib.ptr, "finch_layernorm")?,
                    rt.new_pipeline(dev.ptr, lib.ptr, "finch_linear_simd")?,
                    rt.new_pipeline(dev.ptr, lib.ptr, "finch_linear")?,
                    rt.new_pipeline(dev.ptr, lib.ptr, "finch_rotary")?,
                    rt.new_pipeline(dev.ptr, lib.ptr, "finch_attention_tiled")?,
                    rt.new_pipeline(dev.ptr, lib.ptr, "finch_attention")?,
                    rt.new_pipeline(dev.ptr, lib.ptr, "finch_blend")?,
                    rt.new_pipeline(dev.ptr, lib.ptr, "finch_pool")?,
                    rt.new_pipeline(dev.ptr, lib.ptr, "finch_sigmoid")?,
                ];
                let comp_s = t_comp.elapsed().as_secs_f64();

                if rt.pipe_max_threads(pipes[P_NORM].ptr) < 256 || rt.pipe_max_threads(pipes[P_POOL].ptr) < 256 {
                    return Err(format!("Metal device {raw_name} supports fewer than 256 threads per threadgroup"));
                }

                // Upload all encoder + pooling + head weights once into shared unified memory.
                let t_up = Instant::now();
                let mut weights: Vec<Obj> = Vec::new();
                let embed_buf = weights.len();
                weights.push(alloc_copy(&rt, &dev, &m.embed)?);
                let rot_buf = weights.len();
                weights.push(alloc_pair(&rt, &dev, &m.cos, &m.sin)?);
                let final_ln_buf = weights.len();
                weights.push(alloc_pair(&rt, &dev, &m.final_ln.gain, &m.final_ln.bias)?);
                let pool_key_buf = weights.len();
                weights.push(alloc_copy(&rt, &dev, &m.pool)?);
                let head_ln_buf = weights.len();
                weights.push(alloc_pair(&rt, &dev, &m.head_ln.gain, &m.head_ln.bias)?);

                unsafe fn push_norm(rt: &Rt, dev: &Obj, weights: &mut Vec<Obj>, n: &Norm) -> Result<usize, String> {
                    let id = weights.len();
                    weights.push(alloc_pair(rt, dev, &n.gain, &n.bias)?);
                    Ok(id)
                }
                unsafe fn push_lin(rt: &Rt, dev: &Obj, weights: &mut Vec<Obj>, l: &Linear) -> Result<LinBufs, String> {
                    let w_id = weights.len();
                    weights.push(alloc_copy(rt, dev, &*l.w)?);
                    let sb_id = weights.len();
                    weights.push(alloc_pair(rt, dev, &l.scale, &l.bias)?);
                    Ok(LinBufs { w: w_id, sb: sb_id, n_in: l.n_in as u32, n_out: l.n_out as u32 })
                }

                let mut layers = Vec::with_capacity(m.layers.len());
                for l in &m.layers {
                    layers.push(LayerBufs {
                        ln1: push_norm(&rt, &dev, &mut weights, &l.ln1)?,
                        qkv: push_lin(&rt, &dev, &mut weights, &l.qkv)?,
                        out: push_lin(&rt, &dev, &mut weights, &l.out)?,
                        ln2: push_norm(&rt, &dev, &mut weights, &l.ln2)?,
                        fc1: push_lin(&rt, &dev, &mut weights, &l.fc1)?,
                        fc2: push_lin(&rt, &dev, &mut weights, &l.fc2)?,
                    });
                }
                let head_dense = push_lin(&rt, &dev, &mut weights, &m.head_dense)?;
                let head_out = push_lin(&rt, &dev, &mut weights, &m.head_out)?;
                let up_s = t_up.elapsed().as_secs_f64();

                // Compute safe upper token batch size from working set and maxBufferLength.
                let working = rt.device_working_set(dev.ptr) as usize;
                let max_buf = rt.device_max_buffer(dev.ptr);
                let per_tok = 4 * (1 + 2 + w + w + 3 * w + w + ffn + w);
                let max_tok_buf = max_buf / (4 * ffn.max(3 * w)).max(1);
                if max_tok_buf < 1024 {
                    return Err(format!("Metal device {raw_name} maxBufferLength is too small for one 1024-token window"));
                }
                let max_cap_tokens = (working / 3 / per_tok.max(1)).min(max_tok_buf).clamp(1024, 16384);

                let mut g = Gpu {
                    name: format!("{raw_name} (Metal)"),
                    startup: format!("shaders {comp_s:.2} s, weights {up_s:.2} s"),
                    rt,
                    dev,
                    queue,
                    _lib: lib,
                    pipes,
                    acts: Vec::new(),
                    cap: (0, 0, 0),
                    max_cap_tokens,
                    weights,
                    embed_buf,
                    rot_buf,
                    final_ln_buf,
                    pool_key_buf,
                    head_ln_buf,
                    head_dense,
                    head_out,
                    layers,
                    width: w,
                    heads: m.heads,
                    head_dim: hd,
                    ffn,
                    pool_heads: m.pool_heads,
                    pooled_w,
                    head_hidden: m.head_dense.n_out,
                    terms: m.terms.len(),
                    vocab: m.embed.len() / w,
                    eps: m.eps,
                    simdgroup,
                    force_ref,
                    speed_flops: MIN_FLOPS,
                    gpu_time_total: 0.0,
                    timed,
                };

                // Calibrate linear speed on 128 zero rows of layer 0 fc1 (2nd run, after warm-up).
                if let Some(fc1) = g.layers.first().map(|l| l.fc1) {
                    g.reserve(128, 128, 1)?;
                    let h_ptr = g.rt.buffer_contents(g.acts[H].ptr) as *mut f32;
                    std::ptr::write_bytes(h_ptr, 0, 128 * w);
                    for _ in 0..2 {
                        let wall = Instant::now();
                        let gpu_dt = g.calibrate_linear(fc1, 128)?;
                        let dt = if gpu_dt > 0.0 { gpu_dt } else { wall.elapsed().as_secs_f64() }.max(1e-6);
                        g.speed_flops = (2.0 * 128.0 * fc1.n_in as f64 * fc1.n_out as f64 / dt).max(MIN_FLOPS);
                    }
                }
                let _ = t_open;
                Ok(g)
            }
        }

        pub fn speed(&self) -> f64 {
            self.speed_flops
        }

        pub fn uses_simdgroup(&self) -> bool {
            self.simdgroup && !self.force_ref
        }

        pub fn batch_tokens(&self) -> usize {
            let per_token: f64 = self.layers.iter().map(|l| {
                2.0 * (l.qkv.n_in as f64 * l.qkv.n_out as f64
                    + l.out.n_in as f64 * l.out.n_out as f64
                    + l.fc1.n_in as f64 * l.fc1.n_out as f64
                    + l.fc2.n_in as f64 * l.fc2.n_out as f64)
            }).sum();
            ((self.speed_flops * BATCH_SECONDS / per_token.max(1.0)) as usize)
                .clamp(1024.min(self.max_cap_tokens), self.max_cap_tokens)
        }

        /// Ensures all 17 activation buffers hold at least `(t, r, p)` with clean rollback on OOM.
        unsafe fn reserve(&mut self, t: usize, r: usize, p: usize) -> Result<(), String> {
            if t <= self.cap.0 && r <= self.cap.1 && p <= self.cap.2 && self.acts.len() == ACT_COUNT {
                return Ok(());
            }
            let cap = (t.max(self.cap.0), r.max(self.cap.1), p.max(self.cap.2));
            let (ct, cr, cp) = cap;
            let sizes = [
                ct * 4,                         // IDS
                ct * 8,                         // TOK (uint2)
                ct * self.width * 4,            // X
                ct * self.width * 4,            // H
                ct * 3 * self.width * 4,        // QKV
                ct * self.width * 4,            // CTX
                ct * self.ffn * 4,              // FFN
                (cr + 1) * 4,                   // RES_OFF
                ct * 4,                         // RES_TOK
                ct * 4,                         // RES_W
                cr * self.width * 4,            // HB
                (cp + 1) * 4,                   // PROT_RES
                cp * self.pooled_w * 4,         // POOLED
                cp * self.pooled_w * 4,         // HEAD_X
                cp * self.head_hidden * 4,      // HEAD_H
                cp * self.terms * 4,            // LOGITS
                cp * self.terms * 4,            // SCORES
            ];
            // Release old buffers first so peak memory does not double on growth.
            self.acts.clear();
            self.cap = (0, 0, 0);
            let mut fresh = Vec::with_capacity(ACT_COUNT);
            for bytes in sizes {
                fresh.push(self.rt.new_buffer(self.dev.ptr, bytes)?);
            }
            self.acts = fresh;
            self.cap = cap;
            Ok(())
        }

        unsafe fn encode_linear(&self, enc: super::ffi::Id, x_buf: usize, lin: LinBufs, y_buf: usize, rows: usize, flags: u32, allow_simd: bool) {
            let p = LinearParams { row0: 0, rows: rows as u32, n_in4: lin.n_in / 4, n_out: lin.n_out, flags };
            let use_simd = allow_simd && self.simdgroup && !self.force_ref && rows >= 16;
            self.rt.set_pipeline(enc, self.pipes[if use_simd { P_LINEAR_SIMD } else { P_LINEAR }].ptr);
            self.rt.set_buffer(enc, self.acts[x_buf].ptr, 0, 0);
            self.rt.set_buffer(enc, self.weights[lin.w].ptr, 0, 1);
            self.rt.set_buffer(enc, self.weights[lin.sb].ptr, 0, 2);
            self.rt.set_buffer(enc, self.acts[y_buf].ptr, 0, 3);
            self.rt.set_bytes(enc, &p, 4);
            if use_simd {
                let gx = (lin.n_out as usize).div_ceil(64);
                let gy = rows.div_ceil(64);
                self.rt.dispatch(enc, MTLSize::new(gx, gy, 1), MTLSize::new(128, 1, 1));
            } else {
                let gx = (lin.n_out as usize).div_ceil(32);
                let gy = rows.div_ceil(32);
                self.rt.dispatch(enc, MTLSize::new(gx, gy, 1), MTLSize::new(8, 4, 1));
            }
        }

        unsafe fn calibrate_linear(&self, lin: LinBufs, rows: usize) -> Result<f64, String> {
            let _pool = self.rt.pool();
            let cb = self.rt.command_buffer(self.queue.ptr)?;
            let enc = self.rt.compute_encoder(cb)?;
            self.encode_linear(enc, H, lin, FFN, rows, 1, true);
            self.rt.end_encoding(enc);
            self.rt.commit_and_wait(cb)
        }

        /// Full forward pass on Metal (`Batch` -> raw GO scores `(proteins, terms)` and optional per-protein focus).
        /// Supports `--dump` taps ("emb", "layerNN", "final_ln", "pooled", "logits").
        pub fn forward(&mut self, b: &Batch, mut tap: Option<&mut dyn FnMut(&str, &[f32])>, focus_model: Option<&Model>) -> Result<(Vec<f32>, Vec<Vec<f32>>), String> {
            let t = b.ids.len();
            if b.res.len() < 2 || b.res[0] != 0 || t == 0 || b.win.first() != Some(&0)
                || b.pos.len() != t || b.tok_res.len() != t || b.tok_w.len() != t {
                return Err("Metal forward: malformed batch".into());
            }
            let p = b.res.len() - 1;
            let r = *b.res.last().unwrap() as usize;
            if r == 0 || b.res.windows(2).any(|w| w[1] <= w[0]) {
                return Err("Metal forward: invalid protein residue spans".into());
            }
            if b.ids.iter().any(|&id| id as usize >= self.vocab) {
                return Err("Metal forward: token outside vocabulary".into());
            }
            if b.pos.iter().any(|&pos| pos >= 1024) {
                return Err("Metal forward: rotary position >= 1024".into());
            }

            // Build per-token (window_start, window_len) and CSR (res_off, res_tok, res_w) on CPU (~us).
            let mut tok = vec![[0u32; 2]; t];
            let mut win_ends = b.win.clone();
            win_ends.push(t as u32);
            for wpair in win_ends.windows(2) {
                let (a, z) = (wpair[0] as usize, wpair[1] as usize);
                if z <= a || z - a > 1024 || z > t {
                    return Err("Metal forward: invalid attention window".into());
                }
                for item in &mut tok[a..z] {
                    *item = [a as u32, (z - a) as u32];
                }
            }

            let mut counts = vec![0u32; r];
            for &tr in &b.tok_res {
                if tr != u32::MAX {
                    let ri = tr as usize;
                    if ri >= r {
                        return Err("Metal forward: tok_res out of bounds".into());
                    }
                    counts[ri] += 1;
                }
            }
            let mut res_off = vec![0u32; r + 1];
            for i in 0..r {
                res_off[i + 1] = res_off[i] + counts[i];
            }
            let total_links = res_off[r] as usize;
            let mut res_tok = vec![0u32; total_links];
            let mut res_w = vec![0f32; total_links];
            let mut cur = res_off[..r].to_vec();
            for (ti, (&tr, &tw)) in b.tok_res.iter().zip(&b.tok_w).enumerate() {
                if tr != u32::MAX {
                    let pos = cur[tr as usize] as usize;
                    res_tok[pos] = ti as u32; // tokens visited in ascending order -> deterministic!
                    res_w[pos] = tw;
                    cur[tr as usize] += 1;
                }
            }

            unsafe {
                self.reserve(t, r, p)?;
                // Direct zero-copy write into unified memory buffers.
                let copy_in = |rt: &Rt, buf: &Obj, data: *const u8, bytes: usize| {
                    if bytes > 0 {
                        std::ptr::copy_nonoverlapping(data, rt.buffer_contents(buf.ptr) as *mut u8, bytes);
                    }
                };
                copy_in(&self.rt, &self.acts[IDS], b.ids.as_ptr() as *const u8, t * 4);
                copy_in(&self.rt, &self.acts[TOK], tok.as_ptr() as *const u8, t * 8);
                copy_in(&self.rt, &self.acts[RES_OFF], res_off.as_ptr() as *const u8, (r + 1) * 4);
                copy_in(&self.rt, &self.acts[RES_TOK], res_tok.as_ptr() as *const u8, total_links * 4);
                copy_in(&self.rt, &self.acts[RES_W], res_w.as_ptr() as *const u8, total_links * 4);
                copy_in(&self.rt, &self.acts[PROT_RES], b.res.as_ptr() as *const u8, (p + 1) * 4);

                let w = self.width;
                let encode_embed = |enc: super::ffi::Id| {
                    let pr = EmbedParams { row0: 0, rows: t as u32, width: w as u32 };
                    self.rt.set_pipeline(enc, self.pipes[P_EMBED].ptr);
                    self.rt.set_buffer(enc, self.acts[IDS].ptr, 0, 0);
                    self.rt.set_buffer(enc, self.weights[self.embed_buf].ptr, 0, 1);
                    self.rt.set_buffer(enc, self.acts[X].ptr, 0, 2);
                    self.rt.set_bytes(enc, &pr, 3);
                    self.rt.dispatch(enc, MTLSize::new(w.div_ceil(64), t, 1), MTLSize::new(64, 1, 1));
                };
                let encode_norm = |enc: super::ffi::Id, x_buf: usize, gb_buf: usize, y_buf: usize, rows: usize, width: usize, eps: f32| {
                    let pr = NormParams { row0: 0, rows: rows as u32, width: width as u32, eps };
                    self.rt.set_pipeline(enc, self.pipes[P_NORM].ptr);
                    self.rt.set_buffer(enc, self.acts[x_buf].ptr, 0, 0);
                    self.rt.set_buffer(enc, self.weights[gb_buf].ptr, 0, 1);
                    self.rt.set_buffer(enc, self.acts[y_buf].ptr, 0, 2);
                    self.rt.set_bytes(enc, &pr, 3);
                    self.rt.dispatch(enc, MTLSize::new(1, rows, 1), MTLSize::new(256, 1, 1));
                };
                let encode_rotary = |enc: super::ffi::Id| {
                    let pr = RotaryParams { row0: 0, rows: t as u32, width: w as u32, pairs: (self.head_dim / 2) as u32 };
                    self.rt.set_pipeline(enc, self.pipes[P_ROTARY].ptr);
                    self.rt.set_buffer(enc, self.acts[QKV].ptr, 0, 0);
                    self.rt.set_buffer(enc, self.weights[self.rot_buf].ptr, 0, 1);
                    self.rt.set_buffer(enc, self.acts[TOK].ptr, 0, 2);
                    self.rt.set_bytes(enc, &pr, 3);
                    self.rt.dispatch(enc, MTLSize::new(w.div_ceil(64), t, 1), MTLSize::new(64, 1, 1));
                };
                let encode_attn = |enc: super::ffi::Id| {
                    let pr = AttentionParams { row0: 0, rows: t as u32, width4: (w / 4) as u32, hd4: (self.head_dim / 4) as u32 };
                    let tiled = !self.force_ref;
                    self.rt.set_pipeline(enc, self.pipes[if tiled { P_ATTN_TILED } else { P_ATTN }].ptr);
                    self.rt.set_buffer(enc, self.acts[QKV].ptr, 0, 0);
                    self.rt.set_buffer(enc, self.acts[TOK].ptr, 0, 1);
                    self.rt.set_buffer(enc, self.acts[CTX].ptr, 0, 2);
                    self.rt.set_bytes(enc, &pr, 3);
                    if tiled {
                        self.rt.dispatch(enc, MTLSize::new(self.heads, t.div_ceil(32), 1), MTLSize::new(32, 1, 1));
                    } else {
                        self.rt.dispatch(enc, MTLSize::new(self.heads, t.div_ceil(32), 1), MTLSize::new(1, 32, 1));
                    }
                };
                let encode_layer = |enc: super::ffi::Id, l: &LayerBufs| {
                    encode_norm(enc, X, l.ln1, H, t, w, self.eps);
                    self.encode_linear(enc, H, l.qkv, QKV, t, 0, true);
                    encode_rotary(enc);
                    encode_attn(enc);
                    self.encode_linear(enc, CTX, l.out, X, t, 2, true);
                    encode_norm(enc, X, l.ln2, H, t, w, self.eps);
                    self.encode_linear(enc, H, l.fc1, FFN, t, 1, true);
                    self.encode_linear(enc, FFN, l.fc2, X, t, 2, true);
                };
                let encode_tail = |enc: super::ffi::Id, separate_logits: bool| {
                    // final_ln -> blend -> pool -> head_ln (eps=1e-5) -> head_dense (erf-GELU) -> head_out -> sigmoid
                    encode_norm(enc, X, self.final_ln_buf, H, t, w, self.eps);
                    {
                        let pr = BlendParams { residues: r as u32, width: w as u32 };
                        self.rt.set_pipeline(enc, self.pipes[P_BLEND].ptr);
                        self.rt.set_buffer(enc, self.acts[H].ptr, 0, 0);
                        self.rt.set_buffer(enc, self.acts[RES_OFF].ptr, 0, 1);
                        self.rt.set_buffer(enc, self.acts[RES_TOK].ptr, 0, 2);
                        self.rt.set_buffer(enc, self.acts[RES_W].ptr, 0, 3);
                        self.rt.set_buffer(enc, self.acts[HB].ptr, 0, 4);
                        self.rt.set_bytes(enc, &pr, 5);
                        self.rt.dispatch(enc, MTLSize::new(w.div_ceil(64), r, 1), MTLSize::new(64, 1, 1));
                    }
                    {
                        let pr = PoolParams { proteins: p as u32, width: w as u32, pool_heads: self.pool_heads as u32 };
                        self.rt.set_pipeline(enc, self.pipes[P_POOL].ptr);
                        self.rt.set_buffer(enc, self.acts[HB].ptr, 0, 0);
                        self.rt.set_buffer(enc, self.acts[PROT_RES].ptr, 0, 1);
                        self.rt.set_buffer(enc, self.weights[self.pool_key_buf].ptr, 0, 2);
                        self.rt.set_buffer(enc, self.acts[POOLED].ptr, 0, 3);
                        self.rt.set_bytes(enc, &pr, 4);
                        self.rt.dispatch(enc, MTLSize::new(p, 1, 1), MTLSize::new(256, 1, 1));
                    }
                    encode_norm(enc, POOLED, self.head_ln_buf, HEAD_X, p, self.pooled_w, 1e-5);
                    // Keep the classification head in FP32 (`allow_simd = false`) for exact final scores!
                    self.encode_linear(enc, HEAD_X, self.head_dense, HEAD_H, p, 4, false);
                    if separate_logits {
                        self.encode_linear(enc, HEAD_H, self.head_out, LOGITS, p, 0, false);
                        let pr = SigmoidParams { count: (p * self.terms) as u32 };
                        self.rt.set_pipeline(enc, self.pipes[P_SIGMOID].ptr);
                        self.rt.set_buffer(enc, self.acts[LOGITS].ptr, 0, 0);
                        self.rt.set_buffer(enc, self.acts[SCORES].ptr, 0, 1);
                        self.rt.set_bytes(enc, &pr, 2);
                        self.rt.dispatch(enc, MTLSize::new((p * self.terms).div_ceil(256), 1, 1), MTLSize::new(256, 1, 1));
                    } else {
                        self.encode_linear(enc, HEAD_H, self.head_out, SCORES, p, 8, false);
                    }
                };

                let mut gpu_dt = 0.0;
                if tap.is_none() {
                    let _pool = self.rt.pool();
                    let mut cb = self.rt.command_buffer(self.queue.ptr)?;
                    let mut enc = self.rt.compute_encoder(cb)?;
                    encode_embed(enc);
                    let n_layers = self.layers.len();
                    for (li, l) in self.layers.iter().enumerate() {
                        encode_layer(enc, l);
                        // Commit every 6 layers so GUI STOP stays responsive and command buffers stay short.
                        if (li + 1) % 6 == 0 && li + 1 < n_layers {
                            self.rt.end_encoding(enc);
                            gpu_dt += self.rt.commit_and_wait(cb)?;
                            check_stop();
                            cb = self.rt.command_buffer(self.queue.ptr)?;
                            enc = self.rt.compute_encoder(cb)?;
                        }
                    }
                    encode_tail(enc, false);
                    self.rt.end_encoding(enc);
                    gpu_dt += self.rt.commit_and_wait(cb)?;
                } else {
                    let tap = tap.as_mut().unwrap();
                    let read_slice = |buf: usize, len: usize| -> &[f32] {
                        std::slice::from_raw_parts(self.rt.buffer_contents(self.acts[buf].ptr) as *const f32, len)
                    };
                    {
                        let _pool = self.rt.pool();
                        let cb = self.rt.command_buffer(self.queue.ptr)?;
                        let enc = self.rt.compute_encoder(cb)?;
                        encode_embed(enc);
                        self.rt.end_encoding(enc);
                        gpu_dt += self.rt.commit_and_wait(cb)?;
                        tap("emb", read_slice(X, t * w));
                    }
                    for (li, l) in self.layers.iter().enumerate() {
                        check_stop();
                        let _pool = self.rt.pool();
                        let cb = self.rt.command_buffer(self.queue.ptr)?;
                        let enc = self.rt.compute_encoder(cb)?;
                        encode_layer(enc, l);
                        self.rt.end_encoding(enc);
                        gpu_dt += self.rt.commit_and_wait(cb)?;
                        tap(&format!("layer{li:02}"), read_slice(X, t * w));
                    }
                    {
                        let _pool = self.rt.pool();
                        let cb = self.rt.command_buffer(self.queue.ptr)?;
                        let enc = self.rt.compute_encoder(cb)?;
                        encode_tail(enc, true);
                        self.rt.end_encoding(enc);
                        gpu_dt += self.rt.commit_and_wait(cb)?;
                        tap("final_ln", read_slice(H, t * w));
                        tap("pooled", read_slice(POOLED, p * self.pooled_w));
                        tap("logits", read_slice(LOGITS, p * self.terms));
                    }
                }
                self.gpu_time_total += gpu_dt;

                let scores = std::slice::from_raw_parts(self.rt.buffer_contents(self.acts[SCORES].ptr) as *const f32, p * self.terms).to_vec();
                let mut focuses = Vec::new();
                if let Some(m) = focus_model {
                    let hb = std::slice::from_raw_parts(self.rt.buffer_contents(self.acts[HB].ptr) as *const f32, r * w);
                    focuses.reserve(p);
                    for i in 0..p {
                        let a = b.res[i] as usize * w;
                        let z = b.res[i + 1] as usize * w;
                        focuses.push(crate::ops::focus(m, &hb[a..z]));
                    }
                }
                Ok((scores, focuses))
            }
        }
    }
}

#[cfg(target_os = "macos")]
pub use imp::{devices, Gpu};
