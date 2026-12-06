//! The CUDA backend: the whole pass, tokens to scores, on an NVIDIA card, as kernels/DESIGN.md lays it out. The
//! kernels are PTX text compiled from kernels/*.cu by `./dev.sh ptx` and embedded here; the driver's library is
//! opened at run time (cuda/ffi.rs). Weights stay int8 on the card (widened to FP16 before each use), activations are
//! FP16, sums FP32. A batch is whole proteins: every kernel of the pass is queued, and the one wait is the download
//! of the scores.
//!
//! Every CUDA failure is an Err(String): the caller falls back to another device or reports it.
#[path = "cuda/ffi.rs"]
mod ffi;

use crate::weights::{Linear, Model, Norm};
use ffi::*;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::time::Instant;

pub const BATCH_TOKENS: usize = 32768; // tokens per batch (a longer protein is a batch of its own)
pub const BATCH_PROTEINS: usize = 512; // proteins per batch at most
const SLACK: usize = 128; // spare rows after every FP16 matrix (DESIGN.md: kernels may read and write them)
const ALIGN: usize = 256; // of every pointer handed to a kernel

/// The entry points, in the order of DESIGN.md.
const ENTRIES: [&str; 8] = ["embed", "layernorm", "widen", "linear", "attention", "blend", "pool", "sigmoid"];
const EMBED: usize = 0;
const LAYERNORM: usize = 1;
const WIDEN: usize = 2;
const LINEAR: usize = 3;
const ATTENTION: usize = 4;
const BLEND: usize = 5;
const POOL: usize = 6;
const SIGMOID: usize = 7;

/// The two sets of PTX files: for compute capability 9.0 (H100), and for 8.0 and later.
const SETS: [&str; 2] = ["sm_90a", "sm_80"];

/// One kernel file of one set: its machine code (kernels/cubins.sh; for compute capability 9.0, resp. every 8.x) and
/// its PTX text (for every other card, and a driver that rejects the machine code).
struct Image {
    cubin: &'static [u8],
    ptx: &'static str,
}

macro_rules! image {
    ($name:literal, $set:literal) => {
        Image { cubin: include_bytes!(concat!("../kernels/cubin/", $name, "_", $set, ".cubin")),
                ptx: concat!(include_str!(concat!("../kernels/ptx/", $name, "_", $set, ".ptx")), "\0") }
    };
}
macro_rules! file {
    ($name:literal) => {
        ($name, [image!($name, "sm90a"), image!($name, "sm80")])
    };
}

/// The kernel source files (kernels/NAME.cu), each compiled for both sets and loaded as a module of its own when a
/// row of the set's table names it. File 0 is the reference kernels.
static FILES: [(&str, [Image; 2]); 5] = [file!("reference"), file!("rows"), file!("linear_mma"), file!("attention"), file!("linear_sm90")];

/// One implementation of an entry point: where it is and how it is launched. The grid is
/// (ceil(X / per.0), ceil(Y / per.1)) blocks of `block` threads, 1 in a dimension whose `per` is 0; X and Y are the
/// entry point's extents (DESIGN.md: tokens or rows; columns, outputs or heads).
#[derive(Clone, Copy)]
struct Kernel {
    file: usize,                 // index into FILES
    block: (u32, u32),           // threads per block
    shared: u32,                 // bytes of dynamic shared memory
    per: (u32, u32),             // X and Y covered by one block
    maps: bool,                  // the H100 multiply's launch (see LINEAR_SM90)
    tiled: bool,                 // attention over the batch's tile list: grid (tiles * heads, 1) (see ATTENTION_TILES)
    usable: fn(&[u32]) -> bool,  // on the call's sizes (the u32 arguments, in order); else the next kernel of the row runs
}

fn always(_: &[u32]) -> bool {
    true
}

const fn reference(block: (u32, u32), per: (u32, u32)) -> Kernel {
    Kernel { file: 0, block, shared: 0, per, maps: false, tiled: false, usable: always }
}

/// The reference kernel of every entry point (kernels/reference.cu).
const REFERENCE: [Kernel; 8] = [
    reference((8, 32), (8, 32)),   // embed: one thread per element
    reference((64, 1), (64, 0)),   // layernorm: one thread per row
    reference((256, 1), (256, 0)), // widen
    reference((8, 32), (8, 32)),   // linear: one thread per output element (a warp: 8 rows x 4 outputs)
    reference((16, 4), (16, 4)),   // attention: one thread per (token, head)
    reference((64, 1), (64, 0)),   // blend: one thread per residue row
    reference((1, 256), (1, 256)), // pool: one thread per output element
    reference((256, 1), (256, 0)), // sigmoid
];

/// An optimized kernel: FILES[file], blocks of `threads`, and the sizes it takes (`usable` sees the call's u32
/// arguments in the order of the signature).
const fn kernel(file: usize, threads: u32, per: (u32, u32), usable: fn(&[u32]) -> bool) -> Kernel {
    Kernel { file, block: (threads, 1), shared: 0, per, maps: false, tiled: false, usable }
}

/// linear(n, in, out, act) with `mma.sync` (kernels/linear_mma.cu), for every card; its grid must be exactly
/// (ceil(n / 128), ceil(out / 128)).
const LINEAR_MMA: Kernel = kernel(2, 128, (128, 128), |s| s[1] % 16 == 0 && s[2] % 16 == 0);

/// The H100's linear (kernels/linear_sm90.cu, `wgmma`): its header is the contract. `maps`: four tensor maps (X, Wt,
/// R, Y) follow the arguments of the signature, and the grid is one row of persistent blocks that share the tiles of
/// `per`, at most one block per multiprocessor. It takes in and out that are multiples of 16, the last tile of an
/// out that is not a multiple of 256 by a slow path: those calls (the head's last layer) are left to LINEAR_MMA.
const LINEAR_SM90: Kernel = Kernel { file: 4, block: (320, 1), shared: 217176, per: (128, 256), maps: true, tiled: false, usable: |s| s[1] % 16 == 0 && s[2] % 256 == 0 };

/// attention(T, S, W, heads) of kernels/attention.cu, heads of 64: one block per (tile, head) of the batch's tile list
/// (`attention_tiles`), so its grid is (tiles * heads, 1) whatever the extents of the call.
const ATTENTION_TILES: Kernel = Kernel { file: 3, block: (256, 1), shared: 0, per: (0, 0), maps: false, tiled: true, usable: |s| s[2] == 64 * s[3] };

/// Rows of query tokens per attention block (ATT_ROWS in kernels/attention.cu).
const ATTENTION_ROWS: u32 = 128;

/// The tile list of kernels/attention.cu for windows `win` (first token of each, then T): pairs (first token, rows).
/// A window of ATTENTION_ROWS tokens or more is cut from its first token into tiles of ATTENTION_ROWS rows (the last
/// one shorter); a run of consecutive shorter windows is packed into one tile while it fits. Ordered by the keys a
/// tile's block walks (the span of its windows), most first, so the long blocks start first and short ones fill in.
fn attention_tiles(win: &[u32]) -> Vec<u32> {
    let mut tiles: Vec<(u32, u32, u32)> = Vec::new(); // (keys, first token, rows)
    let mut i = 0;
    while i + 1 < win.len() {
        let a = win[i];
        if win[i + 1] - a >= ATTENTION_ROWS {
            let b = win[i + 1];
            tiles.extend((a..b).step_by(ATTENTION_ROWS as usize).map(|t| (b - a, t, (b - t).min(ATTENTION_ROWS))));
            i += 1;
        } else {
            let mut j = i + 1;
            while j + 1 < win.len() && win[j + 1] - a <= ATTENTION_ROWS {
                j += 1;
            }
            tiles.push((win[j] - a, a, win[j] - a));
            i = j;
        }
    }
    tiles.sort_by_key(|&(keys, t, _)| (std::cmp::Reverse(keys), t));
    tiles.iter().flat_map(|&(_, t, n)| [t, n]).collect()
}

/// In both sets: this kernel, else the reference kernel.
const fn both(k: Kernel, entry: usize) -> [[Kernel; 2]; 2] {
    [[k, REFERENCE[entry]]; 2]
}

/// THE KERNEL TABLE: per entry point, for the [sm_90a, sm_80] set, the kernel to run and the one to run when the
/// first refuses the call's sizes; the reference kernel takes what both refuse. The rows are those of
/// kernels/KERNELS.md. To switch an entry point to another kernel, add its source file to FILES and change the row
/// here (a file is loaded only in a set that names it). FINCH_CUDA_REF=1 (or a list of entry names) runs the
/// reference kernels throughout, for comparison.
const KERNELS: [[[Kernel; 2]; 2]; 8] = [
    both(kernel(1, 256, (8, 0), |s| s[1] % 8 == 0), EMBED),                                // embed(T, W)
    both(kernel(1, 256, (8, 0), |s| s[1] % 8 == 0), LAYERNORM),                            // layernorm(n, W)
    both(kernel(1, 256, (4096, 0), always), WIDEN),                                        // widen(n)
    [[LINEAR_SM90, LINEAR_MMA], [LINEAR_MMA, REFERENCE[LINEAR]]],
    both(ATTENTION_TILES, ATTENTION),                                                       // attention(T, S, W, heads): heads of 64
    both(kernel(1, 256, (64, 0), |s| s[2] % 8 == 0), BLEND),                               // blend(T, R, W)
    both(kernel(1, 320, (1, 0), |s| s[1] % 8 == 0 && s[1] <= 2560 && s[2] <= 4), POOL),    // pool(P, W, pool_heads)
    both(kernel(1, 256, (2048, 0), always), SIGMOID),                                      // sigmoid(n)
];

/// f32 -> the bits of the nearest FP16 number (ties to even, overflow to infinity), as the card converts.
pub fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let (sign, exp, man) = (((b >> 16) & 0x8000) as u16, ((b >> 23) & 0xff) as i32, b & 0x7f_ffff);
    // the upper `keep` bits of `m`, rounded to nearest even
    let round = |m: u32, drop: u32| (m >> drop) + (((m & ((1 << drop) - 1)) + ((m >> drop) & 1) > 1 << (drop - 1)) as u32);
    let e = exp - 112; // the FP16 exponent field
    if exp == 255 {
        sign | 0x7c00 | if man != 0 { 0x200 } else { 0 }
    } else if e >= 31 {
        sign | 0x7c00
    } else if e >= 1 {
        sign | (((e as u32) << 10) + round(man, 13)) as u16 // a carry out of the fraction raises the exponent
    } else if e >= -10 {
        sign | round(man | 0x80_0000, (14 - e) as u32) as u16 // subnormal
    } else {
        sign
    }
}

/// The value of FP16 bits.
pub fn f16_value(h: u16) -> f32 {
    let (exp, man) = ((h >> 10) as u32 & 31, h as u32 & 0x3ff);
    let v = match exp {
        0 => man as f32 * (1.0 / 16777216.0),
        31 => if man == 0 { f32::INFINITY } else { f32::NAN },
        _ => f32::from_bits((exp + 112) << 23 | man << 13),
    };
    if h & 0x8000 != 0 { -v } else { v }
}

struct Card {
    dev: i32,
    name: String,
    mem: usize,
    cc: (i32, i32), // compute capability
    sms: i32,       // multiprocessors
}

unsafe fn cards(f: &Fns) -> Result<Vec<Card>, String> {
    let mut n = 0;
    f.check((f.cuDeviceGetCount)(&mut n), "cuDeviceGetCount")?;
    let mut all = Vec::new();
    for i in 0..n {
        let (mut dev, mut name, mut mem, mut cc, mut sms) = (0, [0u8; 128], 0usize, (0, 0), 0);
        f.check((f.cuDeviceGet)(&mut dev, i), "cuDeviceGet")?;
        f.check((f.cuDeviceGetName)(name.as_mut_ptr() as _, 127, dev), "cuDeviceGetName")?;
        f.check((f.cuDeviceTotalMem_v2)(&mut mem, dev), "cuDeviceTotalMem")?;
        f.check((f.cuDeviceGetAttribute)(&mut cc.0, ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "cuDeviceGetAttribute")?;
        f.check((f.cuDeviceGetAttribute)(&mut cc.1, ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "cuDeviceGetAttribute")?;
        f.check((f.cuDeviceGetAttribute)(&mut sms, ATTRIBUTE_MULTIPROCESSOR_COUNT, dev), "cuDeviceGetAttribute")?;
        let end = name.iter().position(|&b| b == 0).unwrap_or(0);
        all.push(Card { dev, name: String::from_utf8_lossy(&name[..end]).into_owned(), mem, cc, sms });
    }
    Ok(all)
}

/// The CUDA devices on this computer (for `finch info`): "index: name (memory, compute capability)", and the CUDA
/// version the driver implements. Err: why there is none.
pub fn devices() -> Result<(Vec<String>, String), String> {
    let f = Fns::open()?;
    // SAFETY: the driver is initialized; these calls only read
    unsafe {
        let mut v = 0;
        f.check((f.cuDriverGetVersion)(&mut v), "cuDriverGetVersion")?;
        let list = cards(&f)?.iter().enumerate().map(|(i, c)| format!("{i}: {} ({:.1} GB, compute capability {}.{})", c.name,
            c.mem as f64 / (1u64 << 30) as f64, c.cc.0, c.cc.1)).collect();
        Ok((list, format!("driver implements CUDA {}.{}", v / 1000, v % 1000 / 10)))
    }
}

/// The cards for several at once (gpus.rs): (index, name, compute capability), best first: as `Gpu::open` picks one
/// (highest compute capability, then most memory, then the lowest index). Err: why there is none.
pub fn order() -> Result<Vec<(usize, String, (i32, i32))>, String> {
    let f = Fns::open()?;
    // SAFETY: the driver is initialized; these calls only read
    let all = unsafe { cards(&f)? };
    let mut list: Vec<usize> = (0..all.len()).collect();
    list.sort_by_key(|&i| std::cmp::Reverse((all[i].cc, all[i].mem, std::cmp::Reverse(i))));
    Ok(list.into_iter().map(|i| (i, all[i].name.clone(), all[i].cc)).collect())
}

/// A context on one card: it owns everything allocated through it (the driver frees it all with the context).
struct Ctx {
    f: Fns,
    ctx: Ptr,
}

impl Drop for Ctx {
    fn drop(&mut self) {
        // SAFETY: the context was created by cuCtxCreate and is destroyed once
        unsafe { (self.f.cuCtxDestroy_v2)(self.ctx) };
    }
}

impl Ctx {
    unsafe fn make_current(&self) -> Result<(), String> {
        self.f.check((self.f.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent")
    }
    unsafe fn alloc(&self, bytes: usize) -> Result<DevPtr, String> {
        let mut p = 0;
        self.f.check((self.f.cuMemAlloc_v2)(&mut p, bytes.max(1)), "cuMemAlloc").map_err(|e| format!("{e} ({} MB asked)", bytes >> 20))?;
        if p % ALIGN as u64 != 0 {
            let _ = (self.f.cuMemFree_v2)(p);
            return Err("cuMemAlloc: memory that is not aligned to 256 bytes".into()); // the kernels are promised it
        }
        Ok(p)
    }
    unsafe fn upload<T: Copy>(&self, to: DevPtr, data: &[T]) -> Result<(), String> {
        self.f.check((self.f.cuMemcpyHtoD_v2)(to, data.as_ptr() as _, std::mem::size_of_val(data)), "cuMemcpyHtoD")
    }
    /// `n` values from the card; waits for the kernels queued before.
    unsafe fn download<T: Copy + Default>(&self, from: DevPtr, n: usize) -> Result<Vec<T>, String> {
        let mut out = vec![T::default(); n];
        self.f.check((self.f.cuMemcpyDtoH_v2)(out.as_mut_ptr() as _, from, n * std::mem::size_of::<T>()), "cuMemcpyDtoH")?;
        Ok(out)
    }
    /// Makes memory for the blob, zeroed, and copies each of its arrays there straight from where it is (the int8
    /// matrices: from the mapped weights file); the address of the blob.
    unsafe fn store(&self, blob: &Blob) -> Result<DevPtr, String> {
        let p = self.alloc(blob.len)?;
        self.f.check((self.f.cuMemsetD8_v2)(p, 0, blob.len), "cuMemsetD8")?;
        for &(at, data) in &blob.parts {
            self.upload(p + at as u64, data)?;
        }
        Ok(p)
    }
}

/// Arrays laid out for one allocation, each at a multiple of ALIGN; the arrays themselves are not copied here.
struct Blob<'a> {
    len: usize,
    parts: Vec<(usize, &'a [u8])>,
}

impl<'a> Blob<'a> {
    fn new() -> Blob<'a> {
        Blob { len: 0, parts: Vec::new() }
    }
    /// Places the array, followed by `zeros` zero bytes; its offset.
    fn add_padded<T: Copy>(&mut self, data: &'a [T], zeros: usize) -> u64 {
        let at = self.len;
        // SAFETY: plain numbers viewed as bytes
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) };
        if !bytes.is_empty() {
            self.parts.push((at, bytes));
        }
        self.len = (at + bytes.len() + zeros).next_multiple_of(ALIGN);
        at as u64
    }
    fn add<T: Copy>(&mut self, data: &'a [T]) -> u64 {
        self.add_padded(data, 0)
    }
    fn linear(&mut self, l: &'a Linear) -> Lin {
        Lin { w: self.add(&l.w[..]), scale: self.add(&l.scale), bias: self.add(&l.bias), n_in: l.n_in as u32, n_out: l.n_out as u32, w16: 0 }
    }
    /// The linear layer with `extra` zero rows after its outputs.
    fn linear_padded(&mut self, l: &'a Linear, extra: usize) -> Lin {
        Lin { w: self.add_padded(&l.w[..], extra * l.n_in), scale: self.add_padded(&l.scale, 4 * extra), bias: self.add_padded(&l.bias, 4 * extra),
              n_in: l.n_in as u32, n_out: (l.n_out + extra) as u32, w16: 0 }
    }
    fn norm(&mut self, n: &'a Norm) -> Nrm {
        Nrm { gain: self.add(&n.gain), bias: self.add(&n.bias) }
    }
}

/// A linear layer on the card: int8 weights (n_out, n_in), f32 scale and bias. (Offsets in a Blob until `at`.)
/// `w16`: the weights widened to FP16 once, when the card has room for all of them (`Gpu::resident`); else 0 and
/// they are widened into the scratch `Gpu::w16` before every use.
#[derive(Clone, Copy)]
struct Lin {
    w: DevPtr,
    scale: DevPtr,
    bias: DevPtr,
    n_in: u32,
    n_out: u32,
    w16: DevPtr,
}

#[derive(Clone, Copy)]
struct Nrm {
    gain: DevPtr,
    bias: DevPtr,
}

impl Lin {
    fn at(self, base: DevPtr) -> Lin {
        Lin { w: self.w + base, scale: self.scale + base, bias: self.bias + base, ..self }
    }
}

impl Nrm {
    fn at(self, base: DevPtr) -> Nrm {
        Nrm { gain: self.gain + base, bias: self.bias + base }
    }
}

#[derive(Clone, Copy)]
struct Layer {
    ln1: Nrm,
    qkv: Lin,
    out: Lin,
    ln2: Nrm,
    fc1: Lin,
    fc2: Lin,
}

/// The inputs of one pass (DESIGN.md, "Data on the card"): whole proteins, their windows concatenated.
pub struct Batch {
    pub ids: Vec<u32>,     // token ids: every window as <cls> residues <eos>
    pub pos: Vec<u16>,     // position of each token in its window
    pub win: Vec<u32>,     // first token of each window
    pub tok_res: Vec<u32>, // residue row each token blends into
    pub tok_w: Vec<f32>,   // ... and its weight (cls, eos: 0)
    pub res: Vec<u32>,     // first residue row of each protein, and the number of rows
}

impl Batch {
    pub fn new() -> Batch {
        Batch { ids: Vec::new(), pos: Vec::new(), win: Vec::new(), tok_res: Vec::new(), tok_w: Vec::new(), res: vec![0] }
    }
    /// Adds a protein: its residues' tokens, and its windows as (first residue, blend weight of each of the window's
    /// residues).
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
    /// The batch of proteins `range` of this one alone, as `add` would have made it (gpus.rs halves a batch that
    /// does not fit on a card). A window belongs to the protein whose residue rows hold its first token's row.
    pub fn part(&self, range: std::ops::Range<usize>) -> Batch {
        let (r0, r1) = (self.res[range.start], self.res[range.end]);
        let mut b = Batch::new();
        let mut tokens = None::<(usize, usize)>; // the part's tokens: its windows are consecutive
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

// the buffers of a pass, in the order of `sizes`
const IDS: usize = 0;
const POS: usize = 1;
const WIN: usize = 2;
const TOK_RES: usize = 3;
const TOK_W: usize = 4;
const RES: usize = 5;
const H: usize = 6;
const X: usize = 7;
const QKV: usize = 8;
const CTX: usize = 9;
const FF: usize = 10;
const HB: usize = 11;
const POOLED: usize = 12;
const NORMED: usize = 13;
const HIDDEN: usize = 14;
const LOGITS: usize = 15;
const SCORES: usize = 16;
const TILES: usize = 17;

/// Per-slot buffers (input metadata + downloaded scores): double-buffered across the two pipeline slots.
const SLOT_BUFS: [usize; 8] = [IDS, POS, WIN, TOK_RES, TOK_W, RES, SCORES, TILES];
/// Single-buffered compute activation buffers: only one batch executes on `compute_stream` at a time.
const WORK_BUFS: std::ops::RangeInclusive<usize> = H..=LOGITS;

struct Stream {
    ptr: Ptr,
    destroy: unsafe extern "system" fn(Ptr) -> CuResult,
}

impl Stream {
    unsafe fn new(f: &Fns) -> Result<Self, String> {
        let mut ptr = null_mut();
        f.check((f.cuStreamCreate)(&mut ptr, STREAM_NON_BLOCKING), "cuStreamCreate")?;
        Ok(Self { ptr, destroy: f.cuStreamDestroy_v2 })
    }
    unsafe fn sync(&self, f: &Fns, what: &str) -> Result<(), String> {
        f.check((f.cuStreamSynchronize)(self.ptr), what)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: stream was created by cuStreamCreate and Gpu::drop synchronized it before dropping
            unsafe { (self.destroy)(self.ptr) };
            self.ptr = null_mut();
        }
    }
}

struct Event {
    ptr: Ptr,
    destroy: unsafe extern "system" fn(Ptr) -> CuResult,
}

impl Event {
    unsafe fn new(f: &Fns) -> Result<Self, String> {
        let mut ptr = null_mut();
        f.check((f.cuEventCreate)(&mut ptr, EVENT_DISABLE_TIMING), "cuEventCreate")?;
        Ok(Self { ptr, destroy: f.cuEventDestroy_v2 })
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: event was created by cuEventCreate and Gpu::drop synchronized streams before dropping
            unsafe { (self.destroy)(self.ptr) };
            self.ptr = null_mut();
        }
    }
}

/// Page-locked host memory for asynchronous H2D / D2H transfers.
struct Pinned<T> {
    ptr: *mut T,
    cap: usize,
    free: unsafe extern "system" fn(*mut c_void) -> CuResult,
}

impl<T: Copy> Pinned<T> {
    fn empty(free: unsafe extern "system" fn(*mut c_void) -> CuResult) -> Self {
        Self { ptr: null_mut(), cap: 0, free }
    }
    /// Ensures capacity of at least `need` elements; caller must synchronize streams before calling.
    unsafe fn reserve(&mut self, f: &Fns, need: usize) -> Result<(), String> {
        if need <= self.cap {
            return Ok(());
        }
        let mut p: *mut c_void = null_mut();
        let bytes = (need * std::mem::size_of::<T>()).max(1);
        f.check((f.cuMemHostAlloc)(&mut p, bytes, MEMHOSTALLOC_PORTABLE), "cuMemHostAlloc")
            .map_err(|e| format!("{e} ({} MB asked)", bytes >> 20))?;
        if !self.ptr.is_null() {
            std::ptr::copy_nonoverlapping(self.ptr, p as *mut T, self.cap);
            let _ = (self.free)(self.ptr as *mut c_void);
        }
        self.ptr = p as *mut T;
        self.cap = need;
        Ok(())
    }
    unsafe fn copy_from(&mut self, src: &[T]) -> *const c_void {
        if !src.is_empty() {
            assert!(src.len() <= self.cap);
            std::slice::from_raw_parts_mut(self.ptr, src.len()).copy_from_slice(src);
        }
        self.ptr as *const c_void
    }
    unsafe fn slice(&self, len: usize) -> &[T] {
        if len == 0 {
            &[]
        } else {
            assert!(len <= self.cap);
            std::slice::from_raw_parts(self.ptr, len)
        }
    }
}

impl<T> Drop for Pinned<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated by cuMemHostAlloc and streams are synchronized before dropping
            unsafe { (self.free)(self.ptr as *mut c_void) };
            self.ptr = null_mut();
            self.cap = 0;
        }
    }
}

struct Slot {
    dev: [DevPtr; 8],
    h_ids: Pinned<u32>,
    h_pos: Pinned<u16>,
    h_win: Pinned<u32>,
    h_tok_res: Pinned<u32>,
    h_tok_w: Pinned<f32>,
    h_res: Pinned<u32>,
    h_scores: Pinned<f32>,
    h_tiles: Pinned<u32>,
    h2d_done: Event,
    compute_done: Event,
    d2h_done: Event,
    in_flight: bool,
}

impl Slot {
    unsafe fn new(f: &Fns) -> Result<Self, String> {
        Ok(Self {
            dev: [0; 8],
            h_ids: Pinned::empty(f.cuMemFreeHost),
            h_pos: Pinned::empty(f.cuMemFreeHost),
            h_win: Pinned::empty(f.cuMemFreeHost),
            h_tok_res: Pinned::empty(f.cuMemFreeHost),
            h_tok_w: Pinned::empty(f.cuMemFreeHost),
            h_res: Pinned::empty(f.cuMemFreeHost),
            h_scores: Pinned::empty(f.cuMemFreeHost),
            h_tiles: Pinned::empty(f.cuMemFreeHost),
            h2d_done: Event::new(f)?,
            compute_done: Event::new(f)?,
            d2h_done: Event::new(f)?,
            in_flight: false,
        })
    }
    unsafe fn reserve_host(&mut self, f: &Fns, t: usize, p: usize, terms16: usize) -> Result<(), String> {
        self.h_ids.reserve(f, t)?;
        self.h_pos.reserve(f, t)?;
        self.h_win.reserve(f, t + 1)?;
        self.h_tok_res.reserve(f, t)?;
        self.h_tok_w.reserve(f, t)?;
        self.h_res.reserve(f, p + 1)?;
        self.h_scores.reserve(f, p * terms16)?;
        self.h_tiles.reserve(f, 2 * t)?;
        Ok(())
    }
}

/// An asynchronous GPU pass started by `Gpu::begin` and completed by `Gpu::finish`.
pub struct Pending {
    slot: usize,
    proteins: usize,
}

pub struct Gpu {
    pub name: String,
    pub startup: String, // how long the driver and its context, the kernels, and the weights took
    kernels: [[(Kernel, Ptr); 3]; 8], // per entry point: the table's two kernels in the loaded set, the reference kernel
    sms: u32,             // the card's multiprocessors
    force: [bool; 8],     // FINCH_CUDA_REF: run the reference kernel
    width: usize,
    ffn: usize,
    heads: usize,
    pool_heads: usize,
    vocab: usize,
    terms: usize,
    eps: f32,
    table: DevPtr, // embeddings, FP16
    cos: DevPtr,
    sin: DevPtr,
    key: DevPtr,
    layers: Vec<Layer>,
    final_ln: Nrm,
    head_ln: Nrm,
    head_dense: Lin,
    head_out: Lin,    // its outputs padded to a multiple of 16
    w16: DevPtr,      // one layer's weights widened to FP16
    bufs: [DevPtr; 18],
    tiles: usize,        // tiles of the present batch's attention (attention_tiles)
    cap: (usize, usize), // tokens and proteins the buffers hold
    free: usize,         // bytes of card memory left after the weights
    timers: bool,
    times: [f64; 10],    // with timers: seconds per entry point, then uploads, downloads
    calls: [[u32; 3]; 8], // launches of each of `kernels`
    // Double-buffered stream/slot resources: dropped BEFORE `c: Ctx`!
    slots: [Slot; 2],
    next_slot: usize,
    h2d_stream: Stream,
    compute_stream: Stream,
    d2h_stream: Stream,
    c: Ctx,
}

enum Pick<'a> {
    Best,
    Index(usize),
    Text(&'a str),
}

impl Gpu {
    /// Opens a card and uploads the weights. `pick`: None = the card with the highest compute capability (then the
    /// most memory); Some(text) = the card with that index, or whose name contains the text.
    pub fn open(m: &Model, pick: Option<&str>) -> Result<Gpu, String> {
        Self::open_pick(m, match pick { None => Pick::Best, Some(t) => Pick::Text(t) })
    }

    /// Opens the card with exact CUDA index `index` (never falls back to substring-matching card names).
    pub fn open_index(m: &Model, index: usize) -> Result<Gpu, String> {
        Self::open_pick(m, Pick::Index(index))
    }

    fn open_pick(m: &Model, pick: Pick<'_>) -> Result<Gpu, String> {
        let (w, hd) = (m.width, m.head_dim);
        let sizes = [w, m.ffn, m.head_dense.n_out, m.head_dense.n_in];
        if w == 0 || m.ffn == 0 || m.terms.is_empty() || m.embed.is_empty() || m.embed.len() % w != 0
            || sizes.iter().any(|s| s % 16 != 0) || hd == 0 || hd % 2 != 0 || hd > 64
            || m.heads * hd != w || m.cos.len() != 1024 * hd / 2 || m.window + 2 > 1024
        {
            return Err("the CUDA backend needs layer widths that are multiples of 16 and a head size of 64 at most".into());
        }
        let timers = std::env::var_os("FINCH_TIMERS").is_some();
        let start = Instant::now();
        let f = Fns::open()?;
        // SAFETY: the driver is called as cuda.h documents; `c` owns the context and everything in it, and all calls
        // are made on this thread, where the new context is current
        unsafe {
            let mut all = cards(&f)?;
            let index = match pick {
                Pick::Index(i) => (i < all.len()).then_some(i).ok_or_else(|| format!("no CUDA device at index {i}"))?,
                Pick::Text(text) => {
                    let lower = text.to_lowercase();
                    text.parse().ok().filter(|&i: &usize| i < all.len()).or_else(|| all.iter().position(|c| c.name.to_lowercase().contains(&lower)))
                        .ok_or_else(|| format!("no CUDA device matches {text}"))?
                }
                Pick::Best => (0..all.len()).max_by_key(|&i| (all[i].cc, all[i].mem, std::cmp::Reverse(i))).ok_or("no CUDA device on this computer")?,
            };
            let card = all.swap_remove(index);
            let mut ctx = null_mut();
            f.check((f.cuCtxCreate_v2)(&mut ctx, if timers { CTX_SCHED_SPIN } else { CTX_SCHED_BLOCKING_SYNC }, card.dev), "cuCtxCreate")?;
            let c = Ctx { f, ctx };

            // the kernels: the set for this card first, then the other one, each as a whole
            let (context, start) = (start.elapsed().as_secs_f64(), Instant::now());
            let order = match std::env::var("FINCH_CUDA_SET").ok().and_then(|s| SETS.iter().position(|&n| n == s)) {
                Some(set) => vec![set],
                None => if card.cc == (9, 0) { vec![0, 1] } else { vec![1, 0] },
            };
            let (mut loaded, mut errors) = (None, Vec::new());
            for set in order {
                match load(&c, set, card.cc) {
                    Ok(funcs) => {
                        loaded = Some((set, funcs));
                        break;
                    }
                    Err(e) => errors.push(e),
                }
            }
            let (set, funcs) = loaded.ok_or_else(|| format!("{}: {}", card.name, errors.join("; ")))?;
            let (kernels, start) = (start.elapsed().as_secs_f64(), Instant::now());
            let refs = std::env::var("FINCH_CUDA_REF").unwrap_or_default();
            let force = std::array::from_fn(|e| refs == "1" || refs.split(',').any(|n| n == ENTRIES[e]));

            // the weights: model-wide tables in one allocation, then one per layer, then the head
            let embed: Vec<u16> = m.embed.iter().map(|&x| f16_bits(x)).collect();
            let mut blob = Blob::new();
            let (table, cos, sin, key) = (blob.add(&embed), blob.add(&m.cos), blob.add(&m.sin), blob.add(&m.pool));
            let (final_ln, head_ln) = (blob.norm(&m.final_ln), blob.norm(&m.head_ln));
            let base = c.store(&blob)?;
            let mut layers = Vec::new();
            for l in &m.layers {
                let mut blob = Blob::new();
                let layer = (blob.norm(&l.ln1), blob.linear(&l.qkv), blob.linear(&l.out), blob.norm(&l.ln2), blob.linear(&l.fc1), blob.linear(&l.fc2));
                let at = c.store(&blob)?;
                layers.push(Layer { ln1: layer.0.at(at), qkv: layer.1.at(at), out: layer.2.at(at), ln2: layer.3.at(at), fc1: layer.4.at(at), fc2: layer.5.at(at) });
            }
            // the last layer's outputs padded to a multiple of 16 with zero rows (their logits are 0, and dropped)
            let terms = m.terms.len();
            let extra = terms.next_multiple_of(16) - terms;
            let mut blob = Blob::new();
            let head = (blob.linear(&m.head_dense), blob.linear_padded(&m.head_out, extra));
            let at = c.store(&blob)?;
            let widest = m.layers.iter().flat_map(|l| [&l.qkv, &l.out, &l.fc1, &l.fc2]).map(|l| (l.n_out + SLACK) * l.n_in)
                .chain([(m.head_dense.n_out + SLACK) * m.head_dense.n_in, (terms + extra + SLACK) * m.head_out.n_in]).max().unwrap_or(0);
            let w16 = c.alloc(2 * widest)?;
            let (mut free, mut total) = (0, 0);
            c.f.check((c.f.cuMemGetInfo_v2)(&mut free, &mut total), "cuMemGetInfo")?;
            if std::env::var_os("FINCH_DEBUG").is_some() {
                eprintln!("{}: kernels {}, {} MB of {} MB free after the weights", card.name, SETS[set], free >> 20, total >> 20);
            }
            let startup = format!("driver and context {context:.2} s, kernels {kernels:.2} s, weights to the card {:.2} s", start.elapsed().as_secs_f64());
            let h2d_stream = Stream::new(&c.f)?;
            let compute_stream = Stream::new(&c.f)?;
            let d2h_stream = Stream::new(&c.f)?;
            let slots = [Slot::new(&c.f)?, Slot::new(&c.f)?];
            let mut g = Gpu { name: format!("{} (CUDA)", card.name), startup, kernels: funcs, sms: card.sms.max(1) as u32, force, width: w, ffn: m.ffn, heads: m.heads,
                pool_heads: m.pool_heads, vocab: m.embed.len() / w, terms, eps: m.eps, table: base + table, cos: base + cos, sin: base + sin,
                key: base + key, layers, final_ln: final_ln.at(base), head_ln: head_ln.at(base), head_dense: head.0.at(at), head_out: head.1.at(at),
                w16, bufs: [0; 18], tiles: 0, cap: (0, 0), free, timers, times: [0.0; 10], calls: [[0; 3]; 8],
                slots, next_slot: 0, h2d_stream, compute_stream, d2h_stream, c };
            g.resident(total)?;
            g.reserve(g.batch_tokens(), 64)?;
            Ok(g)
        }
    }

    /// Keeps every linear layer's weights on the card as FP16 (widened once, here) when they fit with room to spare:
    /// the full batch's buffers and a margin (1 GB, a tenth of the card or the buffers again, whichever is most) must
    /// remain free.
    /// Otherwise (small cards, FINCH_CUDA_RESIDENT=0) the weights are widened into `w16` before every use.
    unsafe fn resident(&mut self, total: usize) -> Result<(), String> {
        let bytes = |l: &Lin| (2 * (l.n_out as usize + SLACK) * l.n_in as usize).next_multiple_of(ALIGN);
        let lins: Vec<Lin> = self.layers.iter().flat_map(|l| [l.qkv, l.out, l.fc1, l.fc2]).chain([self.head_dense, self.head_out]).collect();
        let need: usize = lins.iter().map(bytes).sum();
        let buffers: usize = self.total_buffer_bytes(BATCH_TOKENS, BATCH_PROTEINS);
        // batch_tokens() takes half of what is free afterwards: the margin is at least the buffers, so the batch stays whole
        let margin = (1usize << 30).max(total / 10).max(buffers);
        let wanted = std::env::var("FINCH_CUDA_RESIDENT").map_or(true, |v| v != "0");
        let fits = need + buffers + margin <= self.free;
        if std::env::var_os("FINCH_DEBUG").is_some() {
            eprintln!("FP16 weights: {} MB, {} (free {} MB, batch buffers {} MB, margin {} MB)", need >> 20,
                if wanted && fits { "kept on the card" } else { "widened before every use" }, self.free >> 20, buffers >> 20, margin >> 20);
        }
        if !(wanted && fits) {
            return Ok(());
        }
        let mut at = self.c.alloc(need)?;
        let mut all: Vec<&mut Lin> = self.layers.iter_mut().flat_map(|l| [&mut l.qkv, &mut l.out, &mut l.fc1, &mut l.fc2]).collect();
        all.push(&mut self.head_dense);
        all.push(&mut self.head_out);
        for l in all {
            l.w16 = at;
            at += bytes(l) as u64;
        }
        let lins: Vec<Lin> = self.layers.iter().flat_map(|l| [l.qkv, l.out, l.fc1, l.fc2]).chain([self.head_dense, self.head_out]).collect();
        for l in lins {
            let n = (l.n_out * l.n_in) as usize;
            self.launch(WIDEN, n, 1, &[l.w, l.w16], &[n as u32], None)?;
        }
        self.compute_stream.sync(&self.c.f, "widen")?;
        if self.w16 != 0 {
            let _ = (self.c.f.cuMemFree_v2)(self.w16);
            self.w16 = 0;
        }
        (self.times, self.calls) = ([0.0; 10], [[0; 3]; 8]); // start-up work: not booked with the passes
        let (mut free, mut all) = (0, 0);
        self.c.f.check((self.c.f.cuMemGetInfo_v2)(&mut free, &mut all), "cuMemGetInfo")?;
        self.free = free;
        Ok(())
    }

    /// Bytes of each buffer of a pass of `t` tokens and `p` proteins, in the order of the buffer constants.
    fn sizes(&self, t: usize, p: usize) -> [usize; 18] {
        let (w, e, terms) = (self.width, (1 + self.pool_heads) * self.width, self.head_out.n_out as usize);
        let rows = |n: usize, cols: usize| 2 * (n + SLACK) * cols;
        [4 * t, 2 * t, 4 * (t + 1), 4 * t, 4 * t, 4 * (p + 1), rows(t, w), rows(t, w), rows(t, 3 * w), rows(t, w), rows(t, self.ffn), rows(t, w),
         rows(p, e), rows(p, e), rows(p, self.head_dense.n_out as usize), rows(p, terms), 4 * p * terms, 8 * t]
    }

    /// Total device buffer bytes allocated for capacity `(t, p)` (single-buffered work buffers + 2 double-buffered slots).
    fn total_buffer_bytes(&self, t: usize, p: usize) -> usize {
        let sz = self.sizes(t, p);
        let work: usize = WORK_BUFS.map(|i| sz[i]).sum();
        let slot: usize = SLOT_BUFS.iter().map(|&i| sz[i]).sum();
        work + 2 * slot
    }

    /// Tokens per batch: BATCH_TOKENS, or what half of the card's free memory holds (a window at least).
    pub fn batch_tokens(&self) -> usize {
        let per_token = self.total_buffer_bytes(1024, 0) / 1024;
        (self.free / 2 / per_token).clamp(1024, BATCH_TOKENS)
    }

    /// Synchronizes all streams so no GPU work touches host or device buffers.
    unsafe fn sync_all(&mut self) -> Result<(), String> {
        let r1 = self.h2d_stream.sync(&self.c.f, "cuStreamSynchronize");
        let r2 = self.compute_stream.sync(&self.c.f, "cuStreamSynchronize");
        let r3 = self.d2h_stream.sync(&self.c.f, "cuStreamSynchronize");
        self.slots[0].in_flight = false;
        self.slots[1].in_flight = false;
        r1?;
        r2?;
        r3
    }

    unsafe fn free_device_bufs(&mut self, check: bool) -> Result<(), String> {
        for ptr in self.bufs[WORK_BUFS].iter_mut().chain(self.slots.iter_mut().flat_map(|s| s.dev.iter_mut())) {
            let p = std::mem::replace(ptr, 0);
            if p != 0 {
                let r = (self.c.f.cuMemFree_v2)(p);
                if check {
                    self.c.f.check(r, "cuMemFree")?;
                }
            }
        }
        Ok(())
    }

    /// Makes the buffers hold `t` tokens and `p` proteins. Synchronizes all streams before freeing device memory.
    unsafe fn reserve(&mut self, t: usize, p: usize) -> Result<(), String> {
        if t > self.cap.0 || p > self.cap.1 {
            self.sync_all()?;
            let old_cap = self.cap;
            self.cap = (0, 0);
            self.free_device_bufs(true)?;
            let cap = (t.max(old_cap.0), p.max(old_cap.1));
            let sz = self.sizes(cap.0, cap.1);
            let res: Result<(), String> = (|| {
                for i in WORK_BUFS {
                    self.bufs[i] = self.c.alloc(sz[i])?;
                }
                for slot in &mut self.slots {
                    for (k, &idx) in SLOT_BUFS.iter().enumerate() {
                        slot.dev[k] = self.c.alloc(sz[idx])?;
                    }
                }
                let terms16 = self.head_out.n_out as usize;
                for slot in &mut self.slots {
                    slot.reserve_host(&self.c.f, cap.0, cap.1, terms16)?;
                }
                Ok(())
            })();
            if let Err(e) = res {
                let _ = self.free_device_bufs(false);
                return Err(e);
            }
            self.cap = cap;
        }
        Ok(())
    }

    fn slot_ptrs(&self, slot: usize) -> [DevPtr; 18] {
        let mut ptrs = self.bufs;
        for (k, &idx) in SLOT_BUFS.iter().enumerate() {
            ptrs[idx] = self.slots[slot].dev[k];
        }
        ptrs
    }

    /// Queues entry point `e` over the extents (x, y) on `compute_stream` with these arguments: the pointers, then
    /// the sizes, then layernorm's eps, as in DESIGN.md. With timers it waits for the kernel and books its time.
    unsafe fn launch(&mut self, e: usize, x: usize, y: usize, pointers: &[DevPtr], sizes: &[u32], eps: Option<f32>) -> Result<(), String> {
        let which = if self.force[e] { 2 } else { (0..2).find(|&i| (self.kernels[e][i].0.usable)(sizes)).unwrap_or(2) };
        let (k, func) = self.kernels[e][which];
        self.calls[e][which] += 1;
        let blocks = |n: usize, per: u32| if per == 0 { 1 } else { n.div_ceil(per as usize).max(1) as u32 };
        let mut grid = if k.tiled { ((self.tiles * y) as u32, 1) } else { (blocks(x, k.per.0), blocks(y, k.per.1)) };
        // every argument in a 64-bit slot: the driver reads as many bytes as the kernel's parameter has (little-endian)
        let mut slots: Vec<u64> = pointers.iter().copied().chain(sizes.iter().map(|&s| s as u64)).chain(eps.map(|x| x.to_bits() as u64)).collect();
        let mut args: Vec<*mut c_void> = slots.iter_mut().map(|s| s as *mut u64 as *mut c_void).collect();
        let start = Instant::now();
        let mut maps = [TMap([0; 16]); 4];
        if k.maps {
            // linear_sm90.cu: X, Wt, R and Y as tensor maps of (address, rows, row length), with the rows a copy takes
            // the fewest blocks that leave no block more tiles than one block per multiprocessor would
            let tiles = grid.0 * grid.1;
            grid = (tiles.div_ceil(tiles.div_ceil(self.sms)), 1);
            let (n, n_in, n_out) = (sizes[0] as u64, sizes[1] as u64, sizes[2] as u64);
            let tensors = [(pointers[0], n, n_in, 128u32), (pointers[1], n_out, n_in, 256), (pointers[4], n, n_out, 64), (pointers[5], n, n_out, 64)];
            for (map, (address, rows, cols, box_rows)) in maps.iter_mut().zip(tensors) {
                if address != 0 {
                    let r = (self.c.f.cuTensorMapEncodeTiled)(map, TENSOR_MAP_DATA_TYPE_FLOAT16, 2, address as *mut c_void, [cols, rows].as_ptr(), [2 * cols].as_ptr(),
                        [64, box_rows].as_ptr(), [1u32, 1].as_ptr(), 0, TENSOR_MAP_SWIZZLE_128B, 0, 0);
                    self.c.f.check(r, "cuTensorMapEncodeTiled")?;
                }
                args.push(map as *mut TMap as *mut c_void); // passed by value: the driver copies the 128 bytes
            }
        }
        let r = (self.c.f.cuLaunchKernel)(func, grid.0, grid.1, 1, k.block.0, k.block.1, 1, k.shared, self.compute_stream.ptr, args.as_mut_ptr(), null_mut());
        self.c.f.check(r, ENTRIES[e])?;
        if self.timers {
            self.compute_stream.sync(&self.c.f, ENTRIES[e])?;
            self.times[e] += start.elapsed().as_secs_f64();
        }
        Ok(())
    }

    unsafe fn layernorm(&mut self, from: usize, n: &Nrm, to: usize, rows: usize, width: usize, eps: f32) -> Result<(), String> {
        self.launch(LAYERNORM, rows, width, &[self.bufs[from], n.gain, n.bias, self.bufs[to]], &[rows as u32, width as u32], Some(eps))
    }

    /// to = act(from x l) (+ `residual`), over `rows` rows; the weights are widened into w16 first unless they are
    /// kept on the card as FP16.
    unsafe fn linear(&mut self, from: usize, l: &Lin, act: u32, residual: Option<usize>, to: usize, rows: usize) -> Result<(), String> {
        let w16 = if l.w16 != 0 {
            l.w16
        } else {
            let n = (l.n_out * l.n_in) as usize;
            self.launch(WIDEN, n, 1, &[l.w, self.w16], &[n as u32], None)?;
            self.w16
        };
        let r = residual.map_or(0, |b| self.bufs[b]);
        self.launch(LINEAR, rows, l.n_out as usize, &[self.bufs[from], w16, l.scale, l.bias, r, self.bufs[to]], &[rows as u32, l.n_in, l.n_out, act], None)
    }

    unsafe fn upload_async(&self, dst: DevPtr, src: *const c_void, bytes: usize) -> Result<(), String> {
        if bytes > 0 {
            self.c.f.check((self.c.f.cuMemcpyHtoDAsync_v2)(dst, src, bytes, self.h2d_stream.ptr), "cuMemcpyHtoDAsync")?;
        }
        Ok(())
    }

    unsafe fn download_async(&self, dst: *mut c_void, src: DevPtr, bytes: usize) -> Result<(), String> {
        if bytes > 0 {
            self.c.f.check((self.c.f.cuMemcpyDtoHAsync_v2)(dst, src, bytes, self.d2h_stream.ptr), "cuMemcpyDtoHAsync")?;
        }
        Ok(())
    }

    fn validate(&self, b: &Batch) -> Result<(usize, usize, usize, usize, Vec<u32>, Vec<u32>), String> {
        if b.res.len() < 2 || b.res[0] != 0 || b.win.is_empty() || b.win[0] != 0 {
            return Err("a batch the CUDA kernels cannot take (empty batch, windows or proteins)".into());
        }
        let (t, s, p, r) = (b.ids.len(), b.win.len(), b.proteins(), b.res[b.res.len() - 1] as usize);
        if t == 0 || p == 0 || r == 0 || b.pos.len() != t || b.tok_res.len() != t || b.tok_w.len() != t
            || b.pos.iter().any(|&pos| pos as usize >= 1024)
        {
            return Err("a batch the CUDA kernels cannot take (buffer lengths or positions out of range)".into());
        }
        // FINCH_CUDA_OOM_TOKENS=N (testing, as FINCH_CUDA_FAIL): a batch of more than N tokens runs out of memory
        if std::env::var("FINCH_CUDA_OOM_TOKENS").ok().and_then(|v| v.parse::<usize>().ok()).is_some_and(|n| t > n) {
            return Err(format!("forward: out of GPU memory ({t} tokens; FINCH_CUDA_OOM_TOKENS)"));
        }
        let mut win = b.win.clone();
        win.push(t as u32);
        // what the kernels rely on: tokens in the vocabulary, windows of 1024 tokens at most, every residue row
        // covered by 1 to 8 tokens
        let mut cover = vec![0u8; r];
        for (&row, &weight) in b.tok_res.iter().zip(&b.tok_w) {
            if weight != 0.0 && (row as usize) < r {
                cover[row as usize] = cover[row as usize].saturating_add(1);
            }
        }
        if b.ids.iter().any(|&id| id as usize >= self.vocab) || win.windows(2).any(|x| x[1] <= x[0] || x[1] - x[0] > 1024)
            || b.tok_res.iter().any(|&row| row as usize >= r) || cover.iter().any(|&n| n == 0 || n > 8) || b.res.windows(2).any(|x| x[1] <= x[0]) {
            return Err("a batch the CUDA kernels cannot take (tokens, windows or blend rows out of range)".into());
        }
        let tiles = attention_tiles(&win);
        if tiles.len() > 2 * t {
            return Err("a batch the CUDA kernels cannot take (attention tiles exceed capacity)".into());
        }
        Ok((t, s, p, r, win, tiles))
    }

    /// Launches all kernels of one forward pass on `compute_stream`, using slot `slot`'s metadata and `SCORES` buffer.
    unsafe fn run_pass(&mut self, slot: usize, t: usize, s: usize, p: usize, r: usize, mut tap: Option<&mut dyn FnMut(&str, &[f32])>) -> Result<(), String> {
        let (w, terms16) = (self.width, self.head_out.n_out as usize);
        let e = (1 + self.pool_heads) * w;
        // a tapped tensor: `rows` rows of the first `keep` of `cols` FP16 columns
        let mut tap_buf = |g: &mut Gpu, name: &str, buffer: usize, rows: usize, cols: usize, keep: usize| -> Result<(), String> {
            if let Some(tap) = tap.as_mut() {
                g.compute_stream.sync(&g.c.f, "tap")?;
                let half: Vec<u16> = g.c.download(g.bufs[buffer], rows * cols)?;
                let x: Vec<f32> = half.chunks_exact(cols).flat_map(|row| row[..keep].iter().map(|&h| f16_value(h))).collect();
                tap(name, &x);
            }
            Ok(())
        };
        let bufs = self.slot_ptrs(slot);
        self.launch(EMBED, t, w, &[bufs[IDS], self.table, bufs[H]], &[t as u32, w as u32], None)?;
        tap_buf(self, "emb", H, t, w, w)?;
        for i in 0..self.layers.len() {
            let Layer { ln1, qkv, out, ln2, fc1, fc2 } = self.layers[i];
            self.layernorm(H, &ln1, X, t, w, self.eps)?;
            self.linear(X, &qkv, 0, None, QKV, t)?;
            self.launch(ATTENTION, t, self.heads, &[bufs[QKV], bufs[POS], bufs[WIN], self.cos, self.sin, bufs[CTX], bufs[TILES]], &[t as u32, s as u32, w as u32, self.heads as u32], None)?;
            self.linear(CTX, &out, 0, Some(H), H, t)?;
            self.layernorm(H, &ln2, X, t, w, self.eps)?;
            self.linear(X, &fc1, 1, None, FF, t)?;
            self.linear(FF, &fc2, 0, Some(H), H, t)?;
            tap_buf(self, &format!("layer{i:02}"), H, t, w, w)?;
        }
        let (final_ln, head_ln, dense, out) = (self.final_ln, self.head_ln, self.head_dense, self.head_out);
        self.layernorm(H, &final_ln, X, t, w, self.eps)?;
        tap_buf(self, "final_ln", X, t, w, w)?;
        self.launch(BLEND, r, w, &[bufs[X], bufs[TOK_RES], bufs[TOK_W], bufs[HB]], &[t as u32, r as u32, w as u32], None)?;
        self.launch(POOL, p, e, &[bufs[HB], bufs[RES], self.key, bufs[POOLED]], &[p as u32, w as u32, self.pool_heads as u32], None)?;
        tap_buf(self, "pooled", POOLED, p, e, e)?;
        self.layernorm(POOLED, &head_ln, NORMED, p, e, 1e-5)?;
        self.linear(NORMED, &dense, 2, None, HIDDEN, p)?;
        self.linear(HIDDEN, &out, 0, None, LOGITS, p)?;
        tap_buf(self, "logits", LOGITS, p, terms16, self.terms)?;
        self.launch(SIGMOID, p * terms16, 1, &[bufs[LOGITS], bufs[SCORES]], &[(p * terms16) as u32], None)?;
        Ok(())
    }

    /// Stages batch metadata into slot `slot`'s pinned host buffers and queues async H2D uploads on `h2d_stream`.
    unsafe fn stage_and_upload(&mut self, slot: usize, b: &Batch, win: &[u32], tiles: &[u32]) -> Result<(), String> {
        let s_ref = &mut self.slots[slot];
        let copies = [
            (s_ref.dev[0], s_ref.h_ids.copy_from(&b.ids), std::mem::size_of_val(&b.ids[..])),
            (s_ref.dev[1], s_ref.h_pos.copy_from(&b.pos), std::mem::size_of_val(&b.pos[..])),
            (s_ref.dev[2], s_ref.h_win.copy_from(win), std::mem::size_of_val(win)),
            (s_ref.dev[3], s_ref.h_tok_res.copy_from(&b.tok_res), std::mem::size_of_val(&b.tok_res[..])),
            (s_ref.dev[4], s_ref.h_tok_w.copy_from(&b.tok_w), std::mem::size_of_val(&b.tok_w[..])),
            (s_ref.dev[5], s_ref.h_res.copy_from(&b.res), std::mem::size_of_val(&b.res[..])),
            (s_ref.dev[7], s_ref.h_tiles.copy_from(tiles), std::mem::size_of_val(tiles)),
        ];
        for (dst, src, bytes) in copies {
            self.upload_async(dst, src, bytes)?;
        }
        Ok(())
    }

    /// Validates `b`, reserves device/pinned buffers, and asynchronously queues H2D upload -> compute pass -> D2H
    /// download on the next double-buffer slot without waiting on the CPU. Collect with `finish`.
    pub fn begin(&mut self, b: &Batch) -> Result<Pending, String> {
        let (t, s, p, r, win, tiles) = self.validate(b)?;
        let terms16 = self.head_out.n_out as usize;
        let slot = self.next_slot;
        // SAFETY: context is made current on this thread; we synchronize slot `slot` (or all streams if resizing)
        // before modifying its host or device buffers, and all streams are non-blocking and event-ordered.
        unsafe {
            self.c.make_current()?;
            if self.slots[slot].in_flight {
                let d2h_done = self.slots[slot].d2h_done.ptr;
                self.slots[slot].in_flight = false;
                self.c.f.check((self.c.f.cuEventSynchronize)(d2h_done), "cuEventSynchronize")?;
            }
            self.reserve(t, p)?;
            let t_up = self.timers.then(Instant::now);
            let res: Result<(), String> = (|| {
                self.stage_and_upload(slot, b, &win, &tiles)?;
                let (h2d_done, compute_done, d2h_done) = (self.slots[slot].h2d_done.ptr, self.slots[slot].compute_done.ptr, self.slots[slot].d2h_done.ptr);
                let (d_scores, p_scores) = (self.slots[slot].dev[6], self.slots[slot].h_scores.ptr as *mut c_void);
                self.c.f.check((self.c.f.cuEventRecord)(h2d_done, self.h2d_stream.ptr), "cuEventRecord")?;
                if let Some(start) = t_up {
                    self.h2d_stream.sync(&self.c.f, "upload")?;
                    self.times[8] += start.elapsed().as_secs_f64();
                }

                self.c.f.check((self.c.f.cuStreamWaitEvent)(self.compute_stream.ptr, h2d_done, 0), "cuStreamWaitEvent")?;
                self.tiles = tiles.len() / 2;
                self.run_pass(slot, t, s, p, r, None)?;
                self.c.f.check((self.c.f.cuEventRecord)(compute_done, self.compute_stream.ptr), "cuEventRecord")?;

                self.c.f.check((self.c.f.cuStreamWaitEvent)(self.d2h_stream.ptr, compute_done, 0), "cuStreamWaitEvent")?;
                self.download_async(p_scores, d_scores, p * terms16 * std::mem::size_of::<f32>())?;
                self.c.f.check((self.c.f.cuEventRecord)(d2h_done, self.d2h_stream.ptr), "cuEventRecord")?;
                Ok(())
            })();
            if let Err(e) = res {
                let _ = self.sync_all();
                return Err(e);
            }
            self.slots[slot].in_flight = true;
            self.next_slot = 1 - slot;
            Ok(Pending { slot, proteins: p })
        }
    }

    /// Waits for an in-flight batch started by `begin` and returns its raw scores (proteins x terms).
    pub fn finish(&mut self, pending: Pending) -> Result<Vec<f32>, String> {
        let Pending { slot, proteins: p } = pending;
        let terms16 = self.head_out.n_out as usize;
        // SAFETY: `d2h_done` signals completion of the D2H copy into `slots[slot].h_scores`.
        unsafe {
            self.c.make_current()?;
            let start = self.timers.then(Instant::now);
            if self.slots[slot].in_flight {
                let d2h_done = self.slots[slot].d2h_done.ptr;
                self.slots[slot].in_flight = false;
                self.c.f.check((self.c.f.cuEventSynchronize)(d2h_done), "cuEventSynchronize")?;
            }
            let scores = self.slots[slot].h_scores.slice(p * terms16);
            let out: Vec<f32> = scores.chunks_exact(terms16).flat_map(|row| row[..self.terms].iter().copied()).collect();
            if let Some(t) = start {
                self.times[9] += t.elapsed().as_secs_f64();
            }
            Ok(out)
        }
    }

    /// The scores (proteins x terms, before the ontology) of a batch, plus optional per-protein attention focus
    /// (computed from `HB` when `focus_model` is `Some`). `tap` is given only when the intermediate tensors are
    /// wanted (--dump): it sees "emb", every "layerNN", "final_ln" (tokens x width), "pooled" and "logits"
    /// (one row per protein), as FP32.
    pub fn forward(&mut self, b: &Batch, tap: Option<&mut dyn FnMut(&str, &[f32])>, focus_model: Option<&Model>) -> Result<(Vec<f32>, Vec<Vec<f32>>), String> {
        if tap.is_none() && focus_model.is_none() {
            let pending = self.begin(b)?;
            return Ok((self.finish(pending)?, Vec::new()));
        }
        let (t, s, p, r, win, tiles) = self.validate(b)?;
        let (w, terms16) = (self.width, self.head_out.n_out as usize);
        // SAFETY: as in open; every buffer holds what the kernels are told to read and write (reserve)
        unsafe {
            self.c.make_current()?;
            self.sync_all()?;
            self.reserve(t, p)?;
            let start = Instant::now();
            self.stage_and_upload(0, b, &win, &tiles)?;
            self.h2d_stream.sync(&self.c.f, "upload")?;
            self.times[8] += start.elapsed().as_secs_f64();
            self.tiles = tiles.len() / 2;
            self.run_pass(0, t, s, p, r, tap)?;
            self.compute_stream.sync(&self.c.f, "forward")?;
            let start = Instant::now();
            let scores: Vec<f32> = self.c.download(self.slots[0].dev[6], p * terms16)?;
            let mut focuses = Vec::new();
            if let Some(m) = focus_model {
                let half: Vec<u16> = self.c.download(self.bufs[HB], r * w)?;
                let mut hb = Vec::new();
                focuses.reserve(p);
                for i in 0..p {
                    let a = b.res[i] as usize * w;
                    let z = b.res[i + 1] as usize * w;
                    hb.clear();
                    hb.extend(half[a..z].iter().map(|&h| f16_value(h)));
                    focuses.push(crate::ops::focus(m, &hb));
                }
            }
            self.times[9] += start.elapsed().as_secs_f64();
            let scores = scores.chunks_exact(terms16).flat_map(|row| row[..self.terms].iter().copied()).collect();
            Ok((scores, focuses))
        }
    }
}

/// Loads the kernel files a set uses and looks up the entry points: per entry, the table's two kernels and the
/// reference.
/// Loads the set's kernels: its machine code where it is for this card (`cc`: compute capability; FINCH_CUDA_PTX=1:
/// never), else (or if the driver rejects it) its PTX text.
unsafe fn load(c: &Ctx, set: usize, cc: (i32, i32)) -> Result<[[(Kernel, Ptr); 3]; 8], String> {
    let native = std::env::var("FINCH_CUDA_PTX").map_or(true, |v| v != "1") && if set == 0 { cc == (9, 0) } else { cc.0 == 8 };
    let mut modules: [Ptr; FILES.len()] = [null_mut(); FILES.len()];
    let mut funcs = [[(REFERENCE[0], null_mut()); 3]; 8];
    let res: Result<(), String> = (|| {
        for (e, entry) in ENTRIES.iter().enumerate() {
            for (i, k) in [KERNELS[e][set][0], KERNELS[e][set][1], REFERENCE[e]].into_iter().enumerate() {
                let file = k.file;
                if modules[file].is_null() {
                    let (image, what) = (&FILES[file].1[set], format!("kernels {} ({})", FILES[file].0, SETS[set]));
                    modules[file] = match native.then(|| c.f.module(image.cubin, &what)) {
                        Some(Ok(m)) => m,
                        _ => c.f.module(image.ptx.as_bytes(), &what)?,
                    };
                }
                funcs[e][i].0 = k;
                let name = format!("{entry}\0");
                let what = format!("{entry} in kernels {} ({})", FILES[file].0, SETS[set]);
                c.f.check((c.f.cuModuleGetFunction)(&mut funcs[e][i].1, modules[file], name.as_ptr() as _), &what)?;
                if k.shared > 0 {
                    c.f.check((c.f.cuFuncSetAttribute)(funcs[e][i].1, FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, k.shared as i32), &what)?;
                }
            }
        }
        Ok(())
    })();
    if let Err(e) = res {
        for m in modules {
            if !m.is_null() {
                let _ = (c.f.cuModuleUnload)(m);
            }
        }
        return Err(e);
    }
    Ok(funcs)
}

impl Drop for Gpu {
    /// Synchronizes streams before field destructors free pinned host buffers, events, streams, and context.
    /// With FINCH_TIMERS: wall time per entry point (each kernel waited for), uploads and the scores' download.
    /// With FINCH_DEBUG: which kernels ran.
    fn drop(&mut self) {
        // SAFETY: synchronize all streams while context is still alive before fields drop
        unsafe {
            let _ = self.c.make_current();
            let _ = self.sync_all();
        }
        if std::env::var_os("FINCH_DEBUG").is_some() {
            let list: Vec<String> = (0..8).map(|e| format!("{}: {}", ENTRIES[e], (0..3).filter(|&i| self.calls[e][i] > 0)
                .map(|i| format!("{} x {}", FILES[self.kernels[e][i].0.file].0, self.calls[e][i])).collect::<Vec<_>>().join(", "))).collect();
            eprintln!("CUDA kernels launched: {}", list.join("; "));
        }
        if self.timers {
            for (name, s) in ENTRIES.iter().chain(&["upload", "download"]).zip(self.times) {
                eprintln!("TIMER cuda_{name} {:.3}", s * 1e3);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_of_a_batch_is_the_batch_of_those_proteins() {
        let m = Model::load(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/tiny/finch-tiny.safetensors"))).unwrap();
        let lengths = [5usize, 1, 1022, 1023, 2600, 40, 3, 1500];
        let seqs: Vec<String> = lengths.iter().enumerate().map(|(i, &n)| (0..n).map(|j| b"ACDEFGHIKLMNPQRSTVWY"[(i * 7 + j * 13) % 20] as char).collect()).collect();
        let batch_of = |range: std::ops::Range<usize>| {
            let mut b = Batch::new();
            for s in &seqs[range] {
                let windows = crate::seq::windows(s.len(), m.window);
                let plan: Vec<(usize, Vec<f32>)> = windows.iter().map(|w| w.0).zip(crate::seq::join_weights(&windows)).collect();
                b.add(&m, &crate::seq::tokens(&m, s), &plan);
            }
            b
        };
        let all = batch_of(0..seqs.len());
        for range in [0..1, 0..4, 4..8, 2..3, 3..6, 7..8, 0..8] {
            let (a, b) = (all.part(range.clone()), batch_of(range.clone()));
            assert!(a.ids == b.ids && a.pos == b.pos && a.win == b.win && a.tok_res == b.tok_res && a.res == b.res, "part {range:?}");
            assert!(a.tok_w.iter().map(|x| x.to_bits()).eq(b.tok_w.iter().map(|x| x.to_bits())), "part {range:?}: weights");
        }
    }

    #[test]
    fn attention_tiles_cover_every_token_once() {
        let lens = [3u32, 1, 127, 128, 129, 300, 2, 64, 64, 1, 1024, 5, 122, 7];
        let mut win = vec![0u32];
        for n in lens {
            win.push(win[win.len() - 1] + n);
        }
        let t = attention_tiles(&win);
        let mut seen = vec![0u8; win[win.len() - 1] as usize];
        let mut last_keys = u32::MAX;
        for pair in t.chunks_exact(2) {
            let (a, n) = (pair[0], pair[1]);
            assert!(n >= 1 && n <= ATTENTION_ROWS);
            // the windows the tile touches: one window, or whole short windows only
            let first = win.iter().rposition(|&w| w <= a).unwrap();
            let last = win.iter().rposition(|&w| w <= a + n - 1).unwrap();
            assert!(first == last || (win[first] == a && win[last + 1] == a + n && win[last + 1] - win[first] <= ATTENTION_ROWS));
            let keys = win[last + 1] - win[first];
            assert!(keys <= last_keys, "ordered by keys, most first");
            last_keys = keys;
            for i in a..a + n {
                seen[i as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&c| c == 1));
        assert_eq!(attention_tiles(&[0, 300]), vec![0, 128, 128, 128, 256, 44]);
        assert_eq!(attention_tiles(&[0, 3, 100, 140]), vec![0, 100, 100, 40]); // windows 3 + 97 packed, then 40
    }

    #[test]
    fn f16_rounds_to_nearest_even() {
        let cases: [(f32, u16); 14] = [(0.0, 0), (1.0, 0x3c00), (-2.0, 0xc000), (65504.0, 0x7bff), (65519.9, 0x7bff), (65520.0, 0x7c00), (1e9, 0x7c00),
            (1.0 + 1.0 / 2048.0, 0x3c00), (1.0 + 3.0 / 2048.0, 0x3c02), (1.0 + 1.1 / 2048.0, 0x3c01), (5.9604645e-8, 1), (2.9802322e-8, 0),
            (4.5e-8, 1), (6.1035156e-5, 0x0400)];
        for (x, bits) in cases {
            assert_eq!(f16_bits(x), bits, "{x}");
        }
        assert_eq!(f16_bits(f32::NEG_INFINITY), 0xfc00);
        assert!(f16_value(f16_bits(f32::NAN)).is_nan());
        // every FP16 number survives the round trip; a value just above the midpoint to the next one rounds up
        for h in 0..=0xffffu16 {
            let v = f16_value(h);
            if !v.is_nan() {
                assert_eq!(f16_bits(v), h);
                if h & 0x7fff < 0x7bff {
                    let mid = (v as f64 + f16_value(h + 1) as f64) / 2.0;
                    assert_eq!(f16_bits((mid * (1.0 + 1e-7)) as f32), h + 1, "{h:#x}");
                    assert_eq!(f16_bits(mid as f32), h + (h & 1), "{h:#x}");
                }
            }
        }
    }
}
