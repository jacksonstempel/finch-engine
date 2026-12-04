//! The weights file: a safetensors file with int8 matrices, their per-row scales, and the model's configuration,
//! GO terms and is_a edges in its metadata (FORMAT.md; written by tools/pack.py). The file is mapped (mapped.rs): the
//! int8 matrices are views of it; the small FP32 arrays are copied out.
use crate::json::Json;
use crate::mapped::{Map, I8s};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

/// y[o] = scale[o] * sum_k w[o][k] x[k] + bias[o]
pub struct Linear {
    pub n_out: usize,
    pub n_in: usize,
    pub w: I8s, // (n_out, n_in), row-major: a view of the mapped weights file
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct Norm {
    pub gain: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct Layer {
    pub ln1: Norm,
    pub qkv: Linear, // rows: Q (already times head_dim^-0.5), K, V
    pub out: Linear,
    pub ln2: Norm,
    pub fc1: Linear,
    pub fc2: Linear,
}

pub struct Model {
    pub name: String,
    pub width: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub pool_heads: usize,
    pub eps: f32,
    pub window: usize,
    pub embed: Vec<f32>, // (vocab, width), token-dropout factor included
    pub layers: Vec<Layer>,
    pub final_ln: Norm,
    pub cos: Vec<f32>, // (1024, head_dim / 2): rotary tables by position in the window
    pub sin: Vec<f32>,
    pub pool: Vec<f32>, // (pool_heads, width), 1 / sqrt(key_dim) included
    pub head_ln: Norm,
    pub head_dense: Linear,
    pub head_out: Linear,
    pub lut: [u32; 128], // ASCII character -> token
    pub cls: u32,
    pub eos: u32,
    pub unk: u32,
    pub terms: Vec<String>,
    pub names: Vec<String>,
    pub edges: Vec<(u32, u32)>, // is_a: (child, parent), indices into terms
    pub test_sequences: Vec<String>, // the built-in sequences of `finch test` (the file keeps the name selftest_sequences)
    pub test_scores: Vec<f32>, // (sequences, terms), propagated
}

struct Reader {
    map: Arc<Map>,
    base: u64,
    header: Json,
}

impl Reader {
    fn entry(&self, name: &str, dtype: &str) -> Result<(Vec<usize>, u64, usize), String> {
        let e = self.header.get(name).ok_or_else(|| format!("tensor {name} is missing"))?;
        if e.get("dtype").and_then(Json::str) != Some(dtype) {
            return Err(format!("tensor {name}: expected {dtype}"));
        }
        let shape: Vec<usize> = e.get("shape").map(|s| s.arr().iter().filter_map(Json::num).map(|x| x as usize).collect())
            .unwrap_or_default();
        let off: Vec<u64> = e.get("data_offsets").map(|s| s.arr().iter().filter_map(Json::num).map(|x| x as u64).collect())
            .unwrap_or_default();
        let size = if dtype == "I8" { 1 } else { 4 };
        if off.len() != 2 || (off[1] - off[0]) as usize != shape.iter().product::<usize>() * size {
            return Err(format!("tensor {name}: bad offsets"));
        }
        Ok((shape, self.base + off[0], (off[1] - off[0]) as usize))
    }
    fn bytes(&self, at: u64, n: usize) -> Result<&[u8], String> {
        self.map.bytes().get(at as usize..at as usize + n).ok_or_else(|| "the weights file is shorter than its header says".to_string())
    }
    fn f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (shape, at, n) = self.entry(name, "F32")?;
        Ok((shape, self.bytes(at, n)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()))
    }
    fn vec(&mut self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        let (_, v) = self.f32(name)?;
        if v.len() != len {
            return Err(format!("tensor {name}: {} values, expected {len}", v.len()));
        }
        Ok(v)
    }
    fn i8(&mut self, name: &str) -> Result<(Vec<usize>, I8s), String> {
        let (shape, at, n) = self.entry(name, "I8")?;
        let v = I8s::mapped(&self.map, at as usize, n).ok_or("the weights file is shorter than its header says")?;
        Ok((shape, v))
    }
    fn linear(&mut self, name: &str, n_out: usize, n_in: usize) -> Result<Linear, String> {
        let (shape, w) = self.i8(&format!("{name}.weight"))?;
        if shape != [n_out, n_in] {
            return Err(format!("tensor {name}.weight: shape {shape:?}, expected [{n_out}, {n_in}]"));
        }
        Ok(Linear { n_out, n_in, w, scale: self.vec(&format!("{name}.scale"), n_out)?,
                    bias: self.vec(&format!("{name}.bias"), n_out)? })
    }
    fn norm(&mut self, name: &str, n: usize) -> Result<Norm, String> {
        Ok(Norm { gain: self.vec(&format!("{name}.weight"), n)?, bias: self.vec(&format!("{name}.bias"), n)? })
    }
}

/// The open file, the length of its header and the header of a weights file; an error naming the file if it is not
/// one, or is shorter than its header says (a download cut short).
fn header(path: &Path) -> Result<(File, u64, Json), String> {
    let name = path.display();
    let mut file = File::open(path).map_err(|e| format!("{name}: {e}"))?;
    let size = file.metadata().map_err(|e| format!("{name}: {e}"))?.len();
    let cut = |want: u64| format!("{name} is incomplete ({:.0} of {:.0} MB): download it again", size as f64 / 1e6, want as f64 / 1e6);
    let mut n = [0u8; 8];
    file.read_exact(&mut n).map_err(|_| format!("{name} is incomplete or not a weights file: download it again"))?;
    let n = u64::from_le_bytes(n);
    if n > 100 << 20 {
        return Err(format!("{name}: not a weights file"));
    }
    if 8 + n > size {
        return Err(cut(8 + n));
    }
    let mut text = vec![0u8; n as usize];
    file.read_exact(&mut text).map_err(|e| format!("{name}: {e}"))?;
    let header = Json::parse(std::str::from_utf8(&text).map_err(|_| format!("{name}: not a weights file"))?)
        .map_err(|_| format!("{name}: not a weights file"))?;
    let end = match &header {
        Json::Obj(v) => v.iter().filter_map(|(_, e)| e.get("data_offsets")?.arr().get(1)?.num()).fold(0.0, f64::max) as u64,
        _ => return Err(format!("{name}: not a weights file")),
    };
    if 8 + n + end > size {
        return Err(cut(8 + n + end));
    }
    Ok((file, n, header))
}

/// Ok if `path` is a whole weights file (its header read, its length checked; no weights read).
pub fn check(path: &Path) -> Result<(), String> {
    header(path).map(|_| ())
}

impl Model {
    pub fn load(path: &Path) -> Result<Model, String> {
        let (file, n, header) = header(path)?;
        let meta = header.get("__metadata__").cloned().unwrap_or(Json::Null);
        let field = |k: &str| meta.get(k).and_then(Json::str).ok_or_else(|| format!("{}: metadata {k} is missing (not a finch weights file?)", path.display()));
        if field("finch_format")? != "1" {
            return Err(format!("{}: weights format {} needs a newer finch", path.display(), field("finch_format")?));
        }
        let cfg = Json::parse(field("config")?)?;
        let int = |k: &str| cfg.get(k).and_then(Json::num).map(|x| x as usize).ok_or_else(|| format!("config: {k} is missing"));
        let (width, heads, ffn, n_layers) = (int("width")?, int("heads")?, int("ffn")?, int("layers")?);
        let (pool_heads, hidden, n_terms) = (int("pool_heads")?, int("head_hidden")?, int("terms")?);
        let head_dim = width / heads;
        let vocab: Vec<&str> = cfg.get("vocab").map(|v| v.arr().iter().filter_map(Json::str).collect()).unwrap_or_default();
        let unk = int("unk")? as u32;
        let mut lut = [unk; 128];
        for (i, t) in vocab.iter().enumerate() {
            if t.len() == 1 && t.is_ascii() {
                lut[t.as_bytes()[0] as usize] = i as u32;
            }
        }
        let mut terms = Vec::new();
        let mut names = Vec::new();
        for line in field("go_terms")?.split('\n') {
            let (id, name) = line.split_once('\t').unwrap_or((line, ""));
            terms.push(id.to_string());
            names.push(name.to_string());
        }
        if terms.len() != n_terms {
            return Err(format!("{} GO terms, expected {n_terms}", terms.len()));
        }
        let index: std::collections::HashMap<&str, u32> = terms.iter().enumerate().map(|(i, t)| (t.as_str(), i as u32)).collect();
        let mut edges = Vec::new();
        for line in field("go_is_a")?.split('\n').filter(|l| !l.is_empty()) {
            let mut it = line.split_whitespace();
            match (it.next().and_then(|c| index.get(c)), it.next().and_then(|p| index.get(p))) {
                (Some(&c), Some(&p)) => edges.push((c, p)),
                _ => return Err(format!("is_a edge with an unknown term: {line}")),
            }
        }
        let test_sequences: Vec<String> = field("selftest_sequences")?.split('\n').map(str::to_string).collect();
        let name = cfg.get("name").and_then(Json::str).unwrap_or("model").to_string();
        let eps = cfg.get("ln_eps").and_then(Json::num).unwrap_or(1e-5) as f32;
        let (window, cls, eos) = (int("window")?, int("cls")? as u32, int("eos")? as u32);

        let base = 8 + n;
        let map = Map::open(&file).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut r = Reader { map, base, header };
        let embed = r.vec("embed", vocab.len() * width)?;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("layer.{i}.");
            layers.push(Layer {
                ln1: r.norm(&(p.clone() + "ln1"), width)?,
                qkv: r.linear(&(p.clone() + "qkv"), 3 * width, width)?,
                out: r.linear(&(p.clone() + "out"), width, width)?,
                ln2: r.norm(&(p.clone() + "ln2"), width)?,
                fc1: r.linear(&(p.clone() + "fc1"), ffn, width)?,
                fc2: r.linear(&(p + "fc2"), width, ffn)?,
            });
        }
        let pooled = (1 + pool_heads) * width;
        Ok(Model {
            name, width, heads, head_dim, ffn, pool_heads, eps, window, embed, layers,
            final_ln: r.norm("final_ln", width)?,
            cos: r.vec("rotary.cos", 1024 * head_dim / 2)?,
            sin: r.vec("rotary.sin", 1024 * head_dim / 2)?,
            pool: r.vec("pool", pool_heads * width)?,
            head_ln: r.norm("head.ln", pooled)?,
            head_dense: r.linear("head.dense", hidden, pooled)?,
            head_out: r.linear("head.out", n_terms, hidden)?,
            lut, cls, eos, unk, terms, names, edges,
            test_scores: r.vec("selftest.scores", test_sequences.len() * n_terms)?,
            test_sequences,
        })
    }
}
