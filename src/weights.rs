//! The weights file: a safetensors file with int8 matrices, their per-row scales, and the model's configuration,
//! GO terms and is_a edges in its metadata (FORMAT.md; written by tools/pack.py). The file is mapped (mapped.rs): the
//! int8 matrices are views of it; the small FP32 arrays are copied out.
use crate::download::Sha256;
use crate::json::Json;
use crate::mapped::{Map, I8s};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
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

fn json_u64(j: &Json) -> Option<u64> {
    let x = j.num()?;
    (x.is_finite() && x >= 0.0 && x.fract() == 0.0 && x <= (1u64 << 53) as f64).then_some(x as u64)
}

fn json_usize(j: &Json) -> Option<usize> {
    json_u64(j).and_then(|v| usize::try_from(v).ok())
}

struct Reader {
    map: Arc<Map>,
    base: u64,
    header: Json,
}

fn parse_offsets(entry: &Json) -> Option<(u64, u64)> {
    let Json::Arr(arr) = entry.get("data_offsets")? else { return None };
    if arr.len() != 2 {
        return None;
    }
    let (a, b) = (json_u64(&arr[0])?, json_u64(&arr[1])?);
    (b >= a).then_some((a, b))
}

impl Reader {
    fn entry(&self, name: &str, dtype: &str) -> Result<(Vec<usize>, u64, usize), String> {
        let e = self.header.get(name).ok_or_else(|| format!("tensor {name} is missing"))?;
        if e.get("dtype").and_then(Json::str) != Some(dtype) {
            return Err(format!("tensor {name}: expected {dtype}"));
        }
        let shape_arr = match e.get("shape") {
            Some(Json::Arr(a)) => a,
            _ => return Err(format!("tensor {name}: bad shape")),
        };
        let shape: Vec<usize> = shape_arr
            .iter()
            .map(json_usize)
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| format!("tensor {name}: bad shape"))?;
        let (a, b) = parse_offsets(e).ok_or_else(|| format!("tensor {name}: bad offsets"))?;
        let size: usize = if dtype == "I8" { 1 } else { 4 };
        let elems = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("tensor {name}: shape overflow"))?;
        let expected = elems.checked_mul(size).ok_or_else(|| format!("tensor {name}: shape overflow"))?;
        let span = b.checked_sub(a).and_then(|d| usize::try_from(d).ok())
            .ok_or_else(|| format!("tensor {name}: bad offsets"))?;
        if span != expected {
            return Err(format!("tensor {name}: bad offsets"));
        }
        let at = self.base.checked_add(a).ok_or_else(|| format!("tensor {name}: bad offsets"))?;
        Ok((shape, at, span))
    }
    fn bytes(&self, at: u64, n: usize) -> Result<&[u8], String> {
        let start = usize::try_from(at).ok();
        let end = start.and_then(|s| s.checked_add(n));
        match (start, end) {
            (Some(s), Some(e)) => self.map.bytes().get(s..e),
            _ => None,
        }
        .ok_or_else(|| "the weights file is shorter than its header says".to_string())
    }
    fn vec(&mut self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        let (_, at, n) = self.entry(name, "F32")?;
        let v: Vec<f32> = self.bytes(at, n)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        if v.len() != len {
            return Err(format!("tensor {name}: {} values, expected {len}", v.len()));
        }
        Ok(v)
    }
    fn i8(&mut self, name: &str) -> Result<(Vec<usize>, I8s), String> {
        let (shape, at, n) = self.entry(name, "I8")?;
        let start = usize::try_from(at).map_err(|_| "the weights file is shorter than its header says")?;
        let v = I8s::mapped(&self.map, start, n).ok_or("the weights file is shorter than its header says")?;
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

/// The open file, its byte size, the raw header bytes and the parsed header of a weights file; an error naming
/// the file if it is not one, or is shorter than its header says (a download cut short).
fn header_raw(path: &Path) -> Result<(File, u64, Vec<u8>, Json), String> {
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
    let mut end = 0u64;
    match &header {
        Json::Obj(v) => {
            for (k, e) in v {
                if k == "__metadata__" {
                    continue;
                }
                let Some((_, b)) = parse_offsets(e) else {
                    return Err(format!("{name}: not a weights file"));
                };
                end = end.max(b);
            }
        }
        _ => return Err(format!("{name}: not a weights file")),
    }
    let need = 8u64.checked_add(n).and_then(|b| b.checked_add(end))
        .ok_or_else(|| format!("{name}: not a weights file"))?;
    if need > size {
        return Err(cut(need));
    }
    Ok((file, size, text, header))
}

fn header(path: &Path) -> Result<(File, u64, Json), String> {
    let (file, _, raw, header) = header_raw(path)?;
    Ok((file, raw.len() as u64, header))
}

/// Fast (<1 ms) structural fingerprint of a safetensors file: SHA-256 of
/// (file_size_le_u64 || header_bytes || first_4KB_after_header || middle_4KB || last_4KB), first 16 hex chars.
fn fingerprint_parts(file: &mut File, size: u64, header_bytes: &[u8]) -> Result<String, String> {
    const SAMPLE: usize = 4096;
    let mut h = Sha256::new();
    h.update(&size.to_le_bytes());
    h.update(header_bytes);
    let payload_start = 8u64 + header_bytes.len() as u64;
    let payload_len = size.saturating_sub(payload_start);
    let sample_len = payload_len.min(SAMPLE as u64) as usize;
    if sample_len > 0 {
        let mut buf = [0u8; SAMPLE];
        let offsets = [
            payload_start,
            payload_start + (payload_len - sample_len as u64) / 2,
            size - sample_len as u64,
        ];
        for off in offsets {
            file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
            file.read_exact(&mut buf[..sample_len]).map_err(|e| e.to_string())?;
            h.update(&buf[..sample_len]);
        }
    }
    let digest = h.finish();
    Ok(digest[..8].iter().map(|b| format!("{b:02x}")).collect())
}

/// Summary metadata of a weights file, read from its header plus 12 KB of sampled payload.
pub struct ModelInfo {
    pub bytes: u64,
    pub name: String,
    pub width: usize,
    pub layers: usize,
    pub terms: usize,
    pub fingerprint: String,
}

/// Discovers `finch*.safetensors` across `download::model_dirs()` (plus an explicit path if given),
/// one per file name (the earliest directory's, unless that one is cut short and a later one is whole) and sorted
/// smallest-first.
pub fn discover(extra: Option<&str>) -> Vec<(u64, std::path::PathBuf)> {
    let mut found: Vec<(u64, std::path::PathBuf)> = Vec::new();
    let mut push_unique = |p: std::path::PathBuf| {
        let Some(fname) = p.file_name() else { return };
        let entry = (std::fs::metadata(&p).map_or(0, |m| m.len()), p.clone());
        match found.iter().position(|(_, q)| q.file_name() == Some(fname)) {
            Some(i) if check(&found[i].1).is_err() && check(&p).is_ok() => found[i] = entry,
            Some(_) => {}
            None => found.push(entry),
        }
    };
    if let Some(w) = extra {
        let p = Path::new(w);
        if p.is_file() {
            push_unique(p.to_path_buf());
        }
    }
    for dir in crate::download::model_dirs() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_lowercase();
            if name.starts_with("finch") && name.ends_with(".safetensors") {
                push_unique(e.path());
            }
        }
    }
    found.sort();
    found
}

/// Reads metadata and fast fingerprint of a finch weights file without mapping its tensors.
pub fn inspect(path: &Path) -> Result<ModelInfo, String> {
    let (mut file, size, raw, header) = header_raw(path)?;
    let meta = header.get("__metadata__").ok_or_else(|| format!("{}: missing __metadata__", path.display()))?;
    let cfg_str = meta.get("config").and_then(Json::str).ok_or_else(|| format!("{}: missing config", path.display()))?;
    let cfg = Json::parse(cfg_str)?;
    let int = |k: &str| cfg.get(k).and_then(json_usize).ok_or_else(|| format!("config: {k} is missing or invalid"));
    let name = cfg.get("name").and_then(Json::str).unwrap_or("model").to_string();
    let (width, layers, terms) = (int("width")?, int("layers")?, int("terms")?);
    let fingerprint = fingerprint_parts(&mut file, size, &raw).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(ModelInfo { bytes: size, name, width, layers, terms, fingerprint })
}

/// Ok if `path` is a whole weights file (its header read, its length checked; no weights read).
pub fn check(path: &Path) -> Result<(), String> {
    header_raw(path).map(|_| ())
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
        let int = |k: &str| cfg.get(k).and_then(json_usize).ok_or_else(|| format!("config: {k} is missing or invalid"));
        let (width, heads, ffn, n_layers) = (int("width")?, int("heads")?, int("ffn")?, int("layers")?);
        let (pool_heads, hidden, n_terms) = (int("pool_heads")?, int("head_hidden")?, int("terms")?);
        if width == 0 || heads == 0 || width % heads != 0 {
            return Err(format!("config: invalid width ({width}) or heads ({heads})"));
        }
        let head_dim = width / heads;
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(format!("config: head_dim ({head_dim}) must be a positive even number"));
        }
        if ffn == 0 || hidden == 0 || n_terms == 0 {
            return Err("config: ffn, head_hidden and terms must be positive".to_string());
        }
        let vocab: Vec<&str> = cfg.get("vocab").map(|v| v.arr().iter().filter_map(Json::str).collect()).unwrap_or_default();
        if vocab.is_empty() {
            return Err("config: vocab is empty".to_string());
        }
        let tok_id = |k: &str| -> Result<u32, String> {
            let v = int(k)?;
            if v >= vocab.len() {
                return Err(format!("config: {k} ({v}) is out of vocab range ({})", vocab.len()));
            }
            u32::try_from(v).map_err(|_| format!("config: {k} out of range"))
        };
        let unk = tok_id("unk")?;
        let mut lut = [unk; 128];
        for (i, t) in vocab.iter().enumerate() {
            if t.len() == 1 && t.is_ascii() {
                lut[t.as_bytes()[0] as usize] = u32::try_from(i).map_err(|_| "config: vocab too large".to_string())?;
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
        if !eps.is_finite() || eps < 0.0 {
            return Err("config: invalid ln_eps".to_string());
        }
        let (window, cls, eos) = (int("window")?, tok_id("cls")?, tok_id("eos")?);
        if window == 0 || window > 1022 {
            return Err(format!("config: window ({window}) must be in 1..=1022"));
        }

        let base = 8 + n;
        // SAFETY: weights files are read-only model snapshots; documented in mapped.rs
        let map = unsafe { Map::open(&file) }.map_err(|e| format!("{}: {e}", path.display()))?;
        let mut r = Reader { map, base, header };
        let embed_len = vocab.len().checked_mul(width).ok_or("config: embed size overflow")?;
        let embed = r.vec("embed", embed_len)?;
        let qkv_out = 3usize.checked_mul(width).ok_or("config: width overflow")?;
        let mut layers = Vec::new();
        for i in 0..n_layers {
            let p = format!("layer.{i}.");
            layers.push(Layer {
                ln1: r.norm(&(p.clone() + "ln1"), width)?,
                qkv: r.linear(&(p.clone() + "qkv"), qkv_out, width)?,
                out: r.linear(&(p.clone() + "out"), width, width)?,
                ln2: r.norm(&(p.clone() + "ln2"), width)?,
                fc1: r.linear(&(p.clone() + "fc1"), ffn, width)?,
                fc2: r.linear(&(p + "fc2"), width, ffn)?,
            });
        }
        let pooled = pool_heads.checked_add(1).and_then(|k| k.checked_mul(width)).ok_or("config: pool size overflow")?;
        let pool_len = pool_heads.checked_mul(width).ok_or("config: pool size overflow")?;
        let rot_len = 1024usize.checked_mul(head_dim / 2).ok_or("config: rotary size overflow")?;
        let test_len = test_sequences.len().checked_mul(n_terms).ok_or("config: selftest size overflow")?;
        Ok(Model {
            name, width, heads, head_dim, ffn, pool_heads, eps, window, embed, layers,
            final_ln: r.norm("final_ln", width)?,
            cos: r.vec("rotary.cos", rot_len)?,
            sin: r.vec("rotary.sin", rot_len)?,
            pool: r.vec("pool", pool_len)?,
            head_ln: r.norm("head.ln", pooled)?,
            head_dense: r.linear("head.dense", hidden, pooled)?,
            head_out: r.linear("head.out", n_terms, hidden)?,
            lut, cls, eos, unk, terms, names, edges,
            test_scores: r.vec("selftest.scores", test_len)?,
            test_sequences,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st_file(header_json: &str, payload: &[u8]) -> Vec<u8> {
        let mut out = (header_json.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header_json.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn rejects_malformed_safetensors() {
        let dir = std::env::temp_dir().join(format!("finch-weights-neg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let check_bad = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            assert!(Model::load(&p).is_err(), "{name} should fail Model::load");
        };

        // Truncated length prefix, absurd >100MB header length, truncated header, non-JSON header
        check_bad("empty.st", b"");
        check_bad("short_len.st", &[1, 2, 3]);
        check_bad("huge_hdr.st", &(u64::MAX).to_le_bytes());
        check_bad("trunc_hdr.st", &100u64.to_le_bytes());
        check_bad("bad_json.st", &st_file("{not json", b""));
        check_bad("arr_hdr.st", &st_file("[]", b""));

        // Non-finite (1e400), negative, reversed, and past-EOF data_offsets
        check_bad("inf_off.st", &st_file(r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,1e400]}}"#, &[0; 8]));
        check_bad("neg_off.st", &st_file(r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[-4,0]}}"#, &[0; 8]));
        check_bad("rev_off.st", &st_file(r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}}"#, &[0; 16]));
        check_bad("short_payload.st", &st_file(r#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#, &[0; 4]));

        // Pathological model config values (heads=0, huge layers) must fail cleanly without panicking or OOMing
        check_bad("zero_heads.st", &st_file(
            r#"{"__metadata__":{"config":"{\"width\":64,\"heads\":0,\"layers\":1,\"mlp\":128,\"vocab\":33,\"window\":1022,\"pool_heads\":4,\"eps\":1e-5}","terms":"[]","edges":"[]"}}"#,
            b"",
        ));
        check_bad("huge_layers.st", &st_file(
            r#"{"__metadata__":{"config":"{\"width\":64,\"heads\":4,\"layers\":1000000000,\"mlp\":128,\"vocab\":33,\"window\":1022,\"pool_heads\":4,\"eps\":1e-5}","terms":"[]","edges":"[]"}}"#,
            b"",
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
