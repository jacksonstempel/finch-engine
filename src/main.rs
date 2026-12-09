//! finch: GO molecular-function predictions for protein sequences, from one binary and one weights file.
//!
//!     finch MKTAYIAKQR...            a sequence
//!     finch proteins.fasta           a FASTA file
//!     finch proteins.fasta -o out.tsv
//!     finch test | bench | info
//!     finch gui                      the graphical interface, in the browser (gui.rs)
//!
//! Layout: weights.rs (the file), seq.rs (inputs), ops.rs (the model over three kernels + the reference kernels),
//! go.rs (ontology, reporting), this file (command line, batching, output).
mod bench;
mod cpu;
mod cuda;
mod dl;
mod download;
mod fast;
mod go;
mod gpus;
mod gui;
mod gzip;
mod json;
mod mapped;
mod math;
mod metal;
mod npz;
mod ops;
mod pool;
mod remote;
mod setup;
mod seq;
mod timer;
mod vk;
mod weights;
#[cfg(test)]
mod run_tests;

use ops::{Kernels, Span};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::exit;
use std::sync::Arc;
use std::time::Instant;
use weights::Model;

const HELP: &str = "\
finch: GO molecular-function predictions for protein sequences

usage: finch FILE.fasta ... | SEQUENCE | -  [options]   (several files: read as one; -: read the standard input)
       finch test                   check this computer's results against the reference scores in the weights file
       finch bench                  measure speed on built-in proteins of typical lengths (start-up apart; a
                                    fixed amount of work, so it takes longer on a slow device)
       finch info [--json]          what finch sees on this computer (with --json, machine-readable JSON)
       finch download [650m|3b|all] [--to DIR]
                                    download weights (default 650m) into finch's folder: FINCH_HOME, else
                                    %LOCALAPPDATA%\\finch (Windows), ~/Library/Application Support/finch (macOS)
                                    or ~/.local/share/finch
       finch remote [list|add|setup|remove|test]
                                    computers to run on over ssh (--on NAME), such as a cluster's GPU nodes; setup
                                    installs finch and its weights there
       finch gui [--port N] [--no-browser] [--on NAME]
                                    the graphical interface: a page in your browser, served by finch on this computer
                                    only (127.0.0.1); also with --model, --device auto|cpu|gpu, --gpus, --threads; on
                                    Windows also when finch.exe is started without arguments (a double-click)

options:
  -o, --out FILE     write a table (protein, GO id, name, score, raw score) instead of printing: tab-separated;
                     comma-separated for a .csv name; a JSON array for .json, one protein per line for .jsonl;
                     GAF 2.2 for .gaf; - writes it to the standard output. For a .npz name: a NumPy file with every
                     protein's score for every term (arrays scores and raw_scores of proteins x terms, protein_ids,
                     lengths, go_ids, go_names, model; numpy.load reads it), for work on the whole matrix
  --format F         tsv, csv, json, jsonl, gaf or npz: the table's format whatever the name (alone: to the standard
                     output; npz needs -o FILE)
  --top N            terms per protein (default: 20 when printing, all with -o)
  --min-score X      only terms scoring at least X (default: 0 when printing, 0.01 with -o; 0.5 with --no-parents)
  --no-parents       hide a term when one of its more specific terms also reaches the cutoff
  --attention        also give each protein's attention weights, one per residue: how much of the model's pooled
                     attention a residue gets, as a multiple of the protein's average (1 = average; what finch gui
                     shades). In JSON: \"sequence\" and \"attention\" in each protein; with a table in FILE: a second
                     table beside it (results.tsv -> results.attention.tsv: protein, sequence, weights); in a .npz:
                     arrays attention and residues, the proteins' one after another; printed after a protein's
                     terms otherwise
  --attention-heads  --attention, and each pooling head's own weights with it (the composite is their mix; same
                     unit: divide by the protein's length for weights that sum to 1). In JSON: \"attention_heads\",
                     a list per head; in the second table: a column attention_heads, the heads separated by |; in
                     a .npz: an array attention_heads of residues x heads
  --model FILE|NAME  weights file (default: a finch*.safetensors next to the program, in the current folder or in
                     finch's download folder; with several, the smallest; NAME picks by a part of the file name, e.g.
                     3b)
  --device D         auto (default: Metal on macOS, else an NVIDIA card through CUDA, else a GPU through Vulkan,
                     else the CPU; each only if it works), gpu (Metal, CUDA or Vulkan GPU, else stop), cpu, metal,
                     cuda, vulkan, ref (slow reference); metal:NAME, cuda:NAME, vulkan:NAME, gpu:NAME pick a GPU by
                     index or by a part of its name (gpu:NAME: Metal, then CUDA, then Vulkan)
  --gpus G           NVIDIA cards to use together, for auto and cuda: auto (default: every card of the best kind, so
                     results do not depend on which card ran which protein), all (also cards of other kinds), N (the
                     N best), or card indices such as 0,2 (finch info lists them; CUDA_VISIBLE_DEVICES is respected)
  --threads N        CPU threads (default: all)
  --on NAME          run on another computer over ssh: a workstation, or a cluster's GPU through its scheduler (finch
                     remote --help); the input is read and the table written here, and the options above apply there
Scores are propagated up the ontology: a term scores at least as much as its more specific terms.";

pub(crate) struct Args {
    input: Option<String>,
    literal_input: bool, // true when `--` preceded the input (never interpret as a subcommand)
    more: Vec<String>, // more input files after the first
    out: Option<PathBuf>,
    top: Option<usize>,
    min_score: Option<f32>,
    no_parents: bool,
    attention: bool,        // --attention: the per-residue attention weights too
    heads: bool,            // --attention-heads: and each pooling head's own
    model: Option<String>,
    device: String,
    gpus: String,
    threads: usize,
    isa: String,
    batch_tokens: usize,
    format: Option<Format>, // --format, else from the -o name
    json: bool,             // --json (for `finch info --json`)
    on: Option<String>,     // --on NAME: run on that remote (remote.rs)
    threads_set: bool,      // --threads was given (with --on it is the remote's)
}

/// The output format: tab- or comma-separated, a JSON array, JSON Lines (one protein per line), GAF 2.2, or the
/// whole score matrix as a NumPy .npz file (npz.rs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Format {
    Tsv,
    Csv,
    Json,
    Jsonl,
    Gaf,
    Npz,
}

impl Format {
    fn parse(s: &str) -> Option<Format> {
        Some(match s.to_ascii_lowercase().as_str() {
            "tsv" | "txt" | "tab" => Format::Tsv,
            "csv" => Format::Csv,
            "json" => Format::Json,
            "jsonl" | "ndjson" => Format::Jsonl,
            "gaf" => Format::Gaf,
            "npz" => Format::Npz,
            _ => return None,
        })
    }
}

/// Howard Hinnant's civil-from-days algorithm: days since 1970-01-01 to (year, month, day).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + i64::from(m <= 2), m as u32, d as u32)
}

fn gaf_date() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let (y, m, d) = civil_from_days(secs.div_euclid(86400));
    format!("{y:04}{m:02}{d:02}")
}

fn write_gaf_header(out: &mut dyn Write) -> std::io::Result<()> {
    writeln!(out, "!gaf-version: 2.2")?;
    writeln!(out, "!generated-by: finch {}", env!("CARGO_PKG_VERSION"))
}

fn gaf_row(id: &str, go_id: &str, date: &str) -> String {
    let id = id.replace(['\t', '\n', '\r'], " ");
    [
        "finch",
        &id,
        &id,
        "enables",
        go_id,
        "finch:predict",
        "IEA",
        "",
        "F",
        "",
        "",
        "protein",
        "",
        date,
        "finch",
        "",
        "",
    ]
    .join("\t")
}

struct PartialState {
    partial: PathBuf,
    ckpt: Option<PathBuf>,
    side: Option<(PathBuf, PathBuf)>, // --attention's second table: its .partial, and the name it gets in the end
}

/// The table being written (FILE.partial until the run is over) and its checkpoint sidecar (when resumable).
/// Removed when finch stops on an error before any protein is checkpointed; preserved once progress exists.
static PARTIAL: std::sync::Mutex<Option<PartialState>> = std::sync::Mutex::new(None);
static PARTIAL_DONE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A message for people: "No such file or directory (os error 2)" without the system's error number.
pub fn plain(msg: &str) -> String {
    match msg.find(" (os error ") {
        Some(i) => format!("{}{}", &msg[..i], msg[i..].split_once(')').map_or("", |x| x.1)),
        None => msg.to_string(),
    }
}

fn fail(msg: &str) -> ! {
    let msg = plain(msg);
    eprintln!("finch: {msg}");
    if let Some(state) = PARTIAL.lock().unwrap_or_else(|e| e.into_inner()).take() {
        if state.ckpt.is_none() || PARTIAL_DONE.load(std::sync::atomic::Ordering::SeqCst) == 0 {
            let _ = std::fs::remove_file(&state.partial);
            if let Some(ckpt) = &state.ckpt {
                let _ = std::fs::remove_file(ckpt);
            }
            if let Some((side, _)) = &state.side {
                let _ = std::fs::remove_file(side);
            }
        }
    }
    exit(1)
}

/// The result of writing the results: a closed pipe (`finch proteins.fasta | head`) ends finch quietly; another
/// failure (a full disk) is an error, not a panic.
fn written(r: std::io::Result<()>) {
    if let Err(e) = r {
        if e.kind() == std::io::ErrorKind::BrokenPipe {
            exit(0)
        }
        fail(&format!("cannot write the results: {e}"))
    }
}

fn parse(argv: &[String]) -> Args {
    let mut a = Args { input: None, literal_input: false, more: Vec::new(), out: None, top: None, min_score: None, no_parents: false, attention: false, heads: false, model: None,
                       device: "auto".into(), gpus: "auto".into(), threads: 0, isa: "auto".into(), batch_tokens: 0, format: None, json: false, on: None, threads_set: false };
    let mut it = argv.iter();
    let mut after_dashdash = false;
    while let Some(arg) = it.next() {
        if after_dashdash {
            if a.input.is_none() {
                a.input = Some(arg.to_string());
                a.literal_input = true;
            } else {
                a.more.push(arg.to_string());
            }
            continue;
        }
        let mut val = || it.next().cloned().unwrap_or_else(|| fail(&format!("{arg} needs a value")));
        fn num<T: std::str::FromStr>(s: String, arg: &str) -> T {
            s.parse().unwrap_or_else(|_| fail(&format!("{arg}: bad value {s}")))
        }
        match arg.as_str() {
            "--" => after_dashdash = true,
            "-h" | "--help" => {
                println!("{HELP}");
                exit(0)
            }
            "-V" | "--version" => {
                println!("finch {}", env!("CARGO_PKG_VERSION"));
                exit(0)
            }
            "-o" | "--out" => a.out = Some(PathBuf::from(val())),
            "--top" => a.top = Some(num::<usize>(val(), arg)).filter(|&n| n > 0).or_else(|| fail("--top: at least 1")),
            "--min-score" => a.min_score = Some(num::<f32>(val(), arg)).filter(|x| (0.0..=1.0).contains(x)).or_else(|| fail("--min-score: a score from 0 to 1")),
            "--no-parents" => a.no_parents = true,
            "--attention" => a.attention = true,
            "--attention-heads" => (a.attention, a.heads) = (true, true),
            "--model" => a.model = Some(val()),
            "--device" => a.device = val().to_lowercase(),
            "--gpus" => a.gpus = val(),
            "--threads" => {
                a.threads = num(val(), arg);
                a.threads_set = true;
            }
            "--on" => a.on = Some(val()),
            "--isa" => a.isa = val(),
            "--batch-tokens" => a.batch_tokens = num(val(), arg),
            "--format" => a.format = Some(Format::parse(&val()).unwrap_or_else(|| fail("--format: tsv, csv, json, jsonl, gaf or npz"))),
            "--json" => a.json = true,
            s if s.starts_with('-') && s.len() > 1 => fail(&format!("unknown option {s} (finch --help)")),
            s if a.input.is_none() => a.input = Some(s.to_string()),
            s => a.more.push(s.to_string()),
        }
    }
    if a.threads == 0 {
        a.threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    }
    a
}

/// The weights file: --model as a path, else FINCH_MODEL, else finch*.safetensors next to the program, in the
/// current folder or in the download folder (the smallest, or the one whose name contains --model).
fn find_model(want: Option<&str>) -> PathBuf {
    let want = want.map(str::to_string).or_else(|| std::env::var("FINCH_MODEL").ok());
    if let Some(w) = &want {
        if Path::new(w).is_file() {
            return PathBuf::from(w);
        }
    }
    let wl = want.as_deref().map(str::to_lowercase);
    let found: Vec<_> = weights::discover(None)
        .into_iter()
        .filter(|(_, p)| wl.as_ref().map_or(true, |w| p.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains(w))))
        .collect();
    // a file cut short (an unfinished download) is passed over, so that a whole one next to it is used
    let (whole, cut): (Vec<_>, Vec<_>) = found.into_iter().partition(|(_, p)| weights::check(p).is_ok());
    if whole.is_empty() {
        if let Some((_, p)) = cut.first() {
            fail(&weights::check(p).unwrap_err());
        }
    }
    for (_, p) in &cut {
        eprintln!("finch: {}", weights::check(p).unwrap_err());
    }
    match (whole.first(), want) {
        (Some((_, p)), _) => {
            if whole.len() > 1 {
                let others: Vec<String> = whole[1..].iter().map(|(_, p)| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
                eprintln!("using {} (also here: {}; choose with --model)", p.file_name().unwrap().to_string_lossy(), others.join(", "));
            }
            p.clone()
        }
        (None, Some(w)) => fail(&format!("no weights file matches {w}")),
        (None, None) => fail("no weights file found: run finch download (or put finch-650m.safetensors next to the program, or give --model FILE)"),
    }
}

pub(crate) struct DeviceOpts {
    pub device: String,
    pub gpus: String,
    pub threads: usize,
    pub isa: String,
}

pub(crate) enum Backend {
    Cpu { int16: bool, kernels: Box<dyn Kernels> },
    Vulkan { gpu: vk::Gpu, kernels: Box<dyn Kernels> },
    Metal(metal::Gpu),
    Cuda(cuda::Gpu),
    CudaMulti(gpus::Gpus),
}

pub(crate) struct Device {
    pub name: String,
    pub backend: Backend,
    threads: usize,
    isa: cpu::Isa,
    /// Lazily instantiated CPU kernels for GPU backends (only spawned if a single protein OOMs or a GPU fails mid-run).
    fallback_cpu: Option<Box<dyn Kernels>>,
}

/// The NVIDIA cards `--gpus` asks for (CUDA indices, best first).
fn cuda_cards(g: &str) -> Result<Vec<usize>, String> {
    let order = cuda::order()?;
    let Some(best) = order.first() else { return Err("no CUDA device on this computer".into()) };
    let bad = || format!("--gpus {g}: auto, all, a number of cards, or card indices such as 0,2 (finch info lists the cards)");
    Ok(match g {
        // cards of another compute capability run other kernels, whose results differ in the last digits
        "auto" => order.iter().filter(|c| c.2 == best.2).map(|c| c.0).collect(),
        "all" => order.iter().map(|c| c.0).collect(),
        _ if g.contains(',') => {
            let mut list = Vec::new();
            for x in g.split(',').map(str::trim).filter(|x| !x.is_empty()) {
                let i: usize = x.parse().map_err(|_| bad())?;
                if !order.iter().any(|c| c.0 == i) {
                    return Err(format!("--gpus {g}: there is no NVIDIA card {i} here (finch info lists them)"));
                }
                if !list.contains(&i) {
                    list.push(i);
                }
            }
            if list.is_empty() {
                return Err(bad());
            }
            list
        }
        _ => {
            let n: usize = g.parse().ok().filter(|&n| n > 0).ok_or_else(bad)?;
            if n > order.len() {
                return Err(format!("--gpus {n}: this computer has {} NVIDIA card{} (finch info lists them)", order.len(), if order.len() == 1 { "" } else { "s" }));
            }
            order[..n].iter().map(|c| c.0).collect()
        }
    })
}

impl Device {
    pub(crate) fn cpu(threads: usize, isa: cpu::Isa) -> Device {
        let (name, kernels) = fast::kernels(threads, isa);
        Device { name, backend: Backend::Cpu { int16: true, kernels }, threads, isa, fallback_cpu: None }
    }

    fn fallback_kernels(&mut self) -> &mut Box<dyn Kernels> {
        let (threads, isa) = (self.threads, self.isa);
        self.fallback_cpu.get_or_insert_with(|| fast::kernels(threads, isa).1)
    }

    fn switch_to_cpu(&mut self) {
        let kernels = self.fallback_cpu.take().unwrap_or_else(|| fast::kernels(self.threads, self.isa).1);
        self.backend = Backend::Cpu { int16: true, kernels };
        self.name = "CPU".to_string();
    }

    fn try_open(opts: &DeviceOpts, m: &Arc<Model>) -> Result<Device, String> {
        let isa = cpu::Isa::select(&opts.isa)?;
        let (threads, d) = (opts.threads, opts.device.as_str());
        let debug = std::env::var_os("FINCH_DEBUG").is_some();
        let gpu = d == "gpu" || d.starts_with("gpu:"); // Metal (macOS), CUDA, else Vulkan
        let mut no_metal = String::new();
        let mut no_cuda = String::new();

        if cfg!(target_os = "macos") && (d == "auto" || d == "metal" || d.starts_with("metal:") || gpu) {
            match metal::Gpu::open(m, d.strip_prefix("metal:").or(d.strip_prefix("gpu:"))) {
                Ok(g) => {
                    let mut dev = Device { name: g.name.clone(), backend: Backend::Metal(g), threads, isa, fallback_cpu: None };
                    if d != "auto" {
                        return Ok(dev);
                    }
                    if !passes(tolerance(&dev), check(m, &mut dev, 2)) || !matches!(dev.backend, Backend::Metal(_)) {
                        eprintln!("{} does not reproduce the reference scores; not using it", dev.name);
                    } else {
                        let gpu_speed = match &dev.backend { Backend::Metal(g) => g.speed(), _ => 0.0 };
                        let cpu_dev = Device::cpu(threads, isa);
                        let cpu_spd = match &cpu_dev.backend { Backend::Cpu { kernels, .. } => cpu_speed(m, kernels.as_ref()), _ => 0.0 };
                        if debug {
                            eprintln!("speed of the largest layer: Metal {:.0} GFLOP/s, CPU {:.0} GFLOP/s", gpu_speed / 1e9, cpu_spd / 1e9);
                        }
                        return Ok(if gpu_speed >= cpu_spd { dev } else { cpu_dev });
                    }
                }
                Err(e) if gpu => no_metal = e,
                Err(e) if d != "auto" => return Err(format!("Metal: {e}")),
                Err(e) if debug => eprintln!("no Metal: {e}"),
                Err(_) => {}
            }
        } else if d == "metal" || d.starts_with("metal:") {
            return Err("Metal: only available on macOS".into());
        }

        if d == "auto" || d == "cuda" || d.starts_with("cuda:") || gpu {
            let opened: Result<Backend, String> = match d.strip_prefix("cuda:").or(d.strip_prefix("gpu:")) {
                Some(_) if opts.gpus != "auto" => return Err("--device cuda:NAME / gpu:NAME is one card; for several use --device cuda --gpus LIST".into()),
                Some(text) => cuda::Gpu::open(m, Some(text)).map(Backend::Cuda),
                None => {
                    let t = Instant::now();
                    let found = cuda_cards(&opts.gpus);
                    let found_in = t.elapsed().as_secs_f64();
                    found.and_then(|list| {
                        if list.len() == 1 { cuda::Gpu::open_index(m, list[0]).map(Backend::Cuda) } else { gpus::Gpus::open(m, &list).map(Backend::CudaMulti) }
                    }).map(|mut b| {
                        match &mut b {
                            Backend::Cuda(g) => g.startup = format!("finding the cards {found_in:.2} s, {}", g.startup),
                            Backend::CudaMulti(g) => g.startup = format!("finding the cards {found_in:.2} s, {}", g.startup),
                            _ => {}
                        }
                        b
                    })
                }
            };
            match opened {
                Ok(Backend::Cuda(g)) => {
                    let mut dev = Device { name: g.name.clone(), backend: Backend::Cuda(g), threads, isa, fallback_cpu: None };
                    if d != "auto" || (passes(tolerance(&dev), check(m, &mut dev, 2)) && matches!(dev.backend, Backend::Cuda(_))) {
                        return Ok(dev);
                    }
                    eprintln!("{} does not reproduce the reference scores; not using it", dev.name);
                }
                Ok(Backend::CudaMulti(mut g)) => {
                    if d == "auto" {
                        for (w, r) in check_each(m, &mut g, 2).into_iter().enumerate() {
                            let good = matches!(r, Some(Ok(e)) if passes(TOLERANCE_CUDA, e));
                            match r {
                                Some(Ok(_)) if !good => eprintln!("{} does not reproduce the reference scores; not using it", g.card_name(w)),
                                Some(Err(e)) => eprintln!("{}: {e}; not using it", g.card_name(w)),
                                _ => {}
                            }
                            if !good {
                                g.retire(w);
                            }
                        }
                    }
                    if g.pool.alive() > 0 {
                        return Ok(Device { name: g.name.clone(), backend: Backend::CudaMulti(g), threads, isa, fallback_cpu: None });
                    }
                    eprintln!("no NVIDIA card reproduces the reference scores; not using them");
                }
                Ok(_) => unreachable!(),
                Err(e) if opts.gpus != "auto" => return Err(if e.starts_with("--gpus ") { e } else { format!("--gpus {}: {e}", opts.gpus) }),
                Err(e) if gpu => no_cuda = e,
                Err(e) if d != "auto" => return Err(format!("CUDA: {e}")),
                Err(e) if e.contains("out of GPU memory") => eprintln!("not using the NVIDIA card: too little free memory for this model ({e})"),
                Err(e) if debug => eprintln!("no CUDA: {e}"),
                Err(_) => {}
            }
        }

        match d {
            "ref" => Ok(Device { name: "reference arithmetic (slow)".into(), backend: Backend::Cpu { int16: false, kernels: Box::new(ops::Reference) }, threads, isa, fallback_cpu: None }),
            "cpu" => Ok(Device::cpu(threads, isa)),
            _ if d == "auto" || d == "vulkan" || d.starts_with("vulkan:") || gpu => {
                match vk::Gpu::open(m, d.strip_prefix("vulkan:").or(d.strip_prefix("gpu:"))) {
                    Ok(g) => {
                        let kernels = fast::kernels(threads, isa).1;
                        let mut dev = Device { name: g.name.clone(), backend: Backend::Vulkan { gpu: g, kernels }, threads, isa, fallback_cpu: None };
                        if d != "auto" {
                            return Ok(dev);
                        }
                        if !passes(tolerance(&dev), check(m, &mut dev, 2)) || !matches!(dev.backend, Backend::Vulkan { .. }) {
                            eprintln!("{} does not reproduce the reference scores; using the CPU", dev.name);
                            return Ok(Device::cpu(threads, isa));
                        }
                        let (gpu_speed, cpu_spd) = match &dev.backend {
                            Backend::Vulkan { gpu, kernels } => (gpu.speed(), cpu_speed(m, kernels.as_ref())),
                            _ => (0.0, 0.0),
                        };
                        if debug {
                            eprintln!("speed of the largest layer: GPU {:.0} GFLOP/s, CPU {:.0} GFLOP/s", gpu_speed / 1e9, cpu_spd / 1e9);
                        }
                        Ok(if gpu_speed >= cpu_spd { dev } else { Device::cpu(threads, isa) })
                    }
                    Err(e) if d == "auto" => {
                        if debug {
                            eprintln!("no GPU: {e}");
                        }
                        Ok(Device::cpu(threads, isa))
                    }
                    Err(e) if gpu => Err(if !no_metal.is_empty() {
                        format!("no usable GPU (Metal: {no_metal}; Vulkan: {e})")
                    } else {
                        format!("no usable GPU (CUDA: {no_cuda}; Vulkan: {e})")
                    }),
                    Err(e) => Err(format!("Vulkan: {e}")),
                }
            }
            _ => Err(format!("unknown --device {d} (auto, gpu, cpu, metal, cuda, vulkan, metal:NAME, cuda:NAME, vulkan:NAME, gpu:NAME, ref)")),
        }
    }

    pub(crate) fn budget(&self) -> usize {
        match &self.backend {
            Backend::Cuda(g) => g.batch_tokens(),
            Backend::CudaMulti(g) => g.budget,
            Backend::Metal(g) => g.batch_tokens(),
            Backend::Vulkan { gpu, .. } => gpu.batch_tokens(),
            Backend::Cpu { .. } => 4096,
        }
    }

    fn is_full_gpu(&self) -> bool {
        matches!(self.backend, Backend::Cuda(_) | Backend::CudaMulti(_) | Backend::Metal(_))
    }

    pub(crate) fn cards_alive(&self) -> usize {
        match &self.backend {
            Backend::CudaMulti(g) => g.pool.alive().max(1),
            _ => 1,
        }
    }

    fn startup(&self) -> Option<&str> {
        match &self.backend {
            Backend::Cuda(g) => Some(&g.startup),
            Backend::CudaMulti(g) => Some(&g.startup),
            Backend::Metal(g) => Some(&g.startup),
            _ => None,
        }
    }

    pub(crate) fn path(&self) -> &'static str {
        match &self.backend {
            Backend::Cuda(_) | Backend::CudaMulti(_) => "cuda",
            Backend::Metal(_) => "metal",
            Backend::Vulkan { .. } => "vulkan",
            Backend::Cpu { int16: true, .. } => "cpu-int16",
            Backend::Cpu { int16: false, .. } => "cpu",
        }
    }

    fn encode(&mut self, m: &Model, ids: &[u32], spans: &[Span]) -> Vec<f32> {
        let _t = timer::Timer::start("encode");
        if let Backend::Vulkan { gpu, .. } = &mut self.backend {
            match gpu.encode(m, ids, spans) {
                Ok(hidden) => return hidden,
                Err(e) => {
                    eprintln!("{}: {e}; continuing on the CPU", self.name);
                    if let Backend::Vulkan { kernels, .. } = std::mem::replace(&mut self.backend, Backend::Cpu { int16: true, kernels: Box::new(ops::Reference) }) {
                        self.backend = Backend::Cpu { int16: true, kernels };
                    }
                    self.name = "CPU".to_string();
                }
            }
        }
        let k: &dyn Kernels = match &self.backend {
            Backend::Cpu { kernels, .. } | Backend::Vulkan { kernels, .. } => kernels.as_ref(),
            _ => unreachable!("encode is only called on CPU or Vulkan"),
        };
        ops::encode(k, m, ids, spans)
    }

    fn head_kernels(&self) -> &dyn Kernels {
        match &self.backend {
            Backend::Cpu { kernels, .. } | Backend::Vulkan { kernels, .. } => kernels.as_ref(),
            _ => unreachable!("head_kernels is only called on CPU or Vulkan"),
        }
    }
}

/// Floating-point operations per second of the CPU kernels on the first layer's MLP input, 256 tokens (best of 3).
fn cpu_speed(m: &Model, k: &dyn Kernels) -> f64 {
    let Some(lin) = m.layers.first().map(|l| &l.fc1) else { return 0.0 };
    let (x, mut y) = (vec![0f32; 256 * lin.n_in], vec![0f32; 256 * lin.n_out]);
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t = Instant::now();
        k.linear(&x, lin, ops::Act::GeluTanh, false, &mut y);
        best = best.min(t.elapsed().as_secs_f64());
    }
    2.0 * (256 * lin.n_in * lin.n_out) as f64 / best.max(1e-9)
}

/// Proteins per length-bucketing chunk (used uniformly by CLI and GUI).
const CHUNK_PROTEINS: usize = 512;

/// Approximate encoder compute work (GFLOPs) for a protein of `residues` residues on model `m`.
pub(crate) fn protein_work(m: &Model, residues: usize) -> f64 {
    if residues == 0 {
        return 0.0;
    }
    let w = m.width as f64;
    let ffn = m.ffn as f64;
    let layers = m.layers.len().max(1) as f64;
    let linear_per_tok = 2.0 * (4.0 * w * w + 2.0 * w * ffn);
    let attn_per_pair = 4.0 * w;
    let flops: f64 = seq::windows(residues, m.window)
        .into_iter()
        .map(|(_, size)| {
            let l = (size + 2) as f64;
            l * linear_per_tok + l * l * attn_per_pair
        })
        .sum();
    (flops * layers) / 1e9
}

/// What the model says about one protein: `raw` scores (terms), before the ontology, plus optional per-residue
/// composite attention `focus` (filled only when asked for: --attention, the GUI, FINCH_FOCUS) and, with it, each
/// pooling head's own weights `heads` (heads x residues, head after head; --attention-heads writes them).
pub(crate) struct Scores {
    pub raw: Vec<f32>,
    pub focus: Vec<f32>,
    pub heads: Vec<f32>,
}

impl Scores {
    /// `packed`: what `ops::Focus::finish` gave for the protein (nothing, when it was not asked for).
    fn new(m: &Model, raw: Vec<f32>, packed: Vec<f32>) -> Scores {
        let (focus, heads) = ops::unpack_focus(packed, m.pool_heads);
        Scores { raw, focus, heads }
    }
}

/// The windows of a protein of `length` residues for the GPU path, which joins them on the device: (first residue,
/// weight of each residue of the window in the joined state). Layout and weights are `seq::windows` and `seq::join`'s.
fn plan(length: usize, window: usize) -> Vec<(usize, Vec<f32>)> {
    let windows = seq::windows(length, window);
    windows.iter().map(|w| w.0).zip(seq::join_weights(&windows)).collect()
}

/// Builds a batch of whole proteins in input order, up to `budget` tokens (a longer protein alone) and
/// `cuda::BATCH_PROTEINS` proteins. `FINCH_BATCH_PROTEINS` (hidden, for tests): fewer proteins per batch.
fn gpu_batch(m: &Model, seqs: &[String], k: usize, budget: usize) -> ops::Batch {
    let most = std::env::var("FINCH_BATCH_PROTEINS").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0)
        .map_or(cuda::BATCH_PROTEINS, |n: usize| n.min(cuda::BATCH_PROTEINS));
    let mut batch = ops::Batch::new();
    while k + batch.proteins() < seqs.len() && batch.proteins() < most {
        let p = k + batch.proteins();
        let plan = plan(seqs[p].chars().count(), m.window);
        let tokens: usize = plan.iter().map(|(_, w)| w.len() + 2).sum();
        if batch.proteins() > 0 && batch.ids.len() + tokens > budget {
            break;
        }
        batch.add(m, &seq::tokens(m, &seqs[p]), &plan);
    }
    batch
}

/// Emits one full-GPU batch's proteins in order.
fn emit_batch(m: &Model, k: usize, n: usize, scores: &[f32], focuses: &mut [Vec<f32>], emit: &mut dyn FnMut(usize, Scores)) {
    let terms = m.terms.len();
    for i in 0..n {
        let focus = focuses.get_mut(i).map(std::mem::take).unwrap_or_default();
        emit(k + i, Scores::new(m, scores[i * terms..(i + 1) * terms].to_vec(), focus));
    }
}

/// Reads the scores of a pending CUDA batch (none: nothing to do) and emits its proteins; on error, switches `dev`
/// to the CPU and returns `Err(at)`, the first protein not done.
fn finish_cuda_pending(m: &Model, dev: &mut Device, pending: Option<(usize, usize, cuda::Pending)>, k: &mut usize, emit: &mut dyn FnMut(usize, Scores)) -> Result<(), usize> {
    let Some((pk, pn, p)) = pending else { return Ok(()) };
    let timer = timer::Timer::start("cuda_pass");
    let res = match &mut dev.backend {
        Backend::Cuda(g) => g.finish(p),
        _ => unreachable!(),
    };
    drop(timer);
    match res {
        Ok((scores, mut focuses)) => {
            emit_batch(m, pk, pn, &scores, &mut focuses, emit);
            *k = pk + pn;
            Ok(())
        }
        Err(e) => {
            eprintln!("{}: {e}; continuing on the CPU", dev.name);
            dev.switch_to_cpu();
            Err(pk)
        }
    }
}

/// The full-GPU path of `run` on one device (a CUDA card or Metal): batches of whole proteins, everything on the
/// device. `pipelined` (a CUDA card): a batch is started before the scores (and focus) of the one before are read, so
/// that the CPU's work on batch N+1 and its upload overlap the card's work on batch N. Out of memory: smaller
/// batches, and a protein that does not fit alone goes to the CPU. Returns how many proteins it did: all of them,
/// unless the device failed (the device is then the CPU, and the caller finishes there).
fn run_full_gpu(m: &Model, dev: &mut Device, seqs: &[String], mut budget: usize, want_focus: bool, pipelined: bool, emit: &mut dyn FnMut(usize, Scores)) -> usize {
    enum Started {
        Pending(cuda::Pending),
        Done(Vec<f32>, Vec<Vec<f32>>),
    }
    let on_cuda = matches!(dev.backend, Backend::Cuda(_));
    let fail_at = if on_cuda { gpus::injected(1)[0] } else { None };
    // proteins emitted, proteins handed to the device (the pending batch's are in between), batches started
    let (mut k, mut next_k, mut count) = (0, 0, 0);
    let mut pending: Option<(usize, usize, cuda::Pending)> = None;
    while k < seqs.len() {
        if next_k == seqs.len() {
            // nothing left to start: the last batch's scores
            if let Err(at) = finish_cuda_pending(m, dev, pending.take(), &mut k, emit) {
                return at;
            }
            continue;
        }
        let batch = gpu_batch(m, seqs, next_k, budget);
        let n = batch.proteins();
        let timer = timer::Timer::start(if on_cuda { "cuda_pass" } else { "metal_pass" });
        count += 1;
        let started = if fail_at == Some(count) {
            Err(format!("failure injected at its batch {count} (FINCH_CUDA_FAIL)"))
        } else {
            match &mut dev.backend {
                Backend::Cuda(g) if pipelined => g.begin(&batch, want_focus).map(Started::Pending),
                Backend::Cuda(g) => g.forward(&batch, want_focus).map(|(s, f)| Started::Done(s, f)),
                Backend::Metal(g) => g.forward(&batch, want_focus.then_some(m)).map(|(s, f)| Started::Done(s, f)),
                _ => unreachable!(),
            }
        };
        drop(timer);
        // the batch before comes first, whatever became of this one
        if let Err(at) = finish_cuda_pending(m, dev, pending.take(), &mut k, emit) {
            return at;
        }
        match started {
            Ok(Started::Pending(handle)) => {
                pending = Some((next_k, n, handle));
                next_k += n;
            }
            Ok(Started::Done(scores, mut focuses)) => {
                emit_batch(m, k, n, &scores, &mut focuses, emit);
                k += n;
                next_k = k;
            }
            Err(e) if e.contains("out of GPU memory") && n > 1 => {
                // the device has less memory free than when it was opened: smaller batches
                budget = (batch.ids.len() / 2).max(1);
                eprintln!("{}: {e}; going on with batches of {budget} tokens", dev.name);
            }
            Err(e) if e.contains("out of GPU memory") => {
                // one protein too long for the device's memory: it alone on the CPU, the rest on the device
                eprintln!("{}: {e}; protein {} ({} residues) does not fit on the {}: computing it on the CPU",
                          dev.name, k + 1, seqs[k].chars().count(), if on_cuda { "card" } else { "GPU" });
                on_cpu(m, dev.fallback_kernels(), &seqs[k], want_focus, &mut |s| emit(k, s));
                k += 1;
                next_k = k;
            }
            Err(e) => {
                eprintln!("{}: {e}; continuing on the CPU", dev.name);
                dev.switch_to_cpu();
                return k;
            }
        }
    }
    k
}

/// Multi-card CUDA loop (`gpus.rs`): shared work queue, ordered emission, and per-protein CPU fallback on OOM.
fn run_gpus(m: &Model, dev: &mut Device, seqs: &[String], budget: usize, want_focus: bool, emit: &mut dyn FnMut(usize, Scores)) -> usize {
    let (threads, isa) = (dev.threads, dev.isa);
    let fallback = &mut dev.fallback_cpu;
    let Backend::CudaMulti(g) = &mut dev.backend else { unreachable!() };
    let terms = m.terms.len();
    let (mut k, mut done) = (0, 0);
    let window = g.window();
    g.limit.store(usize::MAX, std::sync::atomic::Ordering::SeqCst);
    let limit = g.limit.clone();
    let name = g.name.clone();
    let finished = g.pool.run(window, || {
        if k >= seqs.len() {
            return None;
        }
        let _t = timer::Timer::start("batches");
        let batch = gpu_batch(m, seqs, k, budget.min(limit.load(std::sync::atomic::Ordering::SeqCst)));
        let first = k;
        k += batch.proteins();
        Some((first, Arc::new(batch), want_focus))
    }, |(first, batch, _), mut out| {
        let _t = timer::Timer::start("emit");
        for i in 0..batch.proteins() {
            let p = first + i;
            if out.unfit.contains(&i) {
                eprintln!("{name}: out of GPU memory; protein {} ({} residues) does not fit on the card: computing it on the CPU", p + 1, seqs[p].chars().count());
                let kernels = fallback.get_or_insert_with(|| fast::kernels(threads, isa).1);
                on_cpu(m, kernels, &seqs[p], want_focus, &mut |s| emit(p, s));
            } else {
                let focus = out.focus.get_mut(i).map(std::mem::take).unwrap_or_default();
                emit(p, Scores::new(m, out.scores[i * terms..(i + 1) * terms].to_vec(), focus));
            }
        }
        done = first + batch.proteins();
    });
    g.rename();
    dev.name = g.name.clone();
    if finished {
        return seqs.len();
    }
    eprintln!("no CUDA card left; continuing on the CPU");
    dev.switch_to_cpu();
    done
}

/// One protein on the CPU with `kernels`, for a protein too long for GPU memory; unwind-safe on GUI cancel.
fn on_cpu(m: &Model, kernels: &mut Box<dyn Kernels>, seq: &String, want_focus: bool, emit: &mut dyn FnMut(Scores)) {
    let mut cpu = Device {
        name: "CPU".into(),
        backend: Backend::Cpu { int16: true, kernels: std::mem::replace(kernels, Box::new(ops::Reference)) },
        threads: 1,
        isa: cpu::Isa::Scalar,
        fallback_cpu: None,
    };
    let budget = cpu.budget();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_slice(m, &mut cpu, std::slice::from_ref(seq), budget, want_focus, &mut |_, s| emit(s))));
    if let Backend::Cpu { kernels: k, .. } = cpu.backend {
        *kernels = k;
    }
    if let Err(e) = r {
        std::panic::resume_unwind(e);
    }
}

/// Runs a slice of proteins through the active device in slice order without reordering.
fn run_slice(m: &Model, dev: &mut Device, seqs: &[String], budget: usize, want_focus: bool, emit: &mut dyn FnMut(usize, Scores)) {
    struct Win {
        protein: usize,
        start: usize,
        size: usize,
        last: bool,
    }
    let full_gpu = dev.is_full_gpu();
    let done = match &dev.backend {
        Backend::CudaMulti(_) => run_gpus(m, dev, seqs, budget, want_focus, emit),
        Backend::Cuda(_) | Backend::Metal(_) => {
            let pipelined = matches!(dev.backend, Backend::Cuda(_)) && std::env::var_os("FINCH_CUDA_SYNC").is_none();
            run_full_gpu(m, dev, seqs, budget, want_focus, pipelined, emit)
        }
        Backend::Cpu { .. } | Backend::Vulkan { .. } => 0,
    };
    let budget = if full_gpu { dev.budget() } else { budget }; // after a GPU's failure: the CPU's batches
    let mut wins = Vec::new();
    for (p, s) in seqs.iter().enumerate().skip(done) {
        let w = seq::windows(s.chars().count(), m.window);
        for (i, &(start, size)) in w.iter().enumerate() {
            wins.push(Win { protein: p, start, size, last: i + 1 == w.len() });
        }
    }
    let mut states: Vec<f32> = Vec::new(); // joined residue states of the protein whose windows are not all done yet
    let mut k = 0;
    while k < wins.len() {
        let mut n = 1;
        let mut tokens = wins[k].size + 2;
        while k + n < wins.len() && tokens + wins[k + n].size + 2 <= budget {
            tokens += wins[k + n].size + 2;
            n += 1;
        }
        let batch = &wins[k..k + n];
        k += n;
        let (mut ids, mut spans) = (Vec::with_capacity(tokens), Vec::with_capacity(n));
        for w in batch {
            let chars: String = seqs[w.protein].chars().skip(w.start).take(w.size).collect();
            spans.push(Span { start: ids.len(), len: w.size + 2 });
            ids.push(m.cls);
            ids.extend(seq::tokens(m, &chars));
            ids.push(m.eos);
        }
        let width = m.width;
        let hidden = dev.encode(m, &ids, &spans);
        for (w, s) in batch.iter().zip(&spans) {
            seq::join(&mut states, &hidden[(s.start + 1) * width..(s.start + s.len - 1) * width], w.start, width);
            if w.last {
                let _t = timer::Timer::start("head");
                let (pooled, focus) = ops::pool_and_focus(m, &states, true, want_focus);
                let logits = ops::head(dev.head_kernels(), m, &pooled);
                states.clear();
                emit(w.protein, Scores::new(m, sigmoid(&logits), focus));
            }
        }
    }
}

/// Runs the proteins through the model with unified chunked length-bucketing (`CHUNK_PROTEINS`): each chunk is
/// sorted longest-first for the backend and emitted to `emit(orig_idx, scores)` in exact original input order.
pub(crate) fn run_opts(
    m: &Model,
    dev: &mut Device,
    seqs: &[String],
    budget: usize,
    want_focus: bool,
    mut on_progress: Option<&mut dyn FnMut(usize, bool)>,
    emit: &mut dyn FnMut(usize, Scores),
) {
    if seqs.len() <= 2 {
        run_slice(m, dev, seqs, budget, want_focus, &mut |p, s| {
            if let Some(cb) = on_progress.as_mut() {
                cb(p, true);
            }
            emit(p, s);
        });
        return;
    }
    let mut chunk_budget = budget;
    let mut base = 0;
    while base < seqs.len() {
        let end = (base + CHUNK_PROTEINS).min(seqs.len());
        let chunk_len = end - base;
        let mut order: Vec<usize> = (0..chunk_len).collect();
        order.sort_by(|&a, &b| {
            seqs[base + b].chars().count().cmp(&seqs[base + a].chars().count())
                .then_with(|| a.cmp(&b))
        });
        let sorted_seqs: Vec<String> = order.iter().map(|&i| seqs[base + i].clone()).collect();
        let mut ready: Vec<Option<Scores>> = (0..chunk_len).map(|_| None).collect();
        let mut next_emit = 0usize;
        let was_gpu = dev.is_full_gpu();
        run_slice(m, dev, &sorted_seqs, chunk_budget, want_focus, &mut |sorted_i, scores| {
            let local_i = order[sorted_i];
            let orig_i = base + local_i;
            let immediate = local_i == next_emit;
            if let Some(cb) = on_progress.as_mut() {
                cb(orig_i, immediate);
            }
            ready[local_i] = Some(scores);
            while next_emit < chunk_len {
                if let Some(s) = ready[next_emit].take() {
                    emit(base + next_emit, s);
                    next_emit += 1;
                } else {
                    break;
                }
            }
        });
        if was_gpu && !dev.is_full_gpu() {
            chunk_budget = dev.budget();
        }
        base = end;
    }
}

/// Runs the proteins through the model in input order; `emit(index, scores)` is called once per protein, in order.
/// `want_focus` (--attention): the scores come with the attention focus.
/// FINCH_FOCUS=FILE (hidden, for tests and speed checks): the attention focus is computed as the page asks for it, and
/// written to FILE, a line per protein in the order of `seqs`: its index, a tab, the values separated by spaces.
fn run(m: &Model, dev: &mut Device, seqs: &[String], budget: usize, want_focus: bool, emit: &mut dyn FnMut(usize, Scores)) {
    let Some(path) = std::env::var_os("FINCH_FOCUS") else { return run_opts(m, dev, seqs, budget, want_focus, None, emit) };
    let mut file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap_or_else(|e| fail(&format!("FINCH_FOCUS: {e}"))));
    run_opts(m, dev, seqs, budget, true, None, &mut |p, s| {
        let values: Vec<String> = s.focus.iter().map(|v| v.to_string()).collect();
        writeln!(file, "{p}\t{}", values.join(" ")).unwrap_or_else(|e| fail(&format!("FINCH_FOCUS: {e}")));
        emit(p, s);
    });
    file.flush().unwrap_or_else(|e| fail(&format!("FINCH_FOCUS: {e}")));
}

fn sigmoid(logits: &[f32]) -> Vec<f32> {
    logits.iter().map(|&x| math::sigmoid(x as f64) as f32).collect()
}

/// What a device may show in the self-test: (the largest difference from the reference scores, the average error of
/// the logits). FP32 paths (Vulkan FP32, the reference arithmetic): 2e-3 at most.
fn tolerance(dev: &Device) -> (f32, f32) {
    match &dev.backend {
        Backend::Cuda(_) | Backend::CudaMulti(_) => TOLERANCE_CUDA,
        Backend::Metal(g) if g.uses_simdgroup() => TOLERANCE_CUDA,
        Backend::Vulkan { gpu, .. } if gpu.uses_fp16() => TOLERANCE_CUDA,
        Backend::Cpu { int16: true, .. } => TOLERANCE_INT16,
        _ => (2e-3, f32::INFINITY),
    }
}

/// The CPU's int16 path rounds the input of every encoder linear layer to 16 bits (a scale per row, fast.rs). The
/// self-test measures (largest difference, logits' average error): 650M 3.1e-4 and 4.7e-4 (AVX-512), 1.2e-4 and 3.9e-4
/// (AVX2); 3B 2.5e-4 and 3.2e-4; tiny 9.4e-6 and 1.2e-5. Against the FP32 path (since removed from the CPU device) over the 21.8 M scores of the 2,500
/// development proteins (650M): mean 1.7e-7, 99.9% within 4e-5, the worst 1.6e-3. Limits: about 3 times that worst
/// score, and 5 times the logits' error.
const TOLERANCE_INT16: (f32, f32) = (5e-3, 2.5e-3);

/// The CUDA path stores activations in FP16, which moves a rare score far more than it moves scores on average.
/// Measured against the FP32 CPU path on the 2,500 development proteins (650M, 21.8 M scores, reference kernels):
/// mean 6.6e-7, 99.9% within 1.4e-4, 4 scores over 0.01, the worst 0.018, none over 0.03; per protein the largest
/// difference has median 4.7e-4 and 99th percentile 2.1e-3 (3B, 200 proteins: mean 7.5e-7, worst 3.2e-3). With the
/// optimized kernels: 650M worst 0.020, 3 over 0.01; 3B (2,500 proteins) worst 0.014, mean 7.6e-7. So a single
/// score may be off by 0.03. That alone would let a broadly wrong kernel pass, so the logits' average error
/// is limited as well: 0.01, 5 times what the self-test shows on this path (650M 2.0e-3, 3B 1.7e-3, tiny 3.2e-4; the
/// FP32 paths: 5e-6).
const TOLERANCE_CUDA: (f32, f32) = (0.03, 0.01);

fn passes(limit: (f32, f32), result: (f32, f32, f64)) -> bool {
    result.0 <= limit.0 && result.1 <= limit.1
}

/// How far propagated scores are from the reference scores (`check`).
#[derive(Default)]
struct Accuracy {
    worst: f32,
    sum: f64,
    slope: f64,
}

impl Accuracy {
    fn add(&mut self, prop: &[f32], want: &[f32]) {
        for (a, b) in prop.iter().zip(want) {
            let d = (a - b).abs();
            self.worst = if d.is_nan() { f32::INFINITY } else { self.worst.max(d) };
            self.sum += d as f64;
            self.slope += (b * (1.0 - b)) as f64;
        }
    }
    fn result(&self, seconds: f64) -> (f32, f32, f64) {
        (self.worst, (self.sum / self.slope.max(1e-30)) as f32, seconds)
    }
}

/// This device's propagated scores against the reference scores stored in the weights file, over the last `last`
/// built-in sequences (they are ordered longest first): the largest difference; the average error of the logits,
/// estimated as sum |difference| / sum s (1 - s) (a logit error e moves a score s by about s (1 - s) e, so this does
/// not depend on how many of a model's scores sit near 0); and the seconds it took.
fn check(m: &Model, dev: &mut Device, last: usize) -> (f32, f32, f64) {
    let ontology = go::Ontology::new(m).unwrap_or_else(|e| fail(&e));
    let all: Vec<String> = m.test_sequences.iter().map(|s| seq::clean(s)).collect();
    let skip = all.len().saturating_sub(last);
    let n = m.terms.len();
    let mut acc = Accuracy::default();
    let t = Instant::now();
    let budget = dev.budget();
    run(m, dev, &all[skip..], budget, false, &mut |p, s| {
        acc.add(&ontology.propagate(&s.raw), &m.test_scores[(skip + p) * n..(skip + p + 1) * n]);
    });
    acc.result(t.elapsed().as_secs_f64())
}

/// `check` on each of several cards, all at once, each on all the sequences: per card, the result or the card's
/// error (None: a card that had stopped before).
fn check_each(m: &Model, g: &mut gpus::Gpus, last: usize) -> Vec<Option<Result<(f32, f32, f64), String>>> {
    let ontology = go::Ontology::new(m).unwrap_or_else(|e| fail(&e));
    let all: Vec<String> = m.test_sequences.iter().map(|s| seq::clean(s)).collect();
    let n = m.terms.len();
    let t = Instant::now();
    let mut acc: Vec<Option<Result<Accuracy, String>>> = (0..g.cards()).map(|w| g.pool.is_alive(w).then(|| Ok(Accuracy::default()))).collect();
    let mut k = all.len().saturating_sub(last);
    while k < all.len() {
        let batch = gpu_batch(m, &all, k, g.budget);
        let p = batch.proteins();
        for (w, r) in g.pool.each(&(k, Arc::new(batch), false)).into_iter().enumerate() {
            match (r, &mut acc[w]) {
                (Some(Ok(out)), slot @ Some(Ok(_))) if !out.unfit.is_empty() => *slot = Some(Err("a self-test protein does not fit in the card's memory".into())),
                (Some(Ok(out)), Some(Ok(a))) => {
                    for i in 0..p {
                        a.add(&ontology.propagate(&out.scores[i * n..(i + 1) * n]), &m.test_scores[(k + i) * n..(k + i + 1) * n]);
                    }
                }
                (Some(Err(e)), slot @ Some(Ok(_))) => *slot = Some(Err(e)),
                _ => {}
            }
        }
        k += p;
    }
    let seconds = t.elapsed().as_secs_f64();
    acc.into_iter().map(|a| a.map(|r| r.map(|a| a.result(seconds)))).collect()
}

/// One row of `finch test`: a device or card, what it showed against the reference scores (largest difference,
/// logits' average error, seconds) or why it could not finish, and whether it passed.
pub(crate) struct TestRow {
    pub name: String,
    pub result: Result<(f32, f32, f64), String>,
    pub ok: bool,
}

/// `finch test`: the built-in sequences on the device (several cards: each runs every sequence, at once, and each
/// must pass), against the reference scores in the weights file; and the limits they are held to.
pub(crate) fn self_test(m: &Model, dev: &mut Device) -> (Vec<TestRow>, (f32, f32)) {
    let limit = tolerance(dev); // of the device asked for, also if it fails and the CPU finishes
    if let Backend::CudaMulti(g) = &mut dev.backend {
        let rows = check_each(m, g, usize::MAX).into_iter().enumerate().filter_map(|(w, r)| {
            let name = g.card_name(w).to_string();
            r.map(|r| match r {
                Ok(result) => TestRow { name, ok: passes(limit, result), result: Ok(result) },
                Err(e) => TestRow { name, ok: false, result: Err(format!("the card failed during the test: {e}")) },
            })
        }).collect();
        return (rows, limit);
    }
    let orig_name = dev.name.clone();
    let orig_path = dev.path();
    let result = check(m, dev, usize::MAX);
    // a GPU that failed part-way left the rest to the CPU: those scores pass, the GPU did not
    if matches!(orig_path, "cuda" | "metal" | "vulkan") && dev.path() != orig_path {
        let label = match orig_path { "cuda" => "CUDA", "metal" => "Metal", _ => "Vulkan" };
        return (vec![TestRow { name: orig_name, ok: false, result: Err(format!("the {label} device failed during the test and the CPU finished it")) }], limit);
    }
    (vec![TestRow { name: orig_name, ok: passes(limit, result), result: Ok(result) }], limit)
}

/// A test row as the command line prints it (tools/release_check.sh reads these lines).
fn test_line(r: &TestRow, limit: (f32, f32)) -> String {
    match &r.result {
        Ok(x) => format!("test on {}: largest score difference from the reference {:.1e}, logits off by {:.1e} on average ({}; limits {:.1e}, {:.1e}), {:.2} s",
                         r.name, x.0, x.1, if r.ok { "pass" } else { "FAIL" }, limit.0, limit.1, x.2),
        Err(e) => format!("test on {}: {e} (FAIL)", r.name),
    }
}

/// A test row's value as the GUI shows it.
pub(crate) fn test_value(r: &TestRow, limit: (f32, f32)) -> String {
    match &r.result {
        Ok(x) => format!("{}: scores within {:.1e} of the reference (limit {:.1e}), logits within {:.1e} on average (limit {:.1e}), {:.2} s",
                         if r.ok { "pass" } else { "FAIL" }, x.0, limit.0, x.1, limit.1, x.2),
        Err(e) => format!("FAIL: {e}"),
    }
}

/// What `finch info` shows, as rows (label, value): the program, the processor, NVIDIA cards, Vulkan devices.
pub(crate) fn info_rows(gpus: &str, threads: usize) -> Result<Vec<(String, String)>, String> {
    let desc = cpu::describe();
    let proc_line = if desc.is_empty() { format!("{threads} threads") } else { format!("{threads} threads; {desc}") };
    let mut rows = vec![
        ("finch".to_string(), format!("{} ({} {})", env!("CARGO_PKG_VERSION"), std::env::consts::OS, std::env::consts::ARCH)),
        ("processor".to_string(), proc_line),
        ("instruction set".to_string(), cpu::Isa::select("auto").unwrap().name().to_string()),
    ];
    if cfg!(target_os = "macos") {
        let mgpus = metal::devices();
        if mgpus.is_empty() {
            rows.push(("Metal".into(), "none".into()));
        }
        rows.extend(mgpus.into_iter().map(|g| ("Metal device".to_string(), g)));
    }
    match cuda::devices() {
        Ok((cards, _)) if cards.is_empty() => rows.push(("CUDA".into(), "no NVIDIA card".into())),
        Ok((cards, driver)) => {
            rows.push(("CUDA".into(), driver));
            rows.extend(cards.into_iter().map(|c| ("NVIDIA card".to_string(), c)));
            match cuda_cards(gpus) {
                Ok(list) => {
                    let list: Vec<String> = list.iter().map(usize::to_string).collect();
                    rows.push(("cards used".into(), format!("{} (--gpus {gpus})", list.join(", "))));
                }
                Err(e) if e.starts_with("--gpus ") => return Err(e), // a --gpus that names no card here
                Err(_) => {}                                         // the cards are listed, their order is not
            }
        }
        Err(e) => rows.push(("CUDA".into(), format!("none ({e})"))),
    }
    let gpus = vk::devices();
    if gpus.is_empty() {
        rows.push(("Vulkan".into(), "none".into()));
    }
    rows.extend(gpus.into_iter().map(|g| ("Vulkan device".to_string(), g)));
    Ok(rows)
}

/// Machine-readable JSON for `finch info --json` (and `finch info --format json`).
fn info_json(args: &Args) -> String {
    let jstrs = |items: &[String]| -> String {
        format!("[{}]", items.iter().map(|s| json::quote(s)).collect::<Vec<_>>().join(", "))
    };
    let features: Vec<String> = cpu::describe().split_whitespace().map(str::to_string).collect();
    let isa = cpu::Isa::select("auto").unwrap().name();
    let (cuda_driver, cuda_list, cuda_used) = match cuda::devices() {
        Ok((cards, driver)) => {
            let used = if cards.is_empty() { Vec::new() } else { cuda_cards(&args.gpus).unwrap_or_default() };
            let drv = if cards.is_empty() && driver.is_empty() { "null".to_string() } else { json::quote(&driver) };
            (drv, cards, used)
        }
        Err(_) => ("null".to_string(), Vec::new(), Vec::new()),
    };
    let cuda_used_str: Vec<String> = cuda_used.iter().map(usize::to_string).collect();
    let metal_devs = if cfg!(target_os = "macos") { metal::devices() } else { Vec::new() };
    let vk_devs = vk::devices();
    let mut models = Vec::new();
    for (_, path) in weights::discover(args.model.as_deref()) {
        if let Ok(info) = weights::inspect(&path) {
            let file = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            models.push(format!(
                "    {{\n      \"path\": {},\n      \"file\": {},\n      \"bytes\": {},\n      \"name\": {},\n      \"width\": {},\n      \"layers\": {},\n      \"terms\": {},\n      \"fingerprint\": {}\n    }}",
                json::quote(&path.to_string_lossy()),
                json::quote(&file),
                info.bytes,
                json::quote(&info.name),
                info.width,
                info.layers,
                info.terms,
                json::quote(&info.fingerprint),
            ));
        }
    }
    let models_json = if models.is_empty() {
        "[]".to_string()
    } else {
        format!("[\n{}\n  ]", models.join(",\n"))
    };
    format!(
        "{{\n  \"version\": {},\n  \"os\": {},\n  \"arch\": {},\n  \"cpu\": {{\n    \"threads\": {},\n    \"isa\": {},\n    \"features\": {}\n  }},\n  \"cuda\": {{\n    \"driver\": {cuda_driver},\n    \"cards\": {},\n    \"cards_used\": [{}]\n  }},\n  \"metal\": {{\n    \"devices\": {}\n  }},\n  \"vulkan\": {{\n    \"devices\": {}\n  }},\n  \"models\": {models_json}\n}}",
        json::quote(env!("CARGO_PKG_VERSION")),
        json::quote(std::env::consts::OS),
        json::quote(std::env::consts::ARCH),
        args.threads,
        json::quote(isa),
        jstrs(&features),
        jstrs(&cuda_list),
        cuda_used_str.join(", "),
        jstrs(&metal_devs),
        jstrs(&vk_devs),
    )
}

fn fmt_sample(v: &[String], total: usize) -> String {
    format!("{}{}", v[..v.len().min(3)].join(", "), if total > 3 { ", ..." } else { "" })
}

fn warn_skipped(empty_n: usize, empty_s: &[String], nuc_n: usize, nuc_s: &[String], odd_n: usize, odd_first: Option<&str>) {
    for (n, sample, kind) in [(empty_n, empty_s, "empty"), (nuc_n, nuc_s, "DNA/RNA")] {
        if n > 0 {
            eprintln!("skipping {n} {kind} sequence{} ({})", if n == 1 { "" } else { "s" }, fmt_sample(sample, n));
        }
    }
    if let (n @ 1.., Some(first)) = (odd_n, odd_first) {
        eprintln!("note: {n} sequence{} contain{} characters other than letters (the first: {first}), read as unknown residues",
                  if n == 1 { "" } else { "s" }, if n == 1 { "s" } else { "" });
    }
}

/// Reads and validates FASTA files (incl. `.fasta.gz`, UniProt, GenBank, UTF-16) or a command-line sequence.
fn read_input_result(inputs: &[String], allow_raw_seq: bool) -> Result<(Vec<String>, Vec<String>), String> {
    let mut records = Vec::new();
    let mut blank = true; // nothing but white space in any of them
    for x in inputs {
        let p = Path::new(x);
        let bytes = if x == "-" {
            let mut b = Vec::new();
            std::io::Read::read_to_end(&mut std::io::stdin(), &mut b).map_err(|e| format!("standard input: {e}"))?;
            b
        } else if p.is_dir() {
            return Err(format!("{x} is a folder; give a FASTA file"));
        } else if p.exists() {
            std::fs::read(p).map_err(|e| format!("{x}: {e}"))?
        } else if allow_raw_seq && !x.is_empty() && x.chars().all(|c| c.is_ascii_uppercase() || c == '*') {
            records.push(seq::Record { id: "query".to_string(), header: "query".to_string(), seq: x.to_string() });
            blank = false;
            continue;
        } else {
            return Err(format!("{x}: no such file"));
        };
        let raw = gzip::maybe_gunzip(&bytes, None).map_err(|e| format!("{x}: {e}"))?;
        let text = seq::decode(&raw);
        blank &= text.trim().is_empty();
        records.extend(seq::read_records(&text).map_err(|e| format!("{x}: {e}"))?);
    }
    let what = if inputs.len() == 1 { inputs[0].as_str() } else { "input" };
    let (records, skipped) = seq::proteins(records).map_err(|e| format!("{what}: {e}"))?;
    if records.is_empty() && blank {
        return Err(format!("{what}: no protein sequences: the input is empty"));
    }
    if records.is_empty() && !skipped.empty.is_empty() {
        let v = &skipped.empty;
        return Err(format!("{what}: no protein sequences ({} without amino-acid letters: {})",
                           if v.len() == 1 { "the one".to_string() } else { format!("all {}", v.len()) }, fmt_sample(v, v.len())));
    }
    let (ids, seqs): (Vec<String>, Vec<String>) = records.into_iter().map(|r| (r.id, r.seq)).unzip();
    let (odd_n, odd_i) = seq::odd_characters(&seqs.iter().map(String::as_str).collect::<Vec<_>>());
    if !ids.is_empty() {
        warn_skipped(skipped.empty.len(), &skipped.empty, skipped.nucleotide.len(), &skipped.nucleotide, odd_n, odd_i.map(|i| ids[i].as_str()));
    }
    Ok((ids, seqs))
}

pub(crate) struct CountingWriter<W> {
    inner: W,
    pos: u64,
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.pos += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

const CKPT_PREFIX: &str = "finch-ckpt-1 ";

/// Deterministic SHA-256 fingerprint (first 128 bits as 32 hex chars) of a prediction run.
fn run_fingerprint(ids: &[String], seqs: &[String], model_path: &Path, format: Format, report: &go::Report, attention: bool, heads: bool) -> String {
    let mut h = download::Sha256::new();
    let u64_in = |h: &mut download::Sha256, v: u64| h.update(&v.to_le_bytes());
    let str_in = |h: &mut download::Sha256, s: &str| {
        u64_in(h, s.len() as u64);
        h.update(s.as_bytes());
    };
    str_in(&mut h, "finch-run-1");
    u64_in(&mut h, seqs.len() as u64);
    for (id, seq) in ids.iter().zip(seqs) {
        str_in(&mut h, id);
        str_in(&mut h, seq);
    }
    let model_name = model_path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default();
    str_in(&mut h, &model_name);
    u64_in(&mut h, std::fs::metadata(model_path).map_or(0, |m| m.len()));
    // and its content (header and samples of the weights): new weights of the same name and size start afresh
    str_in(&mut h, &weights::inspect(model_path).map(|i| i.fingerprint).unwrap_or_default());
    u64_in(&mut h, match format {
        Format::Tsv => 1,
        Format::Csv => 2,
        Format::Json => 3,
        Format::Jsonl => 4,
        Format::Gaf => 5,
        Format::Npz => 6,
    });
    u64_in(&mut h, report.top as u64);
    let min_bits = if report.min_score == 0.0 { 0.0f32.to_bits() } else { report.min_score.to_bits() };
    u64_in(&mut h, min_bits as u64);
    u64_in(&mut h, u64::from(report.no_parents));
    if attention {
        str_in(&mut h, "attention"); // only when asked for: a run without it keeps the fingerprint it had before
    }
    if heads {
        str_in(&mut h, "attention-heads");
    }
    h.finish()[..16].iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Debug, PartialEq)]
struct ResumeInfo {
    done_count: usize,
    partial_len: u64,
    ckpt_valid_len: usize,
}

/// Inspects an existing `FILE.partial` + `FILE.partial.ckpt` pair; returns `Some` iff the checkpoint matches
/// `fingerprint` and records at least one completed contiguous protein (`0..done_count`) with valid byte offsets.
fn inspect_resume(partial: &Path, ckpt: &Path, fingerprint: &str, total: usize) -> Option<ResumeInfo> {
    if !partial.is_file() || !ckpt.is_file() {
        return None;
    }
    let partial_file_len = std::fs::metadata(partial).ok()?.len();
    let ckpt_bytes = std::fs::read(ckpt).ok()?;
    let ckpt_text = std::str::from_utf8(&ckpt_bytes).ok()?;
    let first_end = ckpt_text.find('\n')?;
    if ckpt_text[..first_end].trim_end_matches('\r') != format!("{CKPT_PREFIX}{fingerprint}") {
        return None;
    }
    let (mut done_count, mut partial_len, mut ckpt_valid_len, mut pos) = (0usize, 0u64, first_end + 1, first_end + 1);
    while let Some(rel) = ckpt_text[pos..].find('\n') {
        let next_pos = pos + rel + 1;
        let trimmed = ckpt_text[pos..pos + rel].trim();
        if trimmed.is_empty() {
            ckpt_valid_len = next_pos;
            pos = next_pos;
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let (Some(i_s), Some(off_s), None) = (parts.next(), parts.next(), parts.next()) else { break };
        let (Ok(idx), Ok(off)) = (i_s.parse::<usize>(), off_s.parse::<u64>()) else { break };
        if idx != done_count || done_count >= total || off == 0 || off > partial_file_len {
            break;
        }
        done_count += 1;
        partial_len = off;
        ckpt_valid_len = next_pos;
        pos = next_pos;
    }
    (done_count > 0 && partial_len > 0).then_some(ResumeInfo { done_count, partial_len, ckpt_valid_len })
}

struct CheckpointWriter {
    writer: std::io::BufWriter<std::fs::File>,
}

impl CheckpointWriter {
    fn record(&mut self, index: usize, partial_pos: u64) {
        written(writeln!(self.writer, "{index} {partial_pos}"));
        written(self.writer.flush());
        PARTIAL_DONE.store(index + 1, std::sync::atomic::Ordering::SeqCst);
    }
}

fn write_table_row(out: &mut dyn Write, csv: bool, fields: &[&str]) {
    let quote = |f: &str| if csv && f.contains([',', '"', '\n', '\r']) { format!("\"{}\"", f.replace('"', "\"\"")) } else { f.to_string() };
    written(writeln!(out, "{}", fields.iter().map(|f| quote(f)).collect::<Vec<_>>().join(if csv { "," } else { "\t" })));
}

pub(crate) type Out = CountingWriter<Box<dyn Write>>;

/// One reported term as it is written: GO id, name, score as printed ({:.3}), score and raw score as in a table
/// ({:.4}). The same strings for a run here and one on a remote (remote.rs), so the two write the same bytes.
pub(crate) type Term<'a> = [&'a str; 5];

/// How the proteins are written: the format, a table or the printed terms, the date of a GAF row.
pub(crate) struct Layout {
    pub format: Format,
    pub to_file: bool,
    pub date: String,
    /// --attention beside a table in a file: the second table (protein, sequence, weights), a row per protein.
    pub side: Option<std::cell::RefCell<Box<dyn Write>>>,
}

/// A protein's attention weights (its focus: a value per residue, 1 = the protein's average) as they are written: to
/// four decimals, separated by spaces, "nan" for one that is not a number. The same string for a run here and one on
/// a remote, as the terms' scores are.
pub(crate) fn attention_text(focus: &[f32]) -> String {
    let mut t = String::with_capacity(focus.len() * 7);
    for (i, &v) in focus.iter().enumerate() {
        if i > 0 {
            t.push(' ');
        }
        if v.is_finite() {
            four_decimals(&mut t, v);
        } else {
            t.push_str("nan");
        }
    }
    t
}

/// Appends `v` (finite) as `{v:.4}` writes it, several times faster for the weights (millions of them in a run with
/// --attention-heads): v x 10,000 is exact in 64 bits (24 bits by 14), so rounding it to the nearest whole number,
/// a tie to the even one, is the rounding of the exact decimal expansion that the formatter does.
fn four_decimals(t: &mut String, v: f32) {
    use std::fmt::Write as _;
    if !(v.is_sign_positive() && v < 1e9) {
        let _ = write!(t, "{v:.4}");
        return;
    }
    let n = (v as f64 * 10000.0).round_ties_even() as u64;
    let (whole, part) = (n / 10000, (n % 10000) as u32);
    let mut digits = [0u8; 24];
    let mut at = digits.len();
    for k in 0..4 {
        at -= 1;
        digits[at] = b'0' + (part / 10u32.pow(k) % 10) as u8;
    }
    at -= 1;
    digits[at] = b'.';
    let mut w = whole;
    loop {
        at -= 1;
        digits[at] = b'0' + (w % 10) as u8;
        w /= 10;
        if w == 0 {
            break;
        }
    }
    t.push_str(std::str::from_utf8(&digits[at..]).unwrap_or_default());
}

/// The pooling heads' own weights of a protein of `len` residues (`heads`: head after head) as they are written:
/// each head's as `attention_text`, the heads separated by |.
pub(crate) fn heads_text(heads: &[f32], len: usize) -> String {
    heads.chunks(len.max(1)).map(attention_text).collect::<Vec<_>>().join("|")
}

/// Whether `text` is what `heads_text` writes for `len` residues.
pub(crate) fn heads_ok(text: &str, len: usize) -> bool {
    text.split('|').all(|head| attention_ok(head, len))
}

/// Whether `text` is what `attention_text` writes for `len` residues (a remote's answer is checked before it is
/// written into a table or a JSON array).
pub(crate) fn attention_ok(text: &str, len: usize) -> bool {
    let number = |t: &str| t == "nan" || (t.contains('.') && !t.starts_with('.') && !t.ends_with('.') && t.bytes().all(|b| b.is_ascii_digit() || b == b'.') && t.matches('.').count() == 1);
    len > 0 && text.split(' ').count() == len && text.split(' ').all(number)
}

/// The second table of --attention beside the table `p`: results.tsv -> results.attention.tsv (.csv beside a .csv).
fn attention_path(p: &Path, csv: bool) -> PathBuf {
    let known = p.extension().is_some_and(|e| Format::parse(&e.to_string_lossy()).is_some());
    let stem = if known { p.with_extension("") } else { p.to_path_buf() };
    download::with_suffix(&stem, if csv { ".attention.csv" } else { ".attention.tsv" })
}

impl Layout {
    /// Protein `p` of the run (`id`, `len` residues) with its reported `terms`, written to `out`; with --attention
    /// also its sequence and weights (`attention_text`; with --attention-heads the heads' own too, `heads_text`): in
    /// its JSON object, in the second table beside a table in a file, or printed after its terms.
    pub(crate) fn protein(&self, out: &mut Out, p: usize, id: &str, len: usize, terms: &[Term], attention: Option<(&str, &str, Option<&str>)>) {
        let (format, to_file) = (self.format, self.to_file);
        let csv = format == Format::Csv;
        let json = matches!(format, Format::Json | Format::Jsonl);
        let gaf = format == Format::Gaf;
        if !to_file {
            written(writeln!(out, ">{id}  {len} aa"));
        }
        if json {
            // a score that is not a number (NaN, inf) is null in JSON
            let jnum = |x: &str| if x.parse::<f32>().is_ok_and(f32::is_finite) { x.to_string() } else { "null".into() };
            let terms: Vec<String> = terms.iter().map(|t| format!("{{\"go_id\":{},\"go_name\":{},\"score\":{},\"raw_score\":{}}}",
                json::quote(t[0]), json::quote(t[1]), jnum(t[3]), jnum(t[4]))).collect();
            let sep = if format == Format::Json { if p == 0 { "\n" } else { ",\n" } } else { "" };
            let more = attention.map(|(seq, weights, heads)| {
                let list = |text: &str| text.split(' ').filter(|t| !t.is_empty()).map(|t| if t == "nan" { "null" } else { t }).collect::<Vec<_>>().join(",");
                let heads = heads.map(|h| format!(",\"attention_heads\":[{}]", h.split('|').map(|one| format!("[{}]", list(one))).collect::<Vec<_>>().join(","))).unwrap_or_default();
                format!(",\"sequence\":{},\"attention\":[{}]{heads}", json::quote(seq), list(weights))
            }).unwrap_or_default();
            written(write!(out, "{sep}{{\"protein_id\":{},\"length\":{len},\"terms\":[{}]{more}}}", json::quote(id), terms.join(",")));
            if format == Format::Jsonl {
                written(writeln!(out));
            }
        }
        for t in terms.iter().filter(|_| !json) {
            if gaf {
                written(writeln!(out, "{}", gaf_row(id, t[0], &self.date)));
            } else if to_file {
                write_table_row(out, csv, &[id, t[0], t[1], t[3], t[4]]);
            } else {
                written(writeln!(out, "{}  {}  {}", t[2], t[0], t[1]));
            }
        }
        if let Some((seq, weights, heads)) = attention {
            if let Some(side) = &self.side {
                let mut side = side.borrow_mut();
                match heads {
                    Some(heads) => write_table_row(&mut **side, csv, &[id, seq, weights, heads]),
                    None => write_table_row(&mut **side, csv, &[id, seq, weights]),
                }
                written(side.flush());
            } else if !to_file {
                written(writeln!(out, "attention  {weights}"));
                for (j, head) in heads.iter().flat_map(|h| h.split('|')).enumerate() {
                    written(writeln!(out, "attention head {}  {head}", j + 1));
                }
            }
        }
        written(out.flush());
    }
}

/// What the output of every protein needs: the model and its ontology, what is reported and how it is written.
struct Emitter<'a> {
    m: &'a Model,
    ontology: &'a go::Ontology,
    report: &'a go::Report,
    layout: &'a Layout,
    attention: bool, // --attention: the scores come with the focus, written as the attention weights
    heads: bool,     // --attention-heads: and with the heads' own weights
}

impl Emitter<'_> {
    /// Protein `p` of the run (`id`, the sequence `seq`) with the scores `s`, written to `out`.
    fn protein(&self, out: &mut Out, p: usize, id: &str, seq: &str, s: Scores) {
        let m = self.m;
        let raw = s.raw;
        let prop = self.ontology.propagate(&raw);
        let chosen = self.report.select(self.ontology, &prop, &raw);
        let scores: Vec<[String; 3]> = chosen.iter().map(|&j| [format!("{:.3}", prop[j]), format!("{:.4}", prop[j]), format!("{:.4}", raw[j])]).collect();
        let terms: Vec<Term> = chosen.iter().zip(&scores).map(|(&j, s)| [m.terms[j].as_str(), m.names[j].as_str(), &s[0], &s[1], &s[2]]).collect();
        let len = seq.chars().count();
        let weights = self.attention.then(|| attention_text(&s.focus));
        let heads = self.heads.then(|| heads_text(&s.heads, len));
        self.layout.protein(out, p, id, len, &terms, weights.as_deref().map(|w| (seq, w, heads.as_deref())));
    }
}

/// A device or pipe (/dev/null, /dev/stdout, a named pipe): written as it is, with no .partial.
fn is_special(p: &Path) -> bool {
    std::fs::metadata(p).is_ok_and(|m| !m.is_file() && !m.is_dir())
}

/// Where the table goes: the standard output (no `file`), a device or pipe as it is, or FILE.partial while the run
/// goes on. With a `fingerprint` (a run that can be resumed) FILE.partial.ckpt records the proteins done, and what an
/// earlier run of the same fingerprint left is kept: the writer, the checkpoint, and how many of the `total` proteins
/// are done already. `side` (--attention beside a table in a file): the second table, written and resumed with the
/// first (SIDE.partial; a header line, then a line per protein).
fn open_output(file: Option<&Path>, side: Option<&Path>, fingerprint: Option<&str>, total: usize) -> (Out, Option<CheckpointWriter>, usize, Option<Box<dyn Write>>) {
    let or_fail = |r: std::io::Result<std::fs::File>, p: &Path| r.unwrap_or_else(|e| fail(&format!("{}: {e}", p.display())));
    let to = |f: std::fs::File, pos: u64| -> Out { CountingWriter { inner: Box::new(std::io::BufWriter::new(f)), pos } };
    let Some(p) = file else { return (CountingWriter { inner: Box::new(std::io::stdout().lock()), pos: 0 }, None, 0, None) };
    if is_special(p) {
        return (to(or_fail(std::fs::OpenOptions::new().write(true).open(p), p), 0), None, 0, None);
    }
    let partial = download::with_suffix(p, ".partial");
    let side_partial = side.map(|s| download::with_suffix(s, ".partial"));
    if side.is_none() {
        // a run with --attention that was stopped, begun again without: what it left of its second table goes
        for csv in [false, true] {
            let _ = std::fs::remove_file(download::with_suffix(&attention_path(p, csv), ".partial"));
        }
    }
    let track = |ckpt: Option<PathBuf>, done: usize| {
        PARTIAL_DONE.store(done, std::sync::atomic::Ordering::SeqCst);
        let side = side_partial.clone().zip(side.map(Path::to_path_buf));
        *PARTIAL.lock().unwrap_or_else(|e| e.into_inner()) = Some(PartialState { partial: partial.clone(), ckpt, side });
    };
    let side_writer = |f: std::fs::File| -> Box<dyn Write> { Box::new(std::io::BufWriter::new(f)) };
    let side_new = || side_partial.as_deref().map(|sp| side_writer(or_fail(std::fs::File::create(sp), sp)));
    let Some(fp) = fingerprint else {
        let f = or_fail(std::fs::File::create(&partial), p);
        let side_out = side_new();
        track(None, 0);
        return (to(f, 0), None, 0, side_out);
    };
    let ckpt_p = download::with_suffix(&partial, ".ckpt");
    // an earlier run's proteins are kept if the second table has them too (its header and a line each): cut back to them
    let resume = inspect_resume(&partial, &ckpt_p, fp, total).and_then(|info| match &side_partial {
        Some(sp) => keep_lines(sp, info.done_count + 1).map(|f| (info, Some(side_writer(f)))),
        None => Some((info, None)),
    });
    if let Some((info, side_out)) = resume {
        // both files cut back to the last protein that is whole in both, then appended to
        or_fail(std::fs::OpenOptions::new().write(true).open(&partial), &partial).set_len(info.partial_len)
            .unwrap_or_else(|e| fail(&format!("{}: {e}", partial.display())));
        let pf = or_fail(std::fs::OpenOptions::new().append(true).open(&partial), &partial);
        or_fail(std::fs::OpenOptions::new().write(true).open(&ckpt_p), &ckpt_p).set_len(info.ckpt_valid_len as u64)
            .unwrap_or_else(|e| fail(&format!("{}: {e}", ckpt_p.display())));
        let cf = std::io::BufWriter::new(or_fail(std::fs::OpenOptions::new().append(true).open(&ckpt_p), &ckpt_p));
        track(Some(ckpt_p), info.done_count);
        eprintln!("resuming from protein {} of {total} (delete {} to start fresh)", info.done_count, partial.display());
        (to(pf, info.partial_len), Some(CheckpointWriter { writer: cf }), info.done_count, side_out)
    } else {
        let pf = or_fail(std::fs::File::create(&partial), p);
        let mut cf = std::io::BufWriter::new(or_fail(std::fs::File::create(&ckpt_p), p));
        written(writeln!(cf, "{CKPT_PREFIX}{fp}"));
        written(cf.flush());
        let side_out = side_new();
        track(Some(ckpt_p), 0);
        (to(pf, 0), Some(CheckpointWriter { writer: cf }), 0, side_out)
    }
}

/// The file at `p` cut back to its first `lines` lines and opened to be appended to; None when it has fewer (or is
/// not there).
fn keep_lines(p: &Path, lines: usize) -> Option<std::fs::File> {
    use std::io::BufRead;
    let mut r = std::io::BufReader::new(std::fs::File::open(p).ok()?);
    let (mut end, mut line) = (0u64, Vec::new());
    for _ in 0..lines {
        line.clear();
        let n = r.read_until(b'\n', &mut line).ok()?;
        if line.last() != Some(&b'\n') {
            return None;
        }
        end += n as u64;
    }
    std::fs::OpenOptions::new().write(true).open(p).ok()?.set_len(end).ok()?;
    std::fs::OpenOptions::new().append(true).open(p).ok()
}

/// The run is over: FILE.partial becomes FILE, and its checkpoint goes.
fn finish_output(file: Option<&Path>, out: Out, ckpt: Option<CheckpointWriter>) {
    drop(out);
    drop(ckpt);
    let state = PARTIAL.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let (Some(p), Some(state)) = (file, state) {
        if let Err(e) = std::fs::rename(&state.partial, p) {
            fail(&format!("{}: {e} (completed output left in {})", p.display(), state.partial.display()));
        }
        if let Some((side, to)) = &state.side {
            if let Err(e) = std::fs::rename(side, to) {
                fail(&format!("{}: {e} (completed attention weights left in {})", to.display(), side.display()));
            }
        }
        if let Some(ckpt_p) = state.ckpt {
            let _ = std::fs::remove_file(ckpt_p);
        }
    }
}

/// The scores of the proteins `ids`, `seqs` for every term, written to the .npz file `path` (a request of the
/// standard input's that began with `%npz FILE`). A failure leaves no file.
fn matrix_file(e: &Emitter, dev: &mut Device, budget: usize, path: &Path, ids: &[String], seqs: &[String]) -> Result<(), String> {
    let lengths: Vec<usize> = seqs.iter().map(|s| s.chars().count()).collect();
    let made = std::fs::File::create(path).and_then(|f| npz::Matrix::create(f, ids, &lengths, &e.m.name, &e.m.terms, &e.m.names, e.attention.then_some(seqs), if e.heads { e.m.pool_heads } else { 0 })).and_then(|mut matrix| {
        let mut state = Ok(());
        run(e.m, dev, seqs, budget, e.attention, &mut |_, s| {
            if state.is_ok() {
                state = matrix.row(&e.ontology.propagate(&s.raw), &s.raw, &s.focus, &s.heads);
            }
        });
        state.and_then(|()| matrix.finish())
    });
    made.map_err(|why| {
        let _ = std::fs::remove_file(path);
        why.to_string()
    })
}

/// `finch -`: the proteins of the standard input (FASTA, gzip or not) predicted as they arrive, a batch at a time.
/// `delim` (FINCH_STREAM_DELIM, the Python Session's protocol): every request (FASTA up to a blank line, or `@FILE`)
/// is answered by its proteins or one `{"error": ...}` line, then a blank line; a request after a line `%npz FILE`
/// is answered by the line `{"npz": FILE, "proteins": N}`, its scores written to that file (npz.rs). Returns how
/// many proteins it wrote.
fn predict_stream(e: &Emitter, dev: &mut Device, budget: usize, delim: bool, out: &mut Out, startup: &str) -> usize {
    let start = Instant::now();
    let mut raw_stdin = std::io::stdin().lock();
    let mut head = [0u8; 2];
    let mut head_len = 0usize;
    if !delim {
        while head_len < 2 {
            let n = std::io::Read::read(&mut raw_stdin, &mut head[head_len..head_len + 1])
                .unwrap_or_else(|e| fail(&format!("-: {e}")));
            if n == 0 {
                break;
            }
            head_len += n;
            if head_len == 1 && !matches!(head[0], 0x1f | 0xFF | 0xFE) {
                break;
            }
        }
    }
    let boxed_reader: Box<dyn std::io::BufRead> = if head_len == 2 && gzip::is_gzip(&head) {
        let mut compressed = head.to_vec();
        std::io::Read::read_to_end(&mut raw_stdin, &mut compressed)
            .unwrap_or_else(|e| fail(&format!("-: {e}")));
        let plain = gzip::gunzip(&compressed, None).unwrap_or_else(|e| fail(&format!("-: {e}")));
        Box::new(std::io::Cursor::new(plain))
    } else if head_len == 2 && matches!(head, [0xFF, 0xFE] | [0xFE, 0xFF]) {
        // UTF-16 with a byte-order mark (what Windows PowerShell's `>` writes): read whole and decoded as a file is;
        // line by line, its NUL bytes made it "not a text file"
        let mut bytes = head.to_vec();
        std::io::Read::read_to_end(&mut raw_stdin, &mut bytes)
            .unwrap_or_else(|e| fail(&format!("-: {e}")));
        Box::new(std::io::Cursor::new(seq::decode(&bytes).into_bytes()))
    } else {
        let chained = std::io::Read::chain(std::io::Cursor::new(head[..head_len].to_vec()), raw_stdin);
        Box::new(std::io::BufReader::new(chained))
    };
    let mut reader = seq::StreamReader::new(boxed_reader).with_delim(delim);
    let (mut emitted, mut done_residues, mut shown) = (0usize, 0usize, Instant::now());
    let split = |records: Vec<seq::Record>| -> (Vec<String>, Vec<String>) { records.into_iter().map(|r| (r.id, r.seq)).unzip() };
    // `%npz FILE` before a request: the file its scores go to, and its proteins until all of them are read (an .npz
    // needs their number first); its answer is the line {"npz": FILE, "proteins": N}
    let mut matrix: Option<(String, Vec<String>, Vec<String>)> = None;
    while let Some(ev) = reader.next_event(e.m.window, budget).unwrap_or_else(|e| fail(&format!("-: {e}"))) {
        // a batch of proteins or a request's error; and whether a request ends here
        let (batch, request_end) = match ev {
            seq::StreamEvent::Matrix(path) => {
                matrix = Some((path, Vec::new(), Vec::new()));
                continue;
            }
            seq::StreamEvent::Batch(records) => (Ok(split(records)), false),
            seq::StreamEvent::DelimEnd(rest) => (rest.map(split), true),
            // "-" would read the standard input, which this loop is reading
            seq::StreamEvent::File(path) if path == "-" => (Err("@-: give the path of a file".to_string()), true),
            seq::StreamEvent::File(path) => (read_input_result(&[path], false), true),
        };
        let batch = match (&mut matrix, batch) {
            (Some((_, held_ids, held_seqs)), Ok((ids, seqs))) => {
                held_ids.extend(ids);
                held_seqs.extend(seqs);
                Ok((Vec::new(), Vec::new()))
            }
            (_, batch) => batch,
        };
        if let Some((path, ids, seqs)) = matrix.take_if(|_| request_end) {
            let answer = match &batch {
                Err(why) => Err(why.clone()),
                Ok(_) => matrix_file(e, dev, budget, Path::new(&path), &ids, &seqs).map_err(|why| format!("{path}: {why}")),
            };
            match answer {
                Ok(()) => {
                    emitted += seqs.len();
                    done_residues += seqs.iter().map(|s| s.chars().count()).sum::<usize>();
                    written(writeln!(out, "{{\"npz\":{},\"proteins\":{}}}", json::quote(&path), seqs.len()));
                }
                Err(why) => written(writeln!(out, "{{\"error\":{}}}", json::quote(&plain(&why)))),
            }
            written(writeln!(out));
            written(out.flush());
            continue;
        }
        match batch {
            Ok((ids, seqs)) if !seqs.is_empty() => {
                let base = emitted;
                run(e.m, dev, &seqs, budget, e.attention, &mut |local_p, s| {
                    let len = seqs[local_p].chars().count();
                    e.protein(out, base + local_p, &ids[local_p], &seqs[local_p], s);
                    emitted += 1;
                    done_residues += len;
                    if shown.elapsed().as_secs_f64() > 2.0 {
                        eprintln!("{emitted} proteins, {done_residues} residues, {:.0} s", start.elapsed().as_secs_f64());
                        shown = Instant::now();
                    }
                });
            }
            Ok(_) => {}
            Err(why) => written(writeln!(out, "{{\"error\":{}}}", json::quote(&plain(&why)))),
        }
        if request_end {
            written(writeln!(out));
            written(out.flush());
        }
    }
    if !delim && emitted == 0 {
        if reader.stats.nucleotide_count > 0 {
            fail("-: DNA or RNA: finch takes protein sequences");
        }
        if reader.stats.empty_count > 0 {
            let n = reader.stats.empty_count;
            let names = fmt_sample(&reader.stats.empty_sample, n);
            fail(&format!("-: no protein sequences ({} without amino-acid letters: {names})", if n == 1 { "the one".to_string() } else { format!("all {n}") }));
        }
        return 0;
    }
    warn_skipped(reader.stats.empty_count, &reader.stats.empty_sample, reader.stats.nucleotide_count,
                 &reader.stats.nucleotide_sample, reader.stats.odd_count, reader.stats.odd_first.as_deref());
    let s = start.elapsed().as_secs_f64();
    if emitted > 1 {
        eprintln!("{emitted} proteins, {done_residues} residues in {s:.2} s on {}: {:.1} proteins/s, {:.0} residues/s ({startup})",
                  dev.name, emitted as f64 / s, done_residues as f64 / s);
    }
    emitted
}

/// The progress lines of a run from a file, one every 2 s at most. Results come back a batch at a time (and in input
/// order), so a speed measured at a batch's first result would count the whole batch's time but one protein of it:
/// the time left comes from the speed up to the end of the last batch (a result after a pause of 50 ms or more
/// starts a new one), and is left out until a batch has ended.
struct Progress {
    start: Instant,
    total: usize,          // proteins of the run
    residues: usize,       // residues of the run
    base: usize,           // residues done before it (by an earlier run, when resuming)
    last: (Instant, usize), // the last result: when, and the residues done then
    speed: Option<f64>,    // residues per second up to the end of the last batch
    shown: Option<Instant>,
}

impl Progress {
    fn new(start: Instant, total: usize, residues: usize, base: usize) -> Progress {
        Progress { start, total, residues, base, last: (start, base), speed: None, shown: None }
    }

    /// A result at `now`, with `done` proteins and `done_residues` residues done in all: the line to show, if due.
    fn result(&mut self, now: Instant, done: usize, done_residues: usize) -> Option<String> {
        let (t, r) = self.last;
        if now.duration_since(t).as_secs_f64() >= 0.05 && r > self.base {
            self.speed = Some((r - self.base) as f64 / t.duration_since(self.start).as_secs_f64().max(1e-9));
        }
        self.last = (now, done_residues);
        let since = |t: Instant| now.duration_since(t).as_secs_f64();
        if self.total <= 1 || (since(self.shown.unwrap_or(self.start)) <= 2.0 && done < self.total) {
            return None;
        }
        self.shown = Some(now);
        let el = since(self.start);
        Some(match self.speed {
            Some(v) if done < self.total => {
                format!("{done} of {} proteins, {el:.0} s, about {:.0} s left", self.total, (self.residues - done_residues) as f64 / v)
            }
            _ => format!("{done} of {} proteins, {el:.0} s", self.total),
        })
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().map(String::as_str) == Some("gui") || (argv.is_empty() && cfg!(windows)) {
        return gui::main(argv.get(1..).unwrap_or(&[]));
    }
    match argv.first().map(String::as_str) {
        Some("download") => return download::download(&argv[1..]),
        Some("serve") => return gui::serve_main(&argv[1..]),
        Some("remote") => return remote::main(&argv[1..]),
        _ => {}
    }
    let args = parse(&argv);
    let command = args.input.clone().unwrap_or_else(|| {
        println!("{HELP}");
        exit(2)
    });
    if !args.literal_input && command == "info" && args.on.is_none() {
        if !args.more.is_empty() {
            fail(&format!("unexpected argument {}", args.more[0]));
        }
        if args.json || args.format == Some(Format::Json) {
            println!("{}", info_json(&args));
            return;
        }
        if args.format.is_some() {
            fail("info: --format supports json only");
        }
        let rows = info_rows(&args.gpus, args.threads).unwrap_or_else(|e| fail(&e));
        let width = rows.iter().map(|r| r.0.len()).max().unwrap_or(0);
        for (label, value) in &rows {
            println!("{label:width$}  {value}");
        }
        return;
    }
    if args.json {
        fail("--json is for finch info (use --format json for predictions)");
    }
    // the input is read and the table opened before the weights, so that a mistyped name is reported at once
    // with --on, info too is the remote's
    let builtin = !args.literal_input && (matches!(command.as_str(), "test" | "bench") || (command == "info" && args.on.is_some()));
    if builtin && !args.more.is_empty() {
        fail(&format!("unexpected argument {}", args.more[0]));
    }
    let format = args.format.or_else(|| args.out.as_ref().and_then(|p| p.extension()).and_then(|e| Format::parse(&e.to_string_lossy())))
        .unwrap_or(Format::Tsv);
    // the whole score matrix (npz.rs): a file of its own kind, with every term (nothing to select), made here
    let npz = format == Format::Npz && !builtin;
    if npz {
        if args.out.as_ref().is_none_or(|p| p.as_os_str() == "-" || is_special(p)) {
            fail("--format npz: a NumPy file needs a name (-o scores.npz)");
        }
        if args.top.is_some() || args.min_score.is_some() || args.no_parents {
            fail("--top, --min-score and --no-parents choose the terms of a table; an .npz holds every term's score");
        }
        if args.on.is_some() {
            fail("an .npz is written by a run on this computer only, not with --on (there: finch FILE -o scores.npz, then copy it)");
        }
    }
    // --on and an .npz: the input is read whole (the proteins are counted before the first is written)
    let streaming_stdin = !builtin && command == "-" && args.more.is_empty() && args.on.is_none() && !npz;
    let inputs: Vec<String> = if builtin || streaming_stdin { Vec::new() } else { [&[command.clone()][..], &args.more].concat() };
    let (ids, seqs) = if builtin || streaming_stdin { (Vec::new(), Vec::new()) } else { read_input_result(&inputs, true).unwrap_or_else(|e| fail(&e)) };
    // the table: FILE.partial while the run goes on, FILE when it is over (a run that was stopped leaves no FILE)
    let csv = format == Format::Csv;
    let json = matches!(format, Format::Json | Format::Jsonl);
    let gaf = format == Format::Gaf;
    let to_file = args.out.is_some() || args.format.is_some(); // a table (--format alone: to the standard output)
    let report = go::Report {
        top: args.top.unwrap_or(if to_file { usize::MAX } else { 20 }),
        min_score: args.min_score.unwrap_or(if args.no_parents { 0.5 } else if to_file { 0.01 } else { 0.0 }),
        no_parents: args.no_parents,
    };
    let file = args.out.clone().filter(|p| p.as_os_str() != "-" && !builtin);
    if let Some(p) = &file {
        if p.is_dir() {
            fail(&format!("{} is a folder; give a file name", p.display()));
        }
    }
    // --attention: in the proteins of JSON output, printed after a protein's terms, or a second table beside a
    // table in a file (a table on the standard output has no place for them)
    let attention = args.attention && !builtin;
    let heads = args.heads && attention;
    let side = match &file {
        _ if !attention || json || npz || !to_file => None,
        Some(p) if !is_special(p) => Some(attention_path(p, csv)),
        _ => fail("--attention with a table: give the table a file (-o results.tsv; the weights go beside it, in results.attention.tsv), or use --format json or jsonl, which hold them"),
    };
    let can_resume = !builtin && !streaming_stdin && args.on.is_none() && !seqs.is_empty() && !inputs.iter().any(|x| x == "-")
        && file.as_deref().is_some_and(|p| !is_special(p)) && format != Format::Json && !npz;
    let model_path = can_resume.then(|| find_model(args.model.as_deref()));
    let fingerprint = model_path.as_ref().map(|path| run_fingerprint(&ids, &seqs, path, format, &report, args.attention, args.heads));
    if let (Some(fp), true) = (&fingerprint, std::env::var_os("FINCH_DEBUG").is_some()) {
        eprintln!("checkpoint fingerprint {fp}");
    }
    let (mut out, mut ckpt, resumed_done, mut side_out) = open_output(file.as_deref(), side.as_deref(), fingerprint.as_deref(), seqs.len());
    if resumed_done == 0 {
        if let Some(side_out) = &mut side_out {
            write_table_row(side_out, csv, if heads { &["protein_id", "sequence", "attention", "attention_heads"] } else { &["protein_id", "sequence", "attention"] });
            written(side_out.flush());
        }
        if to_file && !builtin && !json && !npz {
            if gaf {
                written(write_gaf_header(&mut out));
            } else {
                write_table_row(&mut out, csv, &["protein_id", "go_id", "go_name", "score", "raw_score"]);
            }
            if ckpt.is_some() {
                written(out.flush());
            }
        }
        if format == Format::Json && !builtin {
            written(write!(out, "["));
        }
    }
    // nothing to compute: no proteins, or an earlier run did them all (an .npz of no proteins still has the terms)
    if !builtin && !streaming_stdin && resumed_done == seqs.len() && !npz {
        if seqs.is_empty() {
            eprintln!("no sequences");
            if format == Format::Json {
                written(writeln!(out, "]"));
            }
        }
        written(out.flush());
        finish_output(file.as_deref(), out, ckpt);
        exit(0);
    }
    let layout = Layout { format, to_file, date: gaf.then(gaf_date).unwrap_or_default(), side: side_out.map(std::cell::RefCell::new) };
    if let Some(name) = &args.on {
        remote::remote_main(&args, name, &command, builtin, &ids, &seqs, &report, &layout, &mut out);
        timer::report();
        if format == Format::Json && !builtin {
            written(writeln!(out, "\n]"));
        }
        written(out.flush());
        finish_output(file.as_deref(), out, ckpt);
        exit(0);
    }
    let path = model_path.unwrap_or_else(|| find_model(args.model.as_deref()));
    let t0 = Instant::now();
    let m = Arc::new(Model::load(&path).unwrap_or_else(|e| fail(&e)));
    let t1 = Instant::now();
    let opts = DeviceOpts { device: args.device.clone(), gpus: args.gpus.clone(), threads: args.threads, isa: args.isa.clone() };
    let mut dev = Device::try_open(&opts, &m).unwrap_or_else(|e| fail(&e));
    let budget = if args.batch_tokens > 0 { args.batch_tokens } else { dev.budget() };
    let startup_s = t0.elapsed().as_secs_f64();
    let startup = format!("start-up {:.2} s: weights file {:.2} s, device {:.2} s{}", startup_s, (t1 - t0).as_secs_f64(),
                          t1.elapsed().as_secs_f64(), dev.startup().map(|s| format!(" ({s})")).unwrap_or_default());
    eprintln!("{} ({}) on {}, {startup}", m.name, path.display(), dev.name);
    if command == "test" {
        let (rows, limit) = self_test(&m, &mut dev);
        rows.iter().for_each(|r| println!("{}", test_line(r, limit)));
        let ok = rows.iter().all(|r| r.ok);
        timer::report();
        drop(dev);
        exit(if ok { 0 } else { 1 });
    }
    if command == "bench" {
        use std::io::IsTerminal;
        let live = std::io::stderr().is_terminal();
        let rows = bench::bench(&m, &mut dev, budget, startup_s, &mut |p| {
            if live {
                eprint!("\r\x1b[2K{:3.0}%  {}", p.fraction * 100.0, p.line);
            }
        }).unwrap_or_else(|e| fail(&e));
        if live {
            eprint!("\r\x1b[2K");
        }
        println!("benchmark: {} on {}", m.name, dev.name);
        let width = rows.iter().map(|r| r.0.len()).max().unwrap_or(0);
        for (label, value) in &rows {
            println!("  {label:width$}  {value}");
        }
        timer::report();
        return;
    }

    let ontology = go::Ontology::new(&m).unwrap_or_else(|e| fail(&e));
    let emitter = Emitter { m: &m, ontology: &ontology, report: &report, layout: &layout, attention, heads };
    // an .npz: written into FILE.partial where each array belongs (`out` only holds the name until the run is over)
    let lengths: Vec<usize> = if npz { seqs.iter().map(|s| s.chars().count()).collect() } else { Vec::new() };
    let mut matrix = file.as_deref().filter(|_| npz).map(|p| {
        let partial = download::with_suffix(p, ".partial");
        std::fs::OpenOptions::new().write(true).open(&partial).and_then(|f| npz::Matrix::create(f, &ids, &lengths, &m.name, &m.terms, &m.names, attention.then_some(&seqs[..]), if heads { m.pool_heads } else { 0 }))
            .unwrap_or_else(|e| fail(&format!("{}: {e}", p.display())))
    });
    if streaming_stdin {
        let delim = std::env::var_os("FINCH_STREAM_DELIM").is_some();
        if predict_stream(&emitter, &mut dev, budget, delim, &mut out, &startup) == 0 && !delim {
            eprintln!("no sequences");
            if format == Format::Json {
                written(writeln!(out, "]"));
            }
            written(out.flush());
            finish_output(file.as_deref(), out, ckpt);
            exit(0);
        }
    } else {
        let start = Instant::now();
        let (total, residues): (usize, usize) = (seqs.len(), seqs.iter().map(|s| s.chars().count()).sum());
        let resumed_residues: usize = seqs[..resumed_done].iter().map(|s| s.chars().count()).sum();
        let (mut done, mut done_residues) = (resumed_done, resumed_residues);
        let mut progress = Progress::new(start, total, residues, resumed_residues);
        run(&m, &mut dev, &seqs[resumed_done..], budget, attention, &mut |local_p, s| {
            let p = resumed_done + local_p;
            let len = seqs[p].chars().count();
            match &mut matrix {
                Some(matrix) => {
                    let _t = timer::Timer::start("npz");
                    written(matrix.row(&ontology.propagate(&s.raw), &s.raw, &s.focus, &s.heads))
                }
                None => {
                    let _t = timer::Timer::start("table");
                    emitter.protein(&mut out, p, &ids[p], &seqs[p], s)
                }
            }
            if let Some(c) = &mut ckpt {
                c.record(p, out.pos);
            }
            done += 1;
            done_residues += len;
            if let Some(line) = progress.result(Instant::now(), done, done_residues) {
                eprintln!("{line}");
            }
        });
        let s = start.elapsed().as_secs_f64();
        if total > 1 {
            let ran_proteins = total - resumed_done;
            let ran_residues = residues - resumed_residues;
            eprintln!("{ran_proteins} proteins, {ran_residues} residues in {s:.2} s on {}: {:.1} proteins/s, {:.0} residues/s ({startup})",
                      dev.name, ran_proteins as f64 / s, ran_residues as f64 / s);
        }
    }
    timer::report();
    if format == Format::Json {
        written(writeln!(out, "\n]"));
    }
    if let Some(matrix) = matrix {
        written(matrix.finish());
    }
    written(out.flush());
    finish_output(file.as_deref(), out, ckpt);
    // the card's memory and context, the worker threads and the mapped weights go with the process; their teardown
    // would only cost time (a GPU device prints its timers and kernel counts when closed: then it is closed)
    if std::env::var_os("FINCH_TIMERS").is_none() && std::env::var_os("FINCH_DEBUG").is_none() {
        exit(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_estimates_from_whole_batches() {
        let t0 = Instant::now();
        let at = |s: f64| t0 + std::time::Duration::from_secs_f64(s);
        // 400 proteins of 258 residues, resumed after 126; batches of 126 come back at 3 s and 6 s, the last 22 at 6.6 s
        let mut p = Progress::new(t0, 400, 400 * 258, 126 * 258);
        assert_eq!(p.result(at(3.0), 127, 127 * 258).as_deref(), Some("127 of 400 proteins, 3 s")); // no batch ended yet
        for i in 1..126 {
            assert!(p.result(at(3.0 + i as f64 * 1e-5), 127 + i, (127 + i) * 258).is_none());
        }
        // the first batch: 126 proteins in 3 s, so the 147 left take about 3.5 s (the old estimate said 765 s at 3 s)
        let line = p.result(at(6.0), 253, 253 * 258).unwrap();
        let left: f64 = line.strip_prefix("253 of 400 proteins, 6 s, about ").and_then(|r| r.strip_suffix(" s left")).unwrap().parse().unwrap();
        assert!((3.0..=4.0).contains(&left), "{line}");
        assert!(p.result(at(6.0 + 1e-5), 254, 254 * 258).is_none()); // one line every 2 s at most
        assert_eq!(p.result(at(6.6), 400, 400 * 258).as_deref(), Some("400 of 400 proteins, 7 s")); // and always the last
    }

    #[test]
    fn civil_date_and_gaf_sanitization() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(10957), (2000, 1, 1));
        assert_eq!(civil_from_days(11016), (2000, 2, 29));
        assert_eq!(civil_from_days(11017), (2000, 3, 1));
        assert_eq!(civil_from_days(20793), (2026, 12, 6));
        let d = gaf_date();
        assert_eq!(d.len(), 8);
        assert!(d.chars().all(|c| c.is_ascii_digit()));

        let sanitized = gaf_row("bad\tid\nwith\rws", "GO:0005515", "20261206");
        let scols: Vec<&str> = sanitized.split('\t').collect();
        assert_eq!(scols.len(), 17);
        assert_eq!(scols[1], "bad id with ws");
        assert_eq!(scols[2], "bad id with ws");
    }
}
