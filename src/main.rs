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
mod npy;
mod ops;
mod pool;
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
       finch gui [--port N] [--no-browser]
                                    the graphical interface: a page in your browser, served by finch on this computer
                                    only (127.0.0.1); also with --model, --device auto|cpu|gpu, --gpus, --threads; on
                                    Windows also when finch.exe is started without arguments (a double-click)

options:
  -o, --out FILE     write a table (protein, GO id, name, score, raw score) instead of printing: tab-separated;
                     comma-separated for a .csv name; a JSON array for .json, one protein per line for .jsonl;
                     GAF 2.2 for .gaf; - writes it to the standard output
  --format F         tsv, csv, json, jsonl or gaf: the table's format whatever the name (alone: to the standard output)
  --top N            terms per protein (default: 20 when printing, all with -o)
  --min-score X      only terms scoring at least X (default: 0 when printing, 0.01 with -o; 0.5 with --no-parents)
  --no-parents       hide a term when one of its more specific terms also reaches the cutoff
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
Scores are propagated up the ontology: a term scores at least as much as its more specific terms.";

pub(crate) struct Args {
    input: Option<String>,
    literal_input: bool, // true when `--` preceded the input (never interpret as a subcommand)
    more: Vec<String>, // more input files after the first
    out: Option<PathBuf>,
    top: Option<usize>,
    min_score: Option<f32>,
    no_parents: bool,
    model: Option<String>,
    device: String,
    gpus: String,
    threads: usize,
    isa: String,
    dump: Option<PathBuf>,
    scores: Option<PathBuf>, // development: all propagated scores as one .npy (proteins, terms)
    batch_tokens: usize,
    format: Option<Format>, // --format, else from the -o name
    json: bool,             // --json (for `finch info --json`)
}

/// The output format: tab- or comma-separated, a JSON array, JSON Lines (one protein per line), or GAF 2.2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Format {
    Tsv,
    Csv,
    Json,
    Jsonl,
    Gaf,
}

impl Format {
    fn parse(s: &str) -> Option<Format> {
        Some(match s.to_ascii_lowercase().as_str() {
            "tsv" | "txt" | "tab" => Format::Tsv,
            "csv" => Format::Csv,
            "json" => Format::Json,
            "jsonl" | "ndjson" => Format::Jsonl,
            "gaf" => Format::Gaf,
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
        }
    }
    if gui::ACTIVE.load(std::sync::atomic::Ordering::SeqCst) {
        std::panic::resume_unwind(Box::new(msg.to_string())) // the GUI's server reports it and goes on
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
    let mut a = Args { input: None, literal_input: false, more: Vec::new(), out: None, top: None, min_score: None, no_parents: false, model: None,
                       device: "auto".into(), gpus: "auto".into(), threads: 0, isa: "auto".into(), dump: None, scores: None, batch_tokens: 0, format: None, json: false };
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
            "--model" => a.model = Some(val()),
            "--device" => a.device = val().to_lowercase(),
            "--gpus" => a.gpus = val(),
            "--threads" => a.threads = num(val(), arg),
            "--isa" => a.isa = val(),
            "--dump" => a.dump = Some(PathBuf::from(val())),
            "--scores" => a.scores = Some(PathBuf::from(val())),
            "--batch-tokens" => a.batch_tokens = num(val(), arg),
            "--format" => a.format = Some(Format::parse(&val()).unwrap_or_else(|| fail("--format: tsv, csv, json, jsonl or gaf"))),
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
    let dirs = download::model_dirs();
    let mut found: Vec<(u64, PathBuf)> = Vec::new();
    for d in &dirs {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().to_lowercase();
            if name.starts_with("finch") && name.ends_with(".safetensors") && want.as_ref().map_or(true, |w| name.contains(&w.to_lowercase()))
                && !found.iter().any(|(_, p)| p.file_name() == Some(&e.file_name())) {
                found.push((std::fs::metadata(e.path()).map_or(0, |m| m.len()), e.path())); // the file's size, also through a link
            }
        }
    }
    // a file cut short (an unfinished download) is passed over, so that a whole one next to it is used
    found.sort();
    let (whole, cut): (Vec<_>, Vec<_>) = found.into_iter().partition(|(_, p)| weights::check(p).is_ok());
    if whole.is_empty() {
        if let Some((_, p)) = cut.first() {
            fail(&weights::check(p).unwrap_err());
        }
    }
    for (_, p) in &cut {
        eprintln!("finch: {}", weights::check(p).unwrap_err());
    }
    let found = whole;
    match (found.first(), want) {
        (Some((_, p)), _) => {
            if found.len() > 1 {
                let others: Vec<String> = found[1..].iter().map(|(_, p)| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
                eprintln!("using {} (also here: {}; choose with --model)", p.file_name().unwrap().to_string_lossy(), others.join(", "));
            }
            p.clone()
        }
        (None, Some(w)) => fail(&format!("no weights file matches {w}")),
        (None, None) => fail("no weights file found: run finch download (or put finch-650m.safetensors next to the program, or give --model FILE)"),
    }
}

struct Device {
    name: String,
    int16: bool, // the CPU device (the int16 multiplies: its own tolerances); not the reference arithmetic
    kernels: Box<dyn Kernels>, // CPU kernels: the whole model on a CPU device, the head on a Vulkan/Metal device
    metal: Option<metal::Gpu>,
    gpu: Option<vk::Gpu>,
    cuda: Option<cuda::Gpu>, // the whole model on the card
    gpus: Option<gpus::Gpus>, // several cards (--gpus), each with the whole model, on threads of their own
}

/// The NVIDIA cards --gpus asks for (CUDA indices, best first). Err: there is no CUDA device (why).
fn cuda_cards(args: &Args) -> Result<Vec<usize>, String> {
    let order = cuda::order()?;
    let Some(best) = order.first() else { return Err("no CUDA device on this computer".into()) };
    let g = args.gpus.as_str();
    let bad = || -> ! { fail(&format!("--gpus {g}: auto, all, a number of cards, or card indices such as 0,2 (finch info lists the cards)")) };
    Ok(match g {
        // cards of another compute capability run other kernels, whose results differ in the last digits
        "auto" => order.iter().filter(|c| c.2 == best.2).map(|c| c.0).collect(),
        "all" => order.iter().map(|c| c.0).collect(),
        _ if g.contains(',') => {
            let mut list = Vec::new();
            for x in g.split(',').map(str::trim).filter(|x| !x.is_empty()) {
                let i: usize = x.parse().unwrap_or_else(|_| bad());
                if !order.iter().any(|c| c.0 == i) {
                    fail(&format!("--gpus {g}: there is no NVIDIA card {i} here (finch info lists them)"));
                }
                if !list.contains(&i) {
                    list.push(i);
                }
            }
            if list.is_empty() {
                bad()
            }
            list
        }
        _ => {
            let n: usize = g.parse().ok().filter(|&n| n > 0).unwrap_or_else(|| bad());
            if n > order.len() {
                fail(&format!("--gpus {n}: this computer has {} NVIDIA card{} (finch info lists them)", order.len(), if order.len() == 1 { "" } else { "s" }));
            }
            order[..n].iter().map(|c| c.0).collect()
        }
    })
}

impl Device {
    /// --device auto: an NVIDIA card through CUDA, else a GPU through Vulkan, each if it opens and reproduces the
    /// reference scores, else the CPU. gpu: an NVIDIA card through CUDA if one opens, else a Vulkan GPU (never a
    /// software renderer), else stop (the GUI's gpu switch opens this too). cpu, ref: as named. cuda, cuda:TEXT,
    /// vulkan, vulkan:TEXT: the best such device / the one whose index or name contains TEXT, or stop; gpu:TEXT: such
    /// a CUDA card, else such a Vulkan device. auto, cuda and gpu use the cards --gpus says; one card (one there, --gpus 1,
    /// cuda:TEXT, gpu:TEXT, --dump) runs on this thread, several on threads of their own.
    fn open(args: &Args, m: &Arc<Model>) -> Device {
        let isa = cpu::Isa::select(&args.isa).unwrap_or_else(|e| fail(&e));
        // GPU devices keep CPU kernels for the head (Vulkan) and for finishing a run when the card fails
        let cpu_kernels = |args: &Args| fast::kernels(args.threads, isa).1;
        let cpu = |args: &Args| {
            let (name, kernels) = fast::kernels(args.threads, isa);
            Device { name, int16: true, kernels, metal: None, gpu: None, cuda: None, gpus: None }
        };
        let d = args.device.as_str();
        let debug = std::env::var_os("FINCH_DEBUG").is_some();
        let gpu = d == "gpu" || d.starts_with("gpu:"); // Metal (macOS), CUDA, else Vulkan
        let mut no_metal = String::new();
        let mut no_cuda = String::new(); // with gpu: why CUDA did not open
        if cfg!(target_os = "macos") && (d == "auto" || d == "metal" || d.starts_with("metal:") || gpu) {
            match metal::Gpu::open(m, d.strip_prefix("metal:").or(d.strip_prefix("gpu:"))) {
                Ok(g) => {
                    let mut dev = Device { name: g.name.clone(), int16: false, kernels: cpu_kernels(args), metal: Some(g), gpu: None, cuda: None, gpus: None };
                    if d != "auto" {
                        return dev;
                    }
                    if !passes(tolerance(&dev), check(m, &mut dev, 2)) || dev.metal.is_none() {
                        eprintln!("{} does not reproduce the reference scores; not using it", dev.name);
                    } else {
                        let (gpu_speed, cpu_speed) = (dev.metal.as_ref().map_or(0.0, |g| g.speed()), cpu_speed(m, dev.kernels.as_ref()));
                        if debug {
                            eprintln!("speed of the largest layer: Metal {:.0} GFLOP/s, CPU {:.0} GFLOP/s", gpu_speed / 1e9, cpu_speed / 1e9);
                        }
                        if gpu_speed >= cpu_speed {
                            return dev;
                        }
                        return cpu(args);
                    }
                }
                Err(e) if gpu => no_metal = e,
                Err(e) if d != "auto" => fail(&format!("Metal: {e}")),
                Err(e) if debug => eprintln!("no Metal: {e}"),
                Err(_) => {}
            }
        } else if d == "metal" || d.starts_with("metal:") {
            fail("Metal: only available on macOS");
        }
        if d == "auto" || d == "cuda" || d.starts_with("cuda:") || gpu {
            let one = |pick: &str| cuda::Gpu::open(m, Some(pick)).map(|g| (Some(g), None));
            let opened = match d.strip_prefix("cuda:").or(d.strip_prefix("gpu:")) {
                Some(_) if args.gpus != "auto" => fail("--device cuda:NAME / gpu:NAME is one card; for several use --device cuda --gpus LIST"),
                Some(text) => one(text),
                None => {
                    // finding the cards starts the driver: on the start-up line apart from the cards' own times
                    let t = Instant::now();
                    let found = cuda_cards(args);
                    let found_in = t.elapsed().as_secs_f64();
                    found.and_then(|list| {
                        // one card, or --dump (one card's tensors): on this thread, as finch always ran
                        if list.len() == 1 || args.dump.is_some() { cuda::Gpu::open_index(m, list[0]).map(|g| (Some(g), None)) } else { gpus::Gpus::open(m, &list).map(|g| (None, Some(g))) }
                    }).map(|(mut one, mut several)| {
                        if let Some(s) = one.as_mut().map(|g| &mut g.startup).or(several.as_mut().map(|g| &mut g.startup)) {
                            *s = format!("finding the cards {found_in:.2} s, {s}");
                        }
                        (one, several)
                    })
                }
            };
            match opened {
                Ok((Some(g), _)) => {
                    let mut dev = Device { name: g.name.clone(), int16: false, kernels: cpu_kernels(args), metal: None, gpu: None, cuda: Some(g), gpus: None };
                    if d != "auto" || (passes(tolerance(&dev), check(m, &mut dev, 2)) && dev.cuda.is_some()) {
                        return dev;
                    }
                    eprintln!("{} does not reproduce the reference scores; not using it", dev.name);
                }
                Ok((None, Some(mut g))) => {
                    if d == "auto" {
                        // every card checked at once, on the same sequences; a card that fails is left out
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
                        return Device { name: g.name.clone(), int16: false, kernels: cpu_kernels(args), metal: None, gpu: None, cuda: None, gpus: Some(g) };
                    }
                    eprintln!("no NVIDIA card reproduces the reference scores; not using them");
                }
                Ok((None, None)) => unreachable!(),
                Err(e) if args.gpus != "auto" => fail(&format!("--gpus {}: {e}", args.gpus)), // cards were asked for
                Err(e) if gpu => no_cuda = e,
                Err(e) if d != "auto" => fail(&format!("CUDA: {e}")),
                // a card that works but has too little free memory for this model: say why it is not used
                Err(e) if e.contains("out of GPU memory") => eprintln!("not using the NVIDIA card: too little free memory for this model ({e})"),
                Err(e) if debug => eprintln!("no CUDA: {e}"),
                Err(_) => {}
            }
        }
        match d {
            "ref" => Device { name: "reference arithmetic (slow)".into(), int16: false, kernels: Box::new(ops::Reference), metal: None, gpu: None, cuda: None, gpus: None },
            "cpu" => cpu(args),
            _ if d == "auto" || d == "vulkan" || d.starts_with("vulkan:") || gpu => {
                match vk::Gpu::open(m, d.strip_prefix("vulkan:").or(d.strip_prefix("gpu:"))) {
                    Ok(g) => {
                        let mut dev = Device { name: g.name.clone(), int16: false, kernels: cpu_kernels(args), metal: None, gpu: Some(g), cuda: None, gpus: None };
                        if d != "auto" {
                            return dev;
                        }
                        if !passes(tolerance(&dev), check(m, &mut dev, 2)) || dev.gpu.is_none() {
                            eprintln!("{} does not reproduce the reference scores; using the CPU", dev.name);
                            return cpu(args);
                        }
                        // a weak GPU (some integrated graphics) can be slower than the processor: use the faster one
                        let (gpu_speed, cpu_speed) = (dev.gpu.as_ref().map_or(0.0, |g| g.speed()), cpu_speed(m, dev.kernels.as_ref()));
                        if debug {
                            eprintln!("speed of the largest layer: GPU {:.0} GFLOP/s, CPU {:.0} GFLOP/s", gpu_speed / 1e9, cpu_speed / 1e9);
                        }
                        if gpu_speed >= cpu_speed { dev } else { cpu(args) }
                    }
                    Err(e) if d == "auto" => {
                        if debug {
                            eprintln!("no GPU: {e}");
                        }
                        cpu(args)
                    }
                    Err(e) if gpu => {
                        if !no_metal.is_empty() {
                            fail(&format!("no usable GPU (Metal: {no_metal}; Vulkan: {e})"))
                        }
                        fail(&format!("no usable GPU (CUDA: {no_cuda}; Vulkan: {e})"))
                    }
                    Err(e) => fail(&format!("Vulkan: {e}")),
                }
            }
            _ => fail(&format!("unknown --device {d} (auto, gpu, cpu, metal, cuda, vulkan, metal:NAME, cuda:NAME, vulkan:NAME, gpu:NAME, ref)")),
        }
    }
    fn budget(&self) -> usize {
        self.cuda.as_ref().map(|g| g.batch_tokens())
            .or(self.gpus.as_ref().map(|g| g.budget))
            .or(self.metal.as_ref().map(|g| g.batch_tokens()))
            .or(self.gpu.as_ref().map(|g| g.batch_tokens()))
            .unwrap_or(4096)
    }
    /// The whole pass on NVIDIA cards (one or several).
    fn on_cards(&self) -> bool {
        self.cuda.is_some() || self.gpus.is_some()
    }
    /// The path the arithmetic takes, as tools/compare.py names its tolerances.
    fn path(&self) -> &'static str {
        if self.on_cards() { "cuda" } else if self.metal.is_some() { "metal" } else if self.gpu.is_some() { "vulkan" } else if self.int16 { "cpu-int16" } else { "cpu" }
    }
    fn encode(&mut self, m: &Model, ids: &[u32], spans: &[Span], tap: &mut dyn FnMut(&str, &[f32]), dumping: bool) -> Vec<f32> {
        let _t = timer::Timer::start("encode");
        if let Some(g) = &mut self.gpu {
            match g.encode(m, ids, spans, if dumping { Some(&mut *tap) } else { None }) {
                Ok(hidden) => return hidden,
                Err(e) => {
                    // a GPU that fails mid-run (driver reset, out of memory): finish on the CPU
                    eprintln!("{}: {e}; continuing on the CPU", self.name);
                    self.gpu = None;
                    self.int16 = true;
                    self.name = "CPU".to_string();
                }
            }
        }
        ops::encode(self.kernels.as_ref(), m, ids, spans, tap)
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

/// What the model says about one protein: `raw` scores (terms), before the ontology. `logits` and `pooled` (the
/// head's input) are there for --dump; the CUDA path fills them only then. `focus` (per-residue composite attention
/// fold-enrichment) is filled only when requested by the GUI for small inputs.
pub(crate) struct Scores {
    pub raw: Vec<f32>,
    pub logits: Vec<f32>,
    pub pooled: Vec<f32>,
    pub focus: Vec<f32>,
}

/// The windows of a protein of `length` residues for the CUDA path, which joins them on the card: (first residue,
/// weight of each residue of the window in the joined state). Layout and weights are seq::windows and seq::join's.
fn plan(length: usize, window: usize) -> Vec<(usize, Vec<f32>)> {
    let windows = seq::windows(length, window);
    windows.iter().map(|w| w.0).zip(seq::join_weights(&windows)).collect()
}

/// The CUDA path's batch from protein `k` on: whole proteins in input order, up to `budget` tokens (a longer protein
/// alone) and cuda::BATCH_PROTEINS proteins; and its windows as (protein, window, first token, tokens), for --dump.
/// FINCH_BATCH_PROTEINS (hidden, for tests of batch independence): fewer proteins per batch, on one card or several.
fn cuda_batch(m: &Model, seqs: &[String], k: usize, budget: usize) -> (cuda::Batch, Vec<(usize, usize, usize, usize)>) {
    let most = std::env::var("FINCH_BATCH_PROTEINS").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).map_or(cuda::BATCH_PROTEINS, |n: usize| n.min(cuda::BATCH_PROTEINS));
    let mut batch = cuda::Batch::new();
    let mut wins = Vec::new();
    while k + batch.proteins() < seqs.len() && batch.proteins() < most {
        let p = k + batch.proteins();
        let plan = plan(seqs[p].chars().count(), m.window);
        let tokens: usize = plan.iter().map(|(_, w)| w.len() + 2).sum();
        if batch.proteins() > 0 && batch.ids.len() + tokens > budget {
            break;
        }
        for (i, (_, w)) in plan.iter().enumerate() {
            wins.push((p, i, batch.ids.len() + plan[..i].iter().map(|(_, w)| w.len() + 2).sum::<usize>(), w.len() + 2));
        }
        batch.add(m, &seq::tokens(m, &seqs[p]), &plan);
    }
    (batch, wins)
}

/// Finishes a pending GPU batch and emits its proteins in order; on error, switches `dev` to CPU and returns `Err(at)`.
fn finish_cuda_pending(dev: &mut Device, pending: Option<(usize, usize, cuda::Pending)>, terms: usize, k: &mut usize, emit: &mut dyn FnMut(usize, Scores)) -> Result<(), usize> {
    let Some((pk, pn, p)) = pending else { return Ok(()) };
    let timer = timer::Timer::start("cuda_pass");
    let res = dev.cuda.as_mut().unwrap().finish(p);
    drop(timer);
    match res {
        Ok(scores) => {
            for i in 0..pn {
                emit(pk + i, Scores { raw: scores[i * terms..(i + 1) * terms].to_vec(), logits: Vec::new(), pooled: Vec::new(), focus: Vec::new() });
            }
            *k = pk + pn;
            Ok(())
        }
        Err(e) => {
            eprintln!("{}: {e}; continuing on the CPU", dev.name);
            (dev.cuda, dev.int16, dev.name) = (None, true, "CPU".to_string());
            Err(pk)
        }
    }
}

/// The CUDA path of `run` on one card: batches of whole proteins, everything on the card. When not dumping tensors or
/// computing per-residue focus (and unless FINCH_CUDA_SYNC=1), overlaps CPU prep/emission + H2D upload of batch N+1
/// with GPU compute of batch N and D2H download of batch N-1. Returns how many proteins it did: all of them, unless
/// the card failed (then the caller finishes on the CPU).
fn run_cuda(m: &Model, dev: &mut Device, seqs: &[String], budget: usize, dump: Option<&Path>, want_focus: bool, emit: &mut dyn FnMut(usize, Scores)) -> usize {
    let (width, terms) = (m.width, m.terms.len());
    let fail_at = gpus::injected(1)[0];
    let mut budget = budget; // smaller if the card runs out of memory
    let mut k = 0;
    let mut count = 0;
    if dump.is_some() || want_focus || std::env::var_os("FINCH_CUDA_SYNC").is_some() {
        while k < seqs.len() {
            let (batch, wins) = cuda_batch(m, seqs, k, budget);
            let n = batch.proteins();
            let (mut pooled, mut logits) = (Vec::new(), Vec::new());
            let mut tap = |name: &str, x: &[f32]| match name {
                "pooled" => pooled = x.to_vec(),
                "logits" => logits = x.to_vec(),
                _ => for &(p, i, start, len) in &wins {
                    let path = dump.unwrap().join(format!("s{p:02}.w{i}.{name}.npy"));
                    npy::write(&path, &x[start * width..(start + len) * width], &[len, width]).unwrap();
                },
            };
            let timer = timer::Timer::start("cuda_pass");
            count += 1;
            let out = if fail_at == Some(count) {
                Err(format!("failure injected at its batch {count} (FINCH_CUDA_FAIL)"))
            } else {
                dev.cuda.as_mut().unwrap().forward(&batch, if dump.is_some() { Some(&mut tap) } else { None }, want_focus.then_some(m))
            };
            drop(timer);
            let (scores, mut focuses) = match out {
                Ok(s) => s,
                Err(e) if e.contains("out of GPU memory") && n > 1 => {
                    // the card has less memory free than when it was opened: smaller batches
                    budget = (batch.ids.len() / 2).max(1);
                    eprintln!("{}: {e}; going on with batches of {budget} tokens", dev.name);
                    continue;
                }
                Err(e) if e.contains("out of GPU memory") && dump.is_none() => {
                    // one protein too long for the card's memory (a batch of its own): it alone on the CPU (the CPU
                    // kernels the device keeps), the rest on the card; unwind-safe so GUI cancel keeps `dev.cuda`
                    eprintln!("{}: {e}; protein {} ({} residues) does not fit on the card: computing it on the CPU", dev.name, k + 1, seqs[k].chars().count());
                    on_cpu(m, &mut dev.kernels, &seqs[k], want_focus, &mut |s| emit(k, s));
                    k += 1;
                    continue;
                }
                Err(e) => {
                    // a card that fails mid-run (driver reset, out of memory): finish on the CPU
                    eprintln!("{}: {e}; continuing on the CPU", dev.name);
                    (dev.cuda, dev.int16, dev.name) = (None, true, "CPU".to_string());
                    return k;
                }
            };
            if let Some(dir) = dump {
                for &(p, i, start, len) in &wins {
                    let t: Vec<i32> = batch.ids[start..start + len].iter().map(|&x| x as i32).collect();
                    npy::write(&dir.join(format!("s{p:02}.w{i}.tokens.npy")), &t, &[len]).unwrap();
                }
            }
            for i in 0..n {
                let part = |x: &[f32]| if x.is_empty() { Vec::new() } else { x[i * x.len() / n..(i + 1) * x.len() / n].to_vec() };
                let focus = if want_focus && i < focuses.len() { std::mem::take(&mut focuses[i]) } else { Vec::new() };
                emit(k + i, Scores { raw: scores[i * terms..(i + 1) * terms].to_vec(), logits: part(&logits), pooled: part(&pooled), focus });
            }
            k += n;
        }
        return k;
    }

    let mut next_k = 0;
    let mut pending: Option<(usize, usize, cuda::Pending)> = None;
    while k < seqs.len() {
        if next_k < seqs.len() {
            let (batch, _) = cuda_batch(m, seqs, next_k, budget);
            let n = batch.proteins();
            let timer = timer::Timer::start("cuda_pass");
            count += 1;
            let submit = if fail_at == Some(count) {
                Err(format!("failure injected at its batch {count} (FINCH_CUDA_FAIL)"))
            } else {
                dev.cuda.as_mut().unwrap().begin(&batch)
            };
            drop(timer);
            match submit {
                Ok(handle) => {
                    let prev = pending.replace((next_k, n, handle));
                    next_k += n;
                    if let Err(at) = finish_cuda_pending(dev, prev, terms, &mut k, emit) {
                        return at;
                    }
                }
                Err(e) => {
                    if let Err(at) = finish_cuda_pending(dev, pending.take(), terms, &mut k, emit) {
                        return at;
                    }
                    if e.contains("out of GPU memory") && n > 1 {
                        budget = (batch.ids.len() / 2).max(1);
                        eprintln!("{}: {e}; going on with batches of {budget} tokens", dev.name);
                        continue;
                    }
                    if e.contains("out of GPU memory") {
                        eprintln!("{}: {e}; protein {} ({} residues) does not fit on the card: computing it on the CPU", dev.name, k + 1, seqs[k].chars().count());
                        on_cpu(m, &mut dev.kernels, &seqs[k], false, &mut |s| emit(k, s));
                        k += 1;
                        next_k = k;
                        continue;
                    }
                    eprintln!("{}: {e}; continuing on the CPU", dev.name);
                    (dev.cuda, dev.int16, dev.name) = (None, true, "CPU".to_string());
                    return k;
                }
            }
        } else if let Err(at) = finish_cuda_pending(dev, pending.take(), terms, &mut k, emit) {
            return at;
        }
    }
    k
}

/// The CUDA path of `run` on several cards (gpus.rs): the batches `cuda_batch` makes, in one queue the cards take
/// from, and the scores handed to `emit` in input order. Returns how many proteins it did: all of them, unless every
/// card failed (then the caller finishes on the CPU); a card that fails leaves its batches to the others.
/// Out of memory (gpus.rs): the card halves the batch and later batches are smaller; a protein that does not fit on
/// a card alone is computed on the CPU (the CPU kernels the device keeps), in its place, as on one card.
fn run_gpus(m: &Model, dev: &mut Device, seqs: &[String], budget: usize, want_focus: bool, emit: &mut dyn FnMut(usize, Scores)) -> usize {
    let g = dev.gpus.as_mut().unwrap();
    let kernels = &mut dev.kernels;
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
        let (batch, _) = cuda_batch(m, seqs, k, budget.min(limit.load(std::sync::atomic::Ordering::SeqCst)));
        let first = k;
        k += batch.proteins();
        Some((first, Arc::new(batch), want_focus))
    }, |(first, batch, _), mut out| {
        let _t = timer::Timer::start("emit");
        for i in 0..batch.proteins() {
            let p = first + i;
            if out.unfit.contains(&i) {
                eprintln!("{name}: out of GPU memory; protein {} ({} residues) does not fit on the card: computing it on the CPU", p + 1, seqs[p].chars().count());
                on_cpu(m, kernels, &seqs[p], want_focus, &mut |s| emit(p, s));
            } else {
                let focus = if want_focus && i < out.focus.len() { std::mem::take(&mut out.focus[i]) } else { Vec::new() };
                emit(p, Scores { raw: out.scores[i * terms..(i + 1) * terms].to_vec(), logits: Vec::new(), pooled: Vec::new(), focus });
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
    (dev.gpus, dev.int16, dev.name) = (None, true, "CPU".to_string());
    done
}

/// One protein on the CPU with `kernels` (the CPU kernels a GPU device keeps), for a protein too long for the
/// card's memory; `kernels` is given back also if `emit` unwinds (the GUI's cancel).
fn on_cpu(m: &Model, kernels: &mut Box<dyn Kernels>, seq: &String, want_focus: bool, emit: &mut dyn FnMut(Scores)) {
    let mut cpu = Device { name: "CPU".into(), int16: false, kernels: std::mem::replace(kernels, Box::new(ops::Reference)), metal: None, gpu: None, cuda: None, gpus: None };
    let budget = cpu.budget();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_slice(m, &mut cpu, std::slice::from_ref(seq), budget, None, want_focus, &mut |_, s| emit(s))));
    *kernels = cpu.kernels;
    if let Err(e) = r {
        std::panic::resume_unwind(e);
    }
}

/// The Metal path of `run`: batches of whole proteins, full pass (embed -> layers -> blend -> pool -> head -> sigmoid)
/// on Apple Metal unified memory. Matches `run_cuda` with OOM batch-halving and unwind-safe single-protein CPU fallback.
fn run_metal(m: &Model, dev: &mut Device, seqs: &[String], budget: usize, dump: Option<&Path>, want_focus: bool, emit: &mut dyn FnMut(usize, Scores)) -> usize {
    let (width, terms) = (m.width, m.terms.len());
    let mut budget = budget;
    let mut k = 0;
    while k < seqs.len() {
        let (batch, wins) = cuda_batch(m, seqs, k, budget);
        let n = batch.proteins();
        let (mut pooled, mut logits) = (Vec::new(), Vec::new());
        let mut tap = |name: &str, x: &[f32]| match name {
            "pooled" => pooled = x.to_vec(),
            "logits" => logits = x.to_vec(),
            _ => for &(p, i, start, len) in &wins {
                let path = dump.unwrap().join(format!("s{p:02}.w{i}.{name}.npy"));
                npy::write(&path, &x[start * width..(start + len) * width], &[len, width]).unwrap();
            },
        };
        let timer = timer::Timer::start("metal_pass");
        let out = dev.metal.as_mut().unwrap().forward(&batch, if dump.is_some() { Some(&mut tap) } else { None }, want_focus.then_some(m));
        drop(timer);
        let (scores, mut focuses) = match out {
            Ok(s) => s,
            Err(e) if e.contains("out of GPU memory") && n > 1 => {
                budget = (batch.ids.len() / 2).max(1);
                eprintln!("{}: {e}; going on with batches of {budget} tokens", dev.name);
                continue;
            }
            Err(e) if e.contains("out of GPU memory") && dump.is_none() => {
                eprintln!("{}: {e}; protein {} ({} residues) does not fit on the GPU: computing it on the CPU", dev.name, k + 1, seqs[k].chars().count());
                let g = dev.metal.take();
                let cpu_budget = dev.budget();
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_slice(m, dev, &seqs[k..k + 1], cpu_budget, None, want_focus, &mut |_, s| emit(k, s));
                }));
                dev.metal = g;
                if let Err(p) = r {
                    std::panic::resume_unwind(p);
                }
                k += 1;
                continue;
            }
            Err(e) => {
                eprintln!("{}: {e}; continuing on the CPU", dev.name);
                dev.metal = None;
                dev.int16 = true;
                dev.name = "CPU".to_string();
                return k;
            }
        };
        if let Some(dir) = dump {
            for &(p, i, start, len) in &wins {
                let t: Vec<i32> = batch.ids[start..start + len].iter().map(|&x| x as i32).collect();
                npy::write(&dir.join(format!("s{p:02}.w{i}.tokens.npy")), &t, &[len]).unwrap();
            }
        }
        for i in 0..n {
            let part = |x: &[f32]| if x.is_empty() { Vec::new() } else { x[i * x.len() / n..(i + 1) * x.len() / n].to_vec() };
            let focus = if want_focus && i < focuses.len() { std::mem::take(&mut focuses[i]) } else { Vec::new() };
            emit(k + i, Scores { raw: scores[i * terms..(i + 1) * terms].to_vec(), logits: part(&logits), pooled: part(&pooled), focus });
        }
        k += n;
    }
    k
}

/// Runs a slice of proteins through the active device in slice order without reordering.
fn run_slice(m: &Model, dev: &mut Device, seqs: &[String], budget: usize, dump: Option<&Path>, want_focus: bool, emit: &mut dyn FnMut(usize, Scores)) {
    struct Win {
        protein: usize,
        index: usize,
        start: usize,
        size: usize,
        last: bool,
    }
    let full_gpu = dev.on_cards() || dev.metal.is_some();
    let done = if dev.gpus.is_some() {
        run_gpus(m, dev, seqs, budget, want_focus, emit) // (never with --dump: Device::open takes one card then)
    } else if dev.cuda.is_some() {
        run_cuda(m, dev, seqs, budget, dump, want_focus, emit)
    } else if dev.metal.is_some() {
        run_metal(m, dev, seqs, budget, dump, want_focus, emit)
    } else {
        0
    };
    let budget = if full_gpu { dev.budget() } else { budget }; // after a GPU's failure: the CPU's batches
    let mut wins = Vec::new();
    for (p, s) in seqs.iter().enumerate().skip(done) {
        let w = seq::windows(s.chars().count(), m.window);
        for (i, &(start, size)) in w.iter().enumerate() {
            wins.push(Win { protein: p, index: i, start, size, last: i + 1 == w.len() });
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
        let mut tap = |name: &str, x: &[f32]| {
            if let Some(dir) = dump {
                for (w, s) in batch.iter().zip(&spans) {
                    let path = dir.join(format!("s{:02}.w{}.{name}.npy", w.protein, w.index));
                    npy::write(&path, &x[s.start * width..(s.start + s.len) * width], &[s.len, width]).unwrap();
                }
            }
        };
        let hidden = dev.encode(m, &ids, &spans, &mut tap, dump.is_some());
        if let Some(dir) = dump {
            for (w, s) in batch.iter().zip(&spans) {
                let t: Vec<i32> = ids[s.start..s.start + s.len].iter().map(|&x| x as i32).collect();
                npy::write(&dir.join(format!("s{:02}.w{}.tokens.npy", w.protein, w.index)), &t, &[s.len]).unwrap();
            }
        }
        for (w, s) in batch.iter().zip(&spans) {
            seq::join(&mut states, &hidden[(s.start + 1) * width..(s.start + s.len - 1) * width], w.start, width);
            if w.last {
                let _t = timer::Timer::start("head");
                let (pooled, focus) = if want_focus {
                    ops::pool_with_focus(m, &states)
                } else {
                    (ops::pool(m, &states), Vec::new())
                };
                let logits = ops::head(dev.kernels.as_ref(), m, &pooled);
                states.clear();
                emit(w.protein, Scores { raw: sigmoid(&logits), logits, pooled, focus });
            }
        }
    }
}

/// Runs the proteins through the model with unified chunked length-bucketing (`CHUNK_PROTEINS`): each chunk is
/// sorted longest-first for the backend and emitted to `emit(orig_idx, scores)` in exact original input order.
/// Reordering is skipped when `dump.is_some()` (so `--dump s00.w0.*` filenames stay 1:1 with input order) or
/// `seqs.len() <= 2`. When `on_progress` is given, it is invoked with `(orig_idx, immediately_emitted)` right
/// after each protein finishes on the backend.
pub(crate) fn run_opts(
    m: &Model,
    dev: &mut Device,
    seqs: &[String],
    budget: usize,
    dump: Option<&Path>,
    want_focus: bool,
    mut on_progress: Option<&mut dyn FnMut(usize, bool)>,
    emit: &mut dyn FnMut(usize, Scores),
) {
    if dump.is_some() || seqs.len() <= 2 {
        run_slice(m, dev, seqs, budget, dump, want_focus, &mut |p, s| {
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
        let was_gpu = dev.on_cards() || dev.metal.is_some();
        run_slice(m, dev, &sorted_seqs, chunk_budget, None, want_focus, &mut |sorted_i, scores| {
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
        if was_gpu && !(dev.on_cards() || dev.metal.is_some()) {
            chunk_budget = dev.budget();
        }
        base = end;
    }
}

/// Runs the proteins through the model in input order; `emit(index, scores)` is called once per protein, in order.
/// `dump`: folder for the intermediate tensors (.npy, named as tools/golden.py names them).
fn run(m: &Model, dev: &mut Device, seqs: &[String], budget: usize, dump: Option<&Path>, emit: &mut dyn FnMut(usize, Scores)) {
    run_opts(m, dev, seqs, budget, dump, false, None, emit);
}

fn sigmoid(logits: &[f32]) -> Vec<f32> {
    logits.iter().map(|&x| math::sigmoid(x as f64) as f32).collect()
}

/// What a device may show in the self-test: (the largest difference from the reference scores, the average error of
/// the logits). FP32 paths (Vulkan FP32, the reference arithmetic): 2e-3 at most.
fn tolerance(dev: &Device) -> (f32, f32) {
    if dev.on_cards() || dev.metal.as_ref().is_some_and(|g| g.uses_simdgroup()) || dev.gpu.as_ref().is_some_and(|g| g.uses_fp16()) {
        TOLERANCE_CUDA
    } else if dev.int16 {
        TOLERANCE_INT16
    } else {
        (2e-3, f32::INFINITY)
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
    run(m, dev, &all[skip..], budget, None, &mut |p, s| {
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
        let (batch, _) = cuda_batch(m, &all, k, g.budget);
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
    if let Some(g) = dev.gpus.as_mut() {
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
    let (on_card, on_metal, on_vk) = (dev.cuda.is_some(), dev.metal.is_some(), dev.gpu.is_some());
    let result = check(m, dev, usize::MAX);
    // a GPU that failed part-way left the rest to the CPU: those scores pass, the GPU did not
    if on_card && dev.cuda.is_none() {
        return (vec![TestRow { name: orig_name, ok: false, result: Err("the CUDA device failed during the test and the CPU finished it".into()) }], limit);
    }
    if on_metal && dev.metal.is_none() {
        return (vec![TestRow { name: orig_name, ok: false, result: Err("the Metal device failed during the test and the CPU finished it".into()) }], limit);
    }
    if on_vk && dev.gpu.is_none() {
        return (vec![TestRow { name: orig_name, ok: false, result: Err("the Vulkan device failed during the test and the CPU finished it".into()) }], limit);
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
pub(crate) fn info_rows(args: &Args) -> Vec<(String, String)> {
    let desc = cpu::describe();
    let proc_line = if desc.is_empty() { format!("{} threads", args.threads) } else { format!("{} threads; {desc}", args.threads) };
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
            if let Ok(list) = cuda_cards(args) {
                let list: Vec<String> = list.iter().map(|i| i.to_string()).collect();
                rows.push(("cards used".into(), format!("{} (--gpus {})", list.join(", "), args.gpus)));
            }
        }
        Err(e) => rows.push(("CUDA".into(), format!("none ({e})"))),
    }
    let gpus = vk::devices();
    if gpus.is_empty() {
        rows.push(("Vulkan".into(), "none".into()));
    }
    rows.extend(gpus.into_iter().map(|g| ("Vulkan device".to_string(), g)));
    rows
}

/// Discovers `finch*.safetensors` files in `download::model_dirs()` (plus an explicit `--model FILE`, if given),
/// deduplicated by file name and ordered smallest first.
fn discover_models(extra: Option<&str>) -> Vec<PathBuf> {
    let mut found: Vec<(u64, PathBuf)> = Vec::new();
    if let Some(w) = extra {
        let p = Path::new(w);
        if p.is_file() {
            found.push((std::fs::metadata(p).map_or(0, |m| m.len()), p.to_path_buf()));
        }
    }
    for d in &download::model_dirs() {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().to_lowercase();
            if name.starts_with("finch") && name.ends_with(".safetensors")
                && !found.iter().any(|(_, p)| p.file_name() == Some(&e.file_name()))
            {
                found.push((std::fs::metadata(e.path()).map_or(0, |m| m.len()), e.path()));
            }
        }
    }
    found.sort();
    found.into_iter().map(|(_, p)| p).collect()
}

/// Machine-readable JSON for `finch info --json` (and `finch info --format json`).
fn info_json(args: &Args) -> String {
    let jstrs = |items: &[String]| -> String {
        format!("[{}]", items.iter().map(|s| gui::json_str(s)).collect::<Vec<_>>().join(", "))
    };
    let features: Vec<String> = cpu::describe().split_whitespace().map(str::to_string).collect();
    let isa = cpu::Isa::select("auto").unwrap().name();
    let (cuda_driver, cuda_list, cuda_used) = match cuda::devices() {
        Ok((cards, driver)) => {
            let used = if cards.is_empty() { Vec::new() } else { cuda_cards(args).unwrap_or_default() };
            let drv = if cards.is_empty() && driver.is_empty() { "null".to_string() } else { gui::json_str(&driver) };
            (drv, cards, used)
        }
        Err(_) => ("null".to_string(), Vec::new(), Vec::new()),
    };
    let cuda_used_str: Vec<String> = cuda_used.iter().map(usize::to_string).collect();
    let metal_devs = if cfg!(target_os = "macos") { metal::devices() } else { Vec::new() };
    let vk_devs = vk::devices();
    let mut models = Vec::new();
    for path in discover_models(args.model.as_deref()) {
        if let Ok(info) = weights::inspect(&path) {
            let file = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            models.push(format!(
                "    {{\n      \"path\": {},\n      \"file\": {},\n      \"bytes\": {},\n      \"name\": {},\n      \"width\": {},\n      \"layers\": {},\n      \"terms\": {},\n      \"fingerprint\": {}\n    }}",
                gui::json_str(&path.to_string_lossy()),
                gui::json_str(&file),
                info.bytes,
                gui::json_str(&info.name),
                info.width,
                info.layers,
                info.terms,
                gui::json_str(&info.fingerprint),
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
        gui::json_str(env!("CARGO_PKG_VERSION")),
        gui::json_str(std::env::consts::OS),
        gui::json_str(std::env::consts::ARCH),
        args.threads,
        gui::json_str(isa),
        jstrs(&features),
        jstrs(&cuda_list),
        cuda_used_str.join(", "),
        jstrs(&metal_devs),
        jstrs(&vk_devs),
    )
}

/// The proteins to predict: (ids, cleaned sequences) from a file, or a sequence typed on the command line.
/// The proteins of the input: FASTA files (several are read as one; "-" is the standard input), or a sequence given
/// on the command line (capital letters: a mistyped file name is not taken for a protein). (ids, sequences)
fn read_input(inputs: &[String]) -> (Vec<String>, Vec<String>) {
    let mut records = Vec::new();
    for x in inputs {
        let p = Path::new(x);
        let bytes = if x == "-" {
            let mut b = Vec::new();
            std::io::Read::read_to_end(&mut std::io::stdin(), &mut b).unwrap_or_else(|e| fail(&format!("standard input: {e}")));
            b
        } else if p.is_dir() {
            fail(&format!("{x} is a folder; give a FASTA file"))
        } else if p.exists() {
            std::fs::read(p).unwrap_or_else(|e| fail(&format!("{x}: {e}")))
        } else if !x.is_empty() && x.chars().all(|c| c.is_ascii_uppercase() || c == '*') {
            records.push(seq::Record { id: "query".to_string(), header: "query".to_string(), seq: x.to_string() });
            continue;
        } else {
            fail(&format!("{x}: no such file"))
        };
        let raw = gzip::maybe_gunzip(&bytes, None).unwrap_or_else(|e| fail(&format!("{x}: {e}")));
        let text = seq::decode(&raw);
        records.extend(seq::read_records(&text).unwrap_or_else(|e| fail(&format!("{x}: {e}"))));
    }
    let what = if inputs.len() == 1 { inputs[0].as_str() } else { "input" };
    let (records, skipped) = seq::proteins(records).unwrap_or_else(|e| fail(&format!("{what}: {e}")));
    let names = |v: &[String]| format!("{}{}", v[..v.len().min(3)].join(", "), if v.len() > 3 { ", ..." } else { "" });
    if records.is_empty() && !skipped.empty.is_empty() {
        let v = &skipped.empty;
        fail(&format!("{what}: no protein sequences ({} without amino-acid letters: {})", if v.len() == 1 { "the one".to_string() } else { format!("all {}", v.len()) }, names(v)));
    }
    for (v, kind) in [(&skipped.empty, "empty"), (&skipped.nucleotide, "DNA/RNA")] {
        if !v.is_empty() && !records.is_empty() {
            eprintln!("skipping {} {kind} sequence{} ({})", v.len(), if v.len() == 1 { "" } else { "s" }, names(v));
        }
    }
    let (ids, seqs): (Vec<String>, Vec<String>) = records.into_iter().map(|r| (r.id, r.seq)).unzip();
    if let (n @ 1.., Some(first)) = seq::odd_characters(&seqs.iter().map(String::as_str).collect::<Vec<_>>()) {
        eprintln!("note: {n} sequence{} contain{} characters other than letters (the first: {}), read as unknown residues",
                  if n == 1 { "" } else { "s" }, if n == 1 { "s" } else { "" }, ids[first]);
    }
    (ids, seqs)
}

struct CountingWriter<W> {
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

fn partial_path(file: &Path) -> PathBuf {
    let mut s = file.as_os_str().to_os_string();
    s.push(".partial");
    PathBuf::from(s)
}

fn ckpt_path(partial: &Path) -> PathBuf {
    let mut s = partial.as_os_str().to_os_string();
    s.push(".ckpt");
    PathBuf::from(s)
}

/// Deterministic 128-bit FNV-1a fingerprint of a prediction run (inputs, model, format, report settings).
fn run_fingerprint(ids: &[String], seqs: &[String], model_path: &Path, format: Format, report: &go::Report) -> String {
    struct Fnv128(u128);
    impl Fnv128 {
        fn new() -> Self {
            Self(0x6c62272e07bb0142_62b821756295c58d)
        }
        fn bytes(&mut self, b: &[u8]) {
            for &x in b {
                self.0 ^= x as u128;
                self.0 = self.0.wrapping_mul(0x0000000001000000_000000000000013b);
            }
        }
        fn u64(&mut self, v: u64) {
            self.bytes(&v.to_le_bytes());
        }
        fn str(&mut self, s: &str) {
            self.u64(s.len() as u64);
            self.bytes(s.as_bytes());
        }
    }
    let mut h = Fnv128::new();
    h.str("finch-run-1");
    h.u64(seqs.len() as u64);
    for (id, seq) in ids.iter().zip(seqs) {
        h.str(id);
        h.str(seq);
    }
    let model_name = model_path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default();
    h.str(&model_name);
    h.u64(std::fs::metadata(model_path).map_or(0, |m| m.len()));
    h.u64(match format {
        Format::Tsv => 1,
        Format::Csv => 2,
        Format::Json => 3,
        Format::Jsonl => 4,
        Format::Gaf => 5,
    });
    h.u64(report.top as u64);
    let min_bits = if report.min_score == 0.0 { 0.0f32.to_bits() } else { report.min_score.to_bits() };
    h.u64(min_bits as u64);
    h.u64(u64::from(report.no_parents));
    format!("{:032x}", h.0)
}

/// Byte offset immediately after the last `\n` in `path` (0 if there is no newline).
fn last_newline_end(path: &Path, file_len: u64) -> Option<u64> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let mut pos = file_len;
    let mut buf = vec![0u8; 64 * 1024];
    while pos > 0 {
        let step = pos.min(buf.len() as u64) as usize;
        pos -= step as u64;
        f.seek(SeekFrom::Start(pos)).ok()?;
        f.read_exact(&mut buf[..step]).ok()?;
        if let Some(rel) = buf[..step].iter().rposition(|&b| b == b'\n') {
            return Some(pos + rel as u64 + 1);
        }
    }
    Some(0)
}

#[derive(Debug, PartialEq)]
struct ResumeInfo {
    done_count: usize,
    partial_len: u64,
    ckpt_valid_len: usize,
    ckpt_needs_newline: bool,
}

/// Inspects an existing `FILE.partial` + `FILE.partial.ckpt` pair; returns `Some` iff the checkpoint matches
/// `fingerprint` and records at least one completed contiguous protein (`0..done_count`).
fn inspect_resume(partial: &Path, ckpt: &Path, fingerprint: &str, total: usize) -> Option<ResumeInfo> {
    if !partial.is_file() || !ckpt.is_file() {
        return None;
    }
    let partial_file_len = std::fs::metadata(partial).ok()?.len();
    let ckpt_bytes = std::fs::read(ckpt).ok()?;
    let ckpt_text = std::str::from_utf8(&ckpt_bytes).ok()?;
    let (first_line, rest_offset) = match ckpt_text.find('\n') {
        Some(i) => (&ckpt_text[..i], i + 1),
        None => return None,
    };
    if first_line.trim_end_matches('\r') != format!("{CKPT_PREFIX}{fingerprint}") {
        return None;
    }
    let mut done_count = 0usize;
    let mut exact_offset: Option<u64> = None;
    let mut ckpt_valid_len = rest_offset;
    let mut ckpt_needs_newline = false;
    let mut pos = rest_offset;
    while pos < ckpt_text.len() {
        let (line, next_pos, terminated) = match ckpt_text[pos..].find('\n') {
            Some(rel) => (&ckpt_text[pos..pos + rel], pos + rel + 1, true),
            None => (&ckpt_text[pos..], ckpt_text.len(), false),
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if terminated {
                ckpt_valid_len = next_pos;
                ckpt_needs_newline = false;
            }
            pos = next_pos;
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Ok(idx) = parts.next().unwrap_or("").parse::<usize>() else { break };
        if idx != done_count || done_count >= total {
            break;
        }
        match (parts.next(), parts.next()) {
            (Some(off_str), None) => {
                if !terminated {
                    break;
                }
                let Ok(off) = off_str.parse::<u64>() else { break };
                if off > partial_file_len {
                    break;
                }
                exact_offset = Some(off);
            }
            (None, None) => {
                exact_offset = None;
            }
            _ => break,
        }
        done_count += 1;
        ckpt_valid_len = next_pos;
        ckpt_needs_newline = !terminated;
        pos = next_pos;
    }
    if done_count == 0 {
        return None;
    }
    let partial_len = match exact_offset {
        Some(off) => off,
        None => last_newline_end(partial, partial_file_len)?,
    };
    if partial_len == 0 {
        return None;
    }
    Some(ResumeInfo { done_count, partial_len, ckpt_valid_len, ckpt_needs_newline })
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

#[allow(clippy::too_many_arguments)]
fn emit_protein(
    m: &Model,
    ontology: &go::Ontology,
    report: &go::Report,
    format: Format,
    to_file: bool,
    date: &str,
    dump: Option<&Path>,
    all_scores: Option<&mut Vec<f32>>,
    out: &mut CountingWriter<Box<dyn Write>>,
    p: usize,
    id: &str,
    len: usize,
    s: Scores,
) {
    let csv = format == Format::Csv;
    let json = matches!(format, Format::Json | Format::Jsonl);
    let gaf = format == Format::Gaf;
    let raw = s.raw;
    let prop = ontology.propagate(&raw);
    if let Some(d) = dump {
        for (name, x) in [("pooled", &s.pooled), ("logits", &s.logits), ("raw", &raw), ("prop", &prop)] {
            npy::write(&d.join(format!("s{p:02}.{name}.npy")), x, &[x.len()]).unwrap();
        }
    }
    if let Some(all) = all_scores {
        all.extend_from_slice(&prop);
    }
    if !to_file {
        written(writeln!(out, ">{id}  {len} aa"));
    }
    let chosen = report.select(ontology, &prop, &raw);
    if json {
        // every protein, in the input's order, with its terms (perhaps none)
        let jnum = |x: f32| if x.is_finite() { format!("{x:.4}") } else { "null".into() };
        let terms: Vec<String> = chosen.iter().map(|&j| format!("{{\"go_id\":{},\"go_name\":{},\"score\":{},\"raw_score\":{}}}",
            gui::json_str(&m.terms[j]), gui::json_str(&m.names[j]), jnum(prop[j]), jnum(raw[j]))).collect();
        let sep = if format == Format::Json { if p == 0 { "\n" } else { ",\n" } } else { "" };
        written(write!(out, "{sep}{{\"protein_id\":{},\"length\":{len},\"terms\":[{}]}}", gui::json_str(id), terms.join(",")));
        if format == Format::Jsonl {
            written(writeln!(out));
        }
    }
    for j in chosen.into_iter().filter(|_| !json) {
        if gaf {
            written(writeln!(out, "{}", gaf_row(id, &m.terms[j], date)));
        } else if to_file {
            write_table_row(out, csv, &[id, &m.terms[j], &m.names[j], &format!("{:.4}", prop[j]), &format!("{:.4}", raw[j])]);
        } else {
            written(writeln!(out, "{:.3}  {}  {}", prop[j], m.terms[j], m.names[j]));
        }
    }
    written(out.flush());
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().map(String::as_str) == Some("gui") || (argv.is_empty() && cfg!(windows)) {
        return gui::main(argv.get(1..).unwrap_or(&[]));
    }
    if argv.first().map(String::as_str) == Some("download") {
        return download::download(&argv[1..]);
    }
    let args = parse(&argv);
    let command = args.input.clone().unwrap_or_else(|| {
        println!("{HELP}");
        exit(2)
    });
    if !args.literal_input && command == "info" {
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
        let rows = info_rows(&args);
        let width = rows.iter().map(|r| r.0.len()).max().unwrap_or(0);
        for (label, value) in &rows {
            println!("{label:width$}  {value}");
        }
        return;
    }
    if args.json {
        fail("--json is for finch info (use --format json for predictions)");
    }
    if !args.literal_input && command == "kbench" {
        // hidden: speed of the linear kernel alone (no weights file needed)
        let isa = cpu::Isa::select(&args.isa).unwrap_or_else(|e| fail(&e));
        return fast::kbench(args.threads, isa);
    }
    // the input is read and the table opened before the weights, so that a mistyped name is reported at once
    let builtin = !args.literal_input && ["test", "bench", "abench"].contains(&command.as_str());
    if builtin && !args.more.is_empty() {
        fail(&format!("unexpected argument {}", args.more[0]));
    }
    let streaming_stdin = !builtin && command == "-" && args.more.is_empty();
    let inputs: Vec<String> = if builtin || streaming_stdin { Vec::new() } else { [&[command.clone()][..], &args.more].concat() };
    let (ids, seqs) = if builtin || streaming_stdin { (Vec::new(), Vec::new()) } else { read_input(&inputs) };
    // the table: FILE.partial while the run goes on, FILE when it is over (a run that was stopped leaves no FILE)
    let format = args.format.or_else(|| args.out.as_ref().and_then(|p| p.extension()).and_then(|e| Format::parse(&e.to_string_lossy())))
        .unwrap_or(Format::Tsv);
    let csv = format == Format::Csv;
    let json = matches!(format, Format::Json | Format::Jsonl);
    let gaf = format == Format::Gaf;
    let to_file = args.out.is_some() || args.format.is_some(); // a table (--format alone: to the standard output)
    let report = go::Report {
        top: args.top.unwrap_or(if to_file { usize::MAX } else { 20 }),
        min_score: args.min_score.unwrap_or(if args.no_parents { 0.5 } else if to_file { 0.01 } else { 0.0 }),
        no_parents: args.no_parents,
    };
    // a device or pipe (/dev/null, /dev/stdout, a named pipe) is written as it is, with no .partial
    let special = |p: &Path| std::fs::metadata(p).is_ok_and(|m| !m.is_file() && !m.is_dir());
    let file = args.out.clone().filter(|p| p.as_os_str() != "-" && !builtin);
    if let Some(p) = &file {
        if p.is_dir() {
            fail(&format!("{} is a folder; give a file name", p.display()));
        }
    }
    let can_resume = !builtin && !streaming_stdin && !seqs.is_empty() && !inputs.iter().any(|x| x == "-")
        && file.as_deref().is_some_and(|p| !special(p)) && format != Format::Json
        && args.dump.is_none() && args.scores.is_none();
    let model_path = can_resume.then(|| find_model(args.model.as_deref()));

    let mut resumed_done = 0usize;
    let mut ckpt: Option<CheckpointWriter> = None;
    let mut out: CountingWriter<Box<dyn Write>> = match &file {
        Some(p) if special(p) => CountingWriter {
            inner: Box::new(std::io::BufWriter::new(
                std::fs::OpenOptions::new().write(true).open(p).unwrap_or_else(|e| fail(&format!("{}: {e}", p.display()))))),
            pos: 0,
        },
        Some(p) if can_resume => {
            let partial = partial_path(p);
            let ckpt_p = ckpt_path(&partial);
            let fp = run_fingerprint(&ids, &seqs, model_path.as_ref().unwrap(), format, &report);
            if let Some(info) = inspect_resume(&partial, &ckpt_p, &fp, seqs.len()) {
                let pf = std::fs::OpenOptions::new().write(true).open(&partial)
                    .unwrap_or_else(|e| fail(&format!("{}: {e}", partial.display())));
                pf.set_len(info.partial_len).unwrap_or_else(|e| fail(&format!("{}: {e}", partial.display())));
                drop(pf);
                let pf = std::fs::OpenOptions::new().append(true).open(&partial)
                    .unwrap_or_else(|e| fail(&format!("{}: {e}", partial.display())));
                let cf = std::fs::OpenOptions::new().write(true).open(&ckpt_p)
                    .unwrap_or_else(|e| fail(&format!("{}: {e}", ckpt_p.display())));
                cf.set_len(info.ckpt_valid_len as u64).unwrap_or_else(|e| fail(&format!("{}: {e}", ckpt_p.display())));
                drop(cf);
                let mut cf = std::io::BufWriter::new(std::fs::OpenOptions::new().append(true).open(&ckpt_p)
                    .unwrap_or_else(|e| fail(&format!("{}: {e}", ckpt_p.display()))));
                if info.ckpt_needs_newline {
                    written(cf.write_all(b"\n"));
                    written(cf.flush());
                }
                PARTIAL_DONE.store(info.done_count, std::sync::atomic::Ordering::SeqCst);
                *PARTIAL.lock().unwrap_or_else(|e| e.into_inner()) = Some(PartialState { partial: partial.clone(), ckpt: Some(ckpt_p) });
                eprintln!("resuming from protein {} of {} (delete {} to start fresh)", info.done_count, seqs.len(), partial.display());
                resumed_done = info.done_count;
                ckpt = Some(CheckpointWriter { writer: cf });
                CountingWriter { inner: Box::new(std::io::BufWriter::new(pf)), pos: info.partial_len }
            } else {
                let pf = std::fs::File::create(&partial).unwrap_or_else(|e| fail(&format!("{}: {e}", p.display())));
                let mut cf = std::io::BufWriter::new(std::fs::File::create(&ckpt_p).unwrap_or_else(|e| fail(&format!("{}: {e}", p.display()))));
                written(writeln!(cf, "{CKPT_PREFIX}{fp}"));
                written(cf.flush());
                PARTIAL_DONE.store(0, std::sync::atomic::Ordering::SeqCst);
                *PARTIAL.lock().unwrap_or_else(|e| e.into_inner()) = Some(PartialState { partial, ckpt: Some(ckpt_p) });
                ckpt = Some(CheckpointWriter { writer: cf });
                CountingWriter { inner: Box::new(std::io::BufWriter::new(pf)), pos: 0 }
            }
        }
        Some(p) => {
            let partial = partial_path(p);
            let f = std::fs::File::create(&partial).unwrap_or_else(|e| fail(&format!("{}: {e}", p.display())));
            PARTIAL_DONE.store(0, std::sync::atomic::Ordering::SeqCst);
            *PARTIAL.lock().unwrap_or_else(|e| e.into_inner()) = Some(PartialState { partial, ckpt: None });
            CountingWriter { inner: Box::new(std::io::BufWriter::new(f)), pos: 0 }
        }
        None => CountingWriter { inner: Box::new(std::io::stdout().lock()), pos: 0 },
    };
    let finish = |out: CountingWriter<Box<dyn Write>>, ckpt: Option<CheckpointWriter>| {
        drop(out);
        drop(ckpt);
        let state = PARTIAL.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let (Some(p), Some(state)) = (&file, state) {
            if let Err(e) = std::fs::rename(&state.partial, p) {
                fail(&format!("{}: {e} (completed output left in {})", p.display(), state.partial.display()));
            }
            if let Some(ckpt_p) = state.ckpt {
                let _ = std::fs::remove_file(ckpt_p);
            }
        }
    };
    if resumed_done == 0 {
        if to_file && !builtin && !json {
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
    if !builtin && !streaming_stdin && seqs.is_empty() {
        eprintln!("no sequences");
        if format == Format::Json {
            written(writeln!(out, "]"));
        }
        written(out.flush());
        finish(out, ckpt);
        exit(0);
    }
    if !builtin && !streaming_stdin && resumed_done == seqs.len() {
        written(out.flush());
        finish(out, ckpt);
        exit(0);
    }
    let path = model_path.unwrap_or_else(|| find_model(args.model.as_deref()));
    let t0 = Instant::now();
    let m = Arc::new(Model::load(&path).unwrap_or_else(|e| fail(&e)));
    let t1 = Instant::now();
    let mut dev = Device::open(&args, &m);
    let budget = if args.batch_tokens > 0 { args.batch_tokens } else { dev.budget() };
    // start-up: reading the weights file, then choosing and preparing the device (kernels, weights to the card)
    let startup_s = t0.elapsed().as_secs_f64();
    let startup = format!("start-up {:.2} s: weights file {:.2} s, device {:.2} s{}", t0.elapsed().as_secs_f64(), (t1 - t0).as_secs_f64(),
                          t1.elapsed().as_secs_f64(), dev.cuda.as_ref().map(|g| &g.startup).or(dev.gpus.as_ref().map(|g| &g.startup)).or(dev.metal.as_ref().map(|g| &g.startup)).map(|s| format!(" ({s})")).unwrap_or_default());
    eprintln!("{} ({}) on {}, {startup}", m.name, path.display(), dev.name);
    if command == "test" {
        let (rows, limit) = self_test(&m, &mut dev);
        rows.iter().for_each(|r| println!("{}", test_line(r, limit)));
        let ok = rows.iter().all(|r| r.ok);
        timer::report();
        drop(dev); // a GPU device reports its own timers when it is closed
        exit(if ok { 0 } else { 1 });
    }
    if command == "abench" {
        // hidden: speed of the attention and layer-norm kernels on this model's shapes
        return fast::abench(&m, dev.kernels.as_ref());
    }
    if command == "bench" {
        // a live line on the terminal (not when the output goes to a file), then the result as rows
        use std::io::IsTerminal;
        let live = std::io::stderr().is_terminal();
        let rows = bench::bench(&m, &mut dev, budget, startup_s, &mut |p| {
            if live {
                eprint!("\r\x1b[2K{:3.0}%  {}", p.fraction * 100.0, p.line);
            }
        });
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

    if let Some(d) = &args.dump {
        std::fs::create_dir_all(d).unwrap_or_else(|e| fail(&format!("{}: {e}", d.display())));
        std::fs::write(d.join("path.txt"), dev.path()).unwrap(); // tools/compare.py takes its tolerances from it
    }

    let ontology = go::Ontology::new(&m).unwrap_or_else(|e| fail(&e));
    let date = gaf.then(gaf_date).unwrap_or_default();
    let mut all: Vec<f32> = Vec::new();
    let start = Instant::now();

    if streaming_stdin {
        let mut raw_stdin = std::io::stdin().lock();
        let mut head = [0u8; 2];
        let mut head_len = 0usize;
        while head_len < 2 {
            let n = std::io::Read::read(&mut raw_stdin, &mut head[head_len..head_len + 1])
                .unwrap_or_else(|e| fail(&format!("-: {e}")));
            if n == 0 {
                break;
            }
            head_len += n;
            if head_len == 1 && head[0] != 0x1f {
                break;
            }
        }
        let boxed_reader: Box<dyn std::io::BufRead> = if head_len == 2 && gzip::is_gzip(&head) {
            let mut compressed = head.to_vec();
            std::io::Read::read_to_end(&mut raw_stdin, &mut compressed)
                .unwrap_or_else(|e| fail(&format!("-: {e}")));
            let plain = gzip::gunzip(&compressed, None).unwrap_or_else(|e| fail(&format!("-: {e}")));
            Box::new(std::io::Cursor::new(plain))
        } else {
            let chained = std::io::Read::chain(std::io::Cursor::new(head[..head_len].to_vec()), raw_stdin);
            Box::new(std::io::BufReader::new(chained))
        };
        let mut reader = seq::StreamReader::new(boxed_reader);
        let (mut emitted, mut done_residues, mut shown) = (0usize, 0usize, Instant::now());
        loop {
            let batch = reader.next_batch(m.window, budget).unwrap_or_else(|e| fail(&format!("-: {e}")));
            let Some(records) = batch else { break };
            let batch_ids: Vec<String> = records.iter().map(|r| r.id.clone()).collect();
            let batch_seqs: Vec<String> = records.into_iter().map(|r| r.seq).collect();
            let base = emitted;
            run(&m, &mut dev, &batch_seqs, budget, args.dump.as_deref(), &mut |local_p, s| {
                let p = base + local_p;
                let len = batch_seqs[local_p].chars().count();
                emit_protein(&m, &ontology, &report, format, to_file, &date, args.dump.as_deref(),
                             args.scores.is_some().then_some(&mut all), &mut out, p, &batch_ids[local_p], len, s);
                emitted += 1;
                done_residues += len;
                if shown.elapsed().as_secs_f64() > 2.0 {
                    let el = start.elapsed().as_secs_f64();
                    eprintln!("{emitted} proteins, {done_residues} residues, {el:.0} s");
                    shown = Instant::now();
                }
            });
        }
        let fmt_names = |v: &[String], count: usize| format!("{}{}", v[..v.len().min(3)].join(", "), if count > 3 { ", ..." } else { "" });
        if emitted == 0 {
            if reader.stats.nucleotide_count > 0 {
                fail("-: DNA or RNA: finch takes protein sequences");
            }
            if reader.stats.empty_count > 0 {
                let n = reader.stats.empty_count;
                let names = fmt_names(&reader.stats.empty_sample, n);
                fail(&format!("-: no protein sequences ({} without amino-acid letters: {names})", if n == 1 { "the one".to_string() } else { format!("all {n}") }));
            }
            eprintln!("no sequences");
            if format == Format::Json {
                written(writeln!(out, "]"));
            }
            written(out.flush());
            finish(out, ckpt);
            exit(0);
        }
        for (n, sample, kind) in [
            (reader.stats.empty_count, &reader.stats.empty_sample, "empty"),
            (reader.stats.nucleotide_count, &reader.stats.nucleotide_sample, "DNA/RNA"),
        ] {
            if n > 0 {
                eprintln!("skipping {n} {kind} sequence{} ({})", if n == 1 { "" } else { "s" }, fmt_names(sample, n));
            }
        }
        if let (n @ 1.., Some(first)) = (reader.stats.odd_count, reader.stats.odd_first.as_deref()) {
            eprintln!("note: {n} sequence{} contain{} characters other than letters (the first: {first}), read as unknown residues",
                      if n == 1 { "" } else { "s" }, if n == 1 { "s" } else { "" });
        }
        let s = start.elapsed().as_secs_f64();
        if let Some(path) = &args.scores {
            npy::write(path, &all, &[emitted, m.terms.len()]).unwrap_or_else(|e| fail(&format!("{}: {e}", path.display())));
        }
        if emitted > 1 {
            eprintln!("{emitted} proteins, {done_residues} residues in {s:.2} s on {}: {:.1} proteins/s, {:.0} residues/s ({startup})",
                      dev.name, emitted as f64 / s, done_residues as f64 / s);
        }
    } else {
        let (total, residues): (usize, usize) = (seqs.len(), seqs.iter().map(|s| s.chars().count()).sum());
        let resumed_residues: usize = seqs[..resumed_done].iter().map(|s| s.chars().count()).sum();
        let (mut done, mut done_residues, mut shown) = (resumed_done, resumed_residues, Instant::now());
        run(&m, &mut dev, &seqs[resumed_done..], budget, args.dump.as_deref(), &mut |local_p, s| {
            let p = resumed_done + local_p;
            let len = seqs[p].chars().count();
            emit_protein(&m, &ontology, &report, format, to_file, &date, args.dump.as_deref(),
                         args.scores.is_some().then_some(&mut all), &mut out, p, &ids[p], len, s);
            if let Some(c) = &mut ckpt {
                c.record(p, out.pos);
            }
            done += 1;
            done_residues += len;
            if total > 1 && (shown.elapsed().as_secs_f64() > 2.0 || done == total) {
                let el = start.elapsed().as_secs_f64();
                let new_residues = done_residues - resumed_residues;
                eprintln!("{done} of {total} proteins, {:.0} s, about {:.0} s left", el, el * (residues - done_residues) as f64 / new_residues.max(1) as f64);
                shown = Instant::now();
            }
        });
        let s = start.elapsed().as_secs_f64();
        if let Some(path) = &args.scores {
            npy::write(path, &all, &[total, m.terms.len()]).unwrap_or_else(|e| fail(&format!("{}: {e}", path.display())));
        }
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
    written(out.flush());
    finish(out, ckpt);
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
    fn format_parse_supports_gaf_and_extensions() {
        assert_eq!(Format::parse("gaf"), Some(Format::Gaf));
        assert_eq!(Format::parse("GAF"), Some(Format::Gaf));
        assert_eq!(Format::parse("tsv"), Some(Format::Tsv));
        assert_eq!(Format::parse("csv"), Some(Format::Csv));
        assert_eq!(Format::parse("json"), Some(Format::Json));
        assert_eq!(Format::parse("jsonl"), Some(Format::Jsonl));
        assert_eq!(Format::parse("unknown"), None);
        let ext = Path::new("out.gaf").extension().and_then(|e| Format::parse(&e.to_string_lossy()));
        assert_eq!(ext, Some(Format::Gaf));
    }

    #[test]
    fn civil_date_conversion_and_gaf_date() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(10957), (2000, 1, 1));
        assert_eq!(civil_from_days(11016), (2000, 2, 29));
        assert_eq!(civil_from_days(11017), (2000, 3, 1));
        assert_eq!(civil_from_days(20000), (2024, 10, 4));
        assert_eq!(civil_from_days(20793), (2026, 12, 6));
        let d = gaf_date();
        assert_eq!(d.len(), 8);
        assert!(d.chars().all(|c| c.is_ascii_digit()));
    }

    #[test]
    fn gaf_header_and_17_columns() {
        let mut buf = Vec::new();
        write_gaf_header(&mut buf).unwrap();
        let header = String::from_utf8(buf).unwrap();
        let lines: Vec<&str> = header.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], "!gaf-version: 2.2");
        assert!(lines[1].starts_with("!generated-by: finch "));

        let line = gaf_row("sp|P12345|TEST_HUMAN", "GO:0003674", "20261206");
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols, [
            "finch",
            "sp|P12345|TEST_HUMAN",
            "sp|P12345|TEST_HUMAN",
            "enables",
            "GO:0003674",
            "finch:predict",
            "IEA",
            "",
            "F",
            "",
            "",
            "protein",
            "",
            "20261206",
            "finch",
            "",
            "",
        ]);

        let sanitized = gaf_row("bad\tid\nwith\rws", "GO:0005515", "20261206");
        let scols: Vec<&str> = sanitized.split('\t').collect();
        assert_eq!(scols.len(), 17);
        assert_eq!(scols[1], "bad id with ws");
        assert_eq!(scols[2], "bad id with ws");
    }

    #[test]
    fn info_json_parses_and_reports_model_fingerprint() {
        let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/tiny/finch-tiny.safetensors");
        let args = parse(&["info".into(), "--json".into(), "--model".into(), tiny.into()]);
        assert!(args.json);
        let out = info_json(&args);
        let j = json::Json::parse(&out).expect("info_json must emit valid JSON");
        assert_eq!(j.get("version").and_then(json::Json::str), Some(env!("CARGO_PKG_VERSION")));
        assert_eq!(j.get("os").and_then(json::Json::str), Some(std::env::consts::OS));
        assert_eq!(j.get("arch").and_then(json::Json::str), Some(std::env::consts::ARCH));
        let cpu = j.get("cpu").expect("cpu object");
        assert!(cpu.get("threads").and_then(json::Json::num).unwrap_or(0.0) >= 1.0);
        assert!(cpu.get("isa").and_then(json::Json::str).is_some());
        assert!(matches!(cpu.get("features"), Some(json::Json::Arr(_))));
        assert!(j.get("cuda").and_then(|c| c.get("cards")).is_some());
        assert!(j.get("cuda").and_then(|c| c.get("cards_used")).is_some());
        assert!(j.get("metal").and_then(|m| m.get("devices")).is_some());
        assert!(j.get("vulkan").and_then(|v| v.get("devices")).is_some());
        let models = j.get("models").expect("models array").arr();
        let m = models.iter().find(|m| m.get("file").and_then(json::Json::str) == Some("finch-tiny.safetensors"))
            .expect("tiny model discovered");
        let fp = m.get("fingerprint").and_then(json::Json::str).expect("fingerprint");
        assert_eq!(fp, weights::fingerprint(Path::new(tiny)).unwrap());
        assert!(m.get("width").and_then(json::Json::num).unwrap_or(0.0) > 0.0);
        assert!(m.get("layers").and_then(json::Json::num).unwrap_or(0.0) > 0.0);
        assert!(m.get("terms").and_then(json::Json::num).unwrap_or(0.0) > 0.0);
    }

    #[test]
    fn fingerprint_changes_on_any_run_setting() {
        let model = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/tiny/finch-tiny.safetensors"));
        let ids = vec!["p0".to_string(), "p1".to_string()];
        let seqs = vec!["MKTAY".to_string(), "MVLSP".to_string()];
        let rep = go::Report { top: usize::MAX, min_score: 0.01, no_parents: false };
        let base = run_fingerprint(&ids, &seqs, model, Format::Tsv, &rep);
        assert_eq!(base.len(), 32);
        assert_eq!(base, run_fingerprint(&ids, &seqs, model, Format::Tsv, &rep));
        // changing any input or option changes the fingerprint
        assert_ne!(base, run_fingerprint(&ids, &["MKTAY".into(), "MVLSQ".into()], model, Format::Tsv, &rep));
        assert_ne!(base, run_fingerprint(&["p0".into(), "p2".into()], &seqs, model, Format::Tsv, &rep));
        assert_ne!(base, run_fingerprint(&ids, &seqs, Path::new("other.safetensors"), Format::Tsv, &rep));
        assert_ne!(base, run_fingerprint(&ids, &seqs, model, Format::Csv, &rep));
        assert_ne!(base, run_fingerprint(&ids, &seqs, model, Format::Tsv, &go::Report { top: 10, ..rep }));
        assert_ne!(base, run_fingerprint(&ids, &seqs, model, Format::Tsv, &go::Report { min_score: 0.5, ..rep }));
        assert_ne!(base, run_fingerprint(&ids, &seqs, model, Format::Tsv, &go::Report { no_parents: true, ..rep }));
    }

    #[test]
    fn inspect_resume_handles_offsets_torn_lines_and_mismatches() {
        let dir = std::env::temp_dir().join(format!("finch-ckpt-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let partial = dir.join("out.tsv.partial");
        let ckpt = ckpt_path(&partial);
        let fp = "0123456789abcdef0123456789abcdef";

        // 1. Exact offset mode truncates uncommitted extra rows and torn ckpt lines
        let header_and_p0 = "protein_id\tgo_id\tgo_name\tscore\traw_score\np0\tGO:1\tx\t0.5\t0.5\n";
        let uncommitted = "p1\tGO:2\ty\t0.4\t0.4\np1\tGO:3";
        std::fs::write(&partial, format!("{header_and_p0}{uncommitted}")).unwrap();
        let valid_ckpt = format!("{CKPT_PREFIX}{fp}\n0 {}\n", header_and_p0.len());
        std::fs::write(&ckpt, format!("{valid_ckpt}1 999")).unwrap(); // torn trailing ckpt line (no \n)
        let info = inspect_resume(&partial, &ckpt, fp, 4).unwrap();
        assert_eq!(info.done_count, 1);
        assert_eq!(info.partial_len, header_and_p0.len() as u64);
        assert_eq!(info.ckpt_valid_len, valid_ckpt.len());
        assert!(!info.ckpt_needs_newline);

        // 2. Bare <protein_index> mode truncates torn trailing line after last \n
        std::fs::write(&partial, format!("{header_and_p0}torn_line_no_nl")).unwrap();
        std::fs::write(&ckpt, format!("{CKPT_PREFIX}{fp}\n0\n")).unwrap();
        let info = inspect_resume(&partial, &ckpt, fp, 4).unwrap();
        assert_eq!(info.done_count, 1);
        assert_eq!(info.partial_len, header_and_p0.len() as u64);

        // 3. Mismatched fingerprint returns None
        assert!(inspect_resume(&partial, &ckpt, "ffffffffffffffffffffffffffffffff", 4).is_none());

        // 4. Non-contiguous index stops at highest contiguous count
        std::fs::write(&ckpt, format!("{CKPT_PREFIX}{fp}\n0\n2\n")).unwrap();
        let info = inspect_resume(&partial, &ckpt, fp, 4).unwrap();
        assert_eq!(info.done_count, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn protein_work_scales_with_length_and_windows() {
        let m = Model::load(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/tiny/finch-tiny.safetensors"))).unwrap();
        assert_eq!(protein_work(&m, 0), 0.0);
        let w1 = protein_work(&m, 1);
        let w100 = protein_work(&m, 100);
        let w500 = protein_work(&m, 500);
        let w1022 = protein_work(&m, 1022);
        let w1500 = protein_work(&m, 1500);
        assert!(w1 > 0.0 && w1 < w100 && w100 < w500 && w500 < w1022 && w1022 < w1500);
        let w1000 = protein_work(&m, 1000);
        assert!(w1500 > 1.5 * w1000, "w1500={w1500}, w1000={w1000}");
    }
}
