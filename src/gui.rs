//! `finch gui`: the graphical interface. A small HTTP/1.1 server on 127.0.0.1 serves one page (gui.html) to the
//! default browser and runs predictions for it through the same code as the command line (`run`, `go::Report`).
//!
//! Endpoints (every request needs the secret token `t` from the address the browser was opened with, and a Host
//! header naming 127.0.0.1 or localhost with this port):
//!   GET  /?t=TOKEN          the page
//!   GET  /info?t=TOKEN      models and devices this computer has: {"models":[{"name":"650M","file":...},...],"gpu":..}
//!   POST /load?t=..&model=650M|3B&device=auto|cpu|gpu[&cards=auto|all|0,2&threads=N]   load a model on a device
//!   POST /predict?t=..&model=..&device=..[&cards=..&threads=..]&specific=on|off&min=X&top=N   body: the FASTA text
//!        (cards and threads: --gpus and --threads; default: as finch gui was started)
//!        answer: newline-delimited JSON, one object per line: {"total","residues","batch","kept","model","device"} first
//!        (batch: residues of the first wave of batches; kept: answered from the last run's scores), then one
//!        {"id","length","terms":[[GO id, name, score {:.3}, score {:.4}, raw score {:.4}],...]} per protein as it
//!        finishes, then {"done":true,"proteins","residues","seconds"}; an {"error"} line if it fails part-way.
//!   POST /tool?t=..&tool=info|test|bench&model=..&device=..[&cards=..&threads=..]   finch info, test, bench
//!        answer: {"tool","title","subtitle"} first, then (bench) {"progress":0..1,"line"} as it goes, then
//!        {"rows":[[label, value],...]}, then {"done":true,"ok","seconds"}; an {"error"} line if it fails part-way.
//!
//! The model and the device live on one worker thread (a CUDA context belongs to the thread that made it), which
//! keeps them between requests and runs one job at a time; connection threads hand it jobs over a channel. With
//! several NVIDIA cards the device has a thread of its own per card (gpus.rs), kept with it between requests.
use crate::json::quote as json_str;
use crate::pool::panic_text;
use crate::{go, protein_work, run_opts, seq, Device, DeviceOpts, Model};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::Arc;
use std::time::{Duration, Instant};

const PAGE: &str = include_str!("gui.html");
/// Largest request body (a FASTA file): 200 MB.
pub const MAX_BODY: usize = 200 << 20;
/// Largest request line and headers.
const MAX_HEAD: usize = 16 << 10;
const MAX_CONNECTIONS: usize = 64;
/// Seconds a client has to send the request line and headers (in all, however it trickles them); the body gets as
/// long plus a second per MB. No read may wait more than READ_SECONDS.
const HEAD_SECONDS: u64 = 30;
const READ_SECONDS: u64 = 30;
/// Bytes of request bodies held at once (being received, waiting for the worker, in the worker): three of the
/// largest. A request over it is refused (503) before its body is read.
const MAX_HELD: usize = 3 * MAX_BODY;
/// Lines of an answer queued for a connection that reads them slowly; beyond that the worker waits for it.
const QUEUED_LINES: usize = 256;

static HELD: AtomicUsize = AtomicUsize::new(0);

/// A claim on MAX_HELD for one request body, given back when the body is dropped (with the job).
struct Held(usize);

impl Held {
    fn claim(bytes: usize) -> Result<Held, Reject> {
        let mut held = HELD.load(Ordering::SeqCst);
        while held + bytes <= MAX_HELD {
            match HELD.compare_exchange(held, held + bytes, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return Ok(Held(bytes)),
                Err(now) => held = now,
            }
        }
        reject(503, "finch is busy receiving or running other large inputs; try again when they are done")
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        HELD.fetch_sub(self.0, Ordering::SeqCst);
    }
}
const MODELS: [&str; 2] = ["650M", "3B"];
const DEVICES: [&str; 3] = ["auto", "cpu", "gpu"];
const TOOLS: [&str; 3] = ["info", "test", "bench"];

/// The device the page asks for: its choice (auto, cpu, gpu), the NVIDIA cards (--gpus) and the CPU threads.
#[derive(Clone, PartialEq, Debug)]
pub struct Spec {
    pub device: String,
    pub cards: String,
    pub threads: usize,
}

/// `finch gui [--port N] [--no-browser] [--model FILE|NAME] [--device D] [--gpus G] [--threads N]`
pub fn main(argv: &[String]) {
    let double_click = argv.is_empty() && cfg!(windows);
    if let Err(e) = serve(argv) {
        eprintln!("finch: {}", crate::plain(&e));
        if double_click {
            // the console window would close at once: keep the message readable
            eprintln!("press Enter to close");
            let _ = std::io::stdin().read_line(&mut String::new());
        }
        std::process::exit(1);
    }
}

/// The weights files the model switch can choose: (650M, 3B).
struct Slots {
    files: [Option<PathBuf>; 2],
    chosen: usize,
}

/// finch*.safetensors next to the program, in the current folder or in the download folder (as `find_model` looks): one per switch position,
/// by name ("650m", "3b"; the smallest if several match). `--model FILE` takes the position its name suggests (650M
/// if it names neither, e.g. a test model); `--model NAME` picks the position.
fn find_slots(want: Option<&str>) -> Result<Slots, String> {
    let mut found: Vec<(u64, PathBuf)> = Vec::new();
    for (sz, p) in crate::weights::discover(None) {
        match crate::weights::check(&p) {
            Ok(()) => found.push((sz, p)),
            Err(why) => eprintln!("finch: {why}"),
        }
    }
    let slot_of = |p: &Path| usize::from(p.file_name().map_or(false, |n| n.to_string_lossy().to_lowercase().contains("3b")));
    let mut files: [Option<PathBuf>; 2] = [None, None];
    for (_, p) in &found {
        let name = p.file_name().unwrap().to_string_lossy().to_lowercase();
        let k = if name.contains("3b") { 1 } else if name.contains("650m") { 0 } else { continue };
        if files[k].is_none() {
            files[k] = Some(p.clone());
        }
    }
    let want = want.map(str::to_string).or_else(|| std::env::var("FINCH_MODEL").ok());
    let mut chosen = if files[0].is_some() || files[1].is_none() { 0 } else { 1 };
    if let Some(w) = want {
        if Path::new(&w).is_file() {
            chosen = slot_of(Path::new(&w));
            files[chosen] = Some(PathBuf::from(&w));
        } else {
            let wl = w.to_lowercase();
            chosen = match MODELS.iter().position(|m| m.to_lowercase() == wl) {
                Some(k) => k,
                None => {
                    let hit = found.iter().find(|(_, p)| p.file_name().unwrap().to_string_lossy().to_lowercase().contains(&wl));
                    let (_, p) = hit.ok_or_else(|| format!("no weights file matches {w}"))?;
                    let k = slot_of(p);
                    files[k] = Some(p.clone());
                    k
                }
            };
        }
    }
    Ok(Slots { files, chosen })
}

/// Whether this computer has a GPU finch can use: an NVIDIA card through CUDA, or a Vulkan device that is not a
/// software renderer.
fn have_gpu() -> bool {
    let metal = !crate::metal::devices().is_empty();
    let cuda = crate::cuda::devices().map_or(false, |(cards, _)| !cards.is_empty());
    metal || cuda || crate::vk::devices().iter().any(|d| !d.contains("(cpu,"))
}

struct Info {
    defaults: Spec, // cards and threads as finch gui was started
    slot: usize,    // the model it was started with
    json: String,   // the answer to /info
    port: u16,
    token: String,
    remotes: Vec<crate::remote::Remote>,
    links: std::sync::Mutex<Vec<RemoteWorker>>, // the remotes the page has used, each with its own thread
    pages: std::sync::Mutex<Pages>,
}

/// The pages open (each says its id with /info and /bye), and when the last one said it was closing (and nothing came
/// since): a tab closed while another stays open leaves the remotes to the other.
#[derive(Default)]
struct Pages {
    open: std::collections::HashSet<String>,
    bye: Option<Instant>,
}

/// After the page says it is closing (/bye), this long without a request ends the remotes' connections and jobs; a
/// page reloaded asks again sooner, and keeps them.
const BYE_GRACE: Duration = Duration::from_secs(10);

/// What `finch gui` and `finch serve` take: the command line's --model, --device, --gpus, --threads, --isa.
struct Setup {
    slots: Slots,
    device: String, // auto, cpu or gpu
    defaults: Spec,
    isa: String, // the instruction set for each device opened (--isa)
    gpu: bool,
}

fn setup(rest: &[String], what: &str) -> Result<Setup, String> {
    let args = crate::parse(rest);
    if let Some(x) = &args.input {
        return Err(format!("{what}: unexpected argument {x}"));
    }
    let device = match args.device.as_str() {
        "auto" | "cpu" => args.device.clone(),
        "gpu" | "cuda" | "metal" | "vulkan" => "gpu".to_string(),
        d => return Err(format!("{what}: --device {d}: auto, cpu or gpu")),
    };
    crate::cpu::Isa::select(&args.isa)?;
    let slots = find_slots(args.model.as_deref())?;
    let gpu = have_gpu();
    let device = if device == "gpu" && !gpu {
        eprintln!("no GPU found; using auto");
        "auto".to_string()
    } else {
        device
    };
    Ok(Setup { slots, defaults: Spec { device: device.clone(), cards: args.gpus.clone(), threads: args.threads }, device,
               isa: args.isa.clone(), gpu })
}

/// The answer to /info (and finch serve's "info"): models, devices, the settings finch was started with.
fn describe(st: &Setup, remotes: &[crate::remote::Remote], device: &str) -> String {
    // the NVIDIA cards, by index (the page offers a switch per card when there are several)
    let cards: Vec<String> = crate::cuda::order().map(|mut list| {
        list.sort_by_key(|c| c.0);
        list.into_iter().map(|(i, name, _)| format!("{{\"index\":{i},\"name\":{}}}", json_str(&name))).collect()
    }).unwrap_or_default();
    let models: Vec<String> = MODELS.iter().zip(&st.slots.files).map(|(name, f)| {
        let file = f.as_ref().map_or("null".to_string(), |p| json_str(&p.file_name().unwrap().to_string_lossy()));
        format!("{{\"name\":\"{name}\",\"file\":{file}}}")
    }).collect();
    let remotes: Vec<String> = remotes.iter().map(|r| json_str(&r.name)).collect();
    let error = if st.slots.files.iter().all(Option::is_none) { ",\"error\":\"no weights file found: run finch download (or put finch-650m.safetensors next to finch)\"" } else { "" };
    format!("{{\"models\":[{}],\"gpu\":{},\"model\":\"{}\",\"device\":{},\"cards\":[{}],\"gpus\":{},\"threads\":{},\"cpus\":{},\"max_bytes\":{MAX_BODY},\"remotes\":[{}],\"version\":\"{}\"{error}}}",
            models.join(","), st.gpu, MODELS[st.slots.chosen], json_str(device), cards.join(","), json_str(&st.defaults.cards), st.defaults.threads,
            std::thread::available_parallelism().map_or(1, |n| n.get()), remotes.join(","), env!("CARGO_PKG_VERSION"))
}

fn serve(argv: &[String]) -> Result<(), String> {
    // our options; the rest (--model, --device, --threads, --isa) as the command line reads them
    let (mut port, mut browser, mut on, mut rest) = (0u16, true, None, Vec::new());
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--port" => port = it.next().and_then(|v| v.parse().ok()).ok_or("--port needs a number")?,
            "--no-browser" => browser = false,
            "--on" => on = Some(it.next().ok_or("--on needs a remote's name (finch remote list)")?.clone()),
            _ => rest.push(a.clone()),
        }
    }
    let st = setup(&rest, "gui")?;
    let remotes = crate::remote::load()?;
    // --on NAME: the page starts on that remote (one of the configured ones: the page offers only those)
    let device = match &on {
        Some(n) if remotes.iter().any(|r| &r.name == n) => format!("on:{n}"),
        Some(n) => return Err(format!("--on {n}: no such remote (finch remote list; finch remote add {n} DESTINATION)")),
        None => st.device.clone(),
    };
    let missing = st.slots.files.iter().all(Option::is_none);
    let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("cannot listen on 127.0.0.1:{port}: {e}"))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let info = Arc::new(Info {
        defaults: st.defaults.clone(),
        slot: st.slots.chosen,
        json: describe(&st, &remotes, &device),
        port,
        token: token()?,
        remotes,
        links: std::sync::Mutex::new(Vec::new()),
        pages: std::sync::Mutex::new(Pages::default()),
    });
    // the page closed: once the grace has passed without a request, the remotes' jobs end
    let watch = info.clone();
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs(1));
        let mut pages = watch.pages.lock().unwrap_or_else(|e| e.into_inner());
        if pages.bye.is_some_and(|t| t.elapsed() >= BYE_GRACE) {
            pages.bye = None;
            drop(pages);
            close_remotes(&watch, None);
        }
    });

    let jobs = start_worker(st.slots.files.clone(), st.isa.clone());
    if on.is_some() {
        // the remote connects when the page asks for its model (the page's /load): a job starts only for a page
    } else if !missing {
        // load the model the page starts with while the browser opens
        let (tx, _rx) = sync_channel(1);
        let _ = jobs.send(Job::Load { slot: st.slots.chosen, spec: st.defaults.clone(), reply: tx });
    } else {
        eprintln!("no weights file found: run finch download (or put finch-650m.safetensors next to the program, or give --model FILE)");
    }

    let url = format!("http://127.0.0.1:{port}/?t={}", info.token);
    println!("finch is running at {url}");
    if browser {
        if open_browser(&url) {
            println!("(opened in your browser; if nothing appeared, open the address above)");
        } else {
            println!("open the address above in a browser");
        }
    }
    println!("finch keeps running until you stop it: Ctrl+C{}", if cfg!(windows) { " or close this window" } else { "" });
    let _ = std::io::stdout().flush();

    let active = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        if active.load(Ordering::SeqCst) >= MAX_CONNECTIONS {
            let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
            let _ = respond(&mut stream, 503, "application/json", &err_json("too many connections"));
            continue;
        }
        active.fetch_add(1, Ordering::SeqCst);
        let (info, jobs, active_c) = (info.clone(), jobs.clone(), active.clone());
        let spawned = std::thread::Builder::new().name("finch-http".into()).spawn(move || {
            let _ = catch_unwind(AssertUnwindSafe(|| connection(stream, &info, &jobs)));
            active_c.fetch_sub(1, Ordering::SeqCst);
        });
        if spawned.is_err() {
            active.fetch_sub(1, Ordering::SeqCst);
        }
    }
    Ok(())
}

/// A random secret for the URL: 16 bytes from the operating system, as hex.
fn token() -> Result<String, String> {
    let mut b = [0u8; 16];
    os_random(&mut b)?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

#[cfg(windows)]
fn os_random(buf: &mut [u8]) -> Result<(), String> {
    // ProcessPrng (bcryptprimitives.dll, Windows 10 and later) is the system's random generator, the one
    // BCryptGenRandom uses; Rust's own library already imports it, so finch.exe needs no other DLL for this
    #[link(name = "bcryptprimitives", kind = "raw-dylib")]
    extern "system" {
        fn ProcessPrng(data: *mut u8, len: usize) -> i32;
    }
    // SAFETY: writes len bytes into buf; documented to always succeed
    if unsafe { ProcessPrng(buf.as_mut_ptr(), buf.len()) } == 0 {
        return Err("no random numbers from the system".into());
    }
    Ok(())
}

#[cfg(not(windows))]
fn os_random(buf: &mut [u8]) -> Result<(), String> {
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(buf)).map_err(|e| format!("/dev/urandom: {e}"))
}

/// Opens the default browser on `url`; false if no program for it could be started.
fn open_browser(url: &str) -> bool {
    let mut cmd;
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd = std::process::Command::new("rundll32");
        cmd.args(["url.dll,FileProtocolHandler", url]).creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    #[cfg(target_os = "macos")]
    {
        cmd = std::process::Command::new("open");
        cmd.arg(url);
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() {
            return false; // no desktop (ssh): xdg-open would try a text browser in the background
        }
        cmd = std::process::Command::new("xdg-open");
        cmd.arg(url);
    }
    cmd.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    match cmd.spawn() {
        Ok(mut child) => {
            // xdg-open returns at once; wait for it in the background (no zombie) and report a failure
            std::thread::spawn(move || {
                if child.wait().map_or(false, |s| !s.success()) {
                    println!("could not open a browser: open the address above");
                }
            });
            true
        }
        Err(_) => false,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// HTTP

/// A refused request: status code and a message for the page.
#[derive(Debug, PartialEq)]
pub struct Reject(pub u16, pub String);

fn reject<T>(status: u16, msg: &str) -> Result<T, Reject> {
    Err(Reject(status, msg.to_string()))
}

#[derive(Debug)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub query: Vec<(String, String)>,
    pub headers: Vec<(String, String)>, // names in lower case
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
    fn headers_named(&self, name: &str) -> usize {
        self.headers.iter().filter(|(k, _)| k == name).count()
    }
    fn param(&self, name: &str) -> Option<&str> {
        self.query.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
    /// The body's length: Content-Length, at most MAX_BODY; 0 without one (GET). No chunked uploads.
    pub fn body_length(&self) -> Result<usize, Reject> {
        if self.header("transfer-encoding").is_some() {
            return reject(411, "send the input with a Content-Length (chunked uploads are not supported)");
        }
        match self.headers_named("content-length") {
            0 => Ok(0),
            1 => {
                let v = self.header("content-length").unwrap();
                if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                    return reject(400, "bad Content-Length");
                }
                match v.parse::<u64>() {
                    Ok(n) if n <= MAX_BODY as u64 => Ok(n as usize),
                    Ok(n) => Err(Reject(413, format!("the input is {:.1} MB; finch takes at most {} MB at a time (split the FASTA file)",
                                                     n as f64 / (1 << 20) as f64, MAX_BODY >> 20))),
                    Err(_) => Err(Reject(413, format!("the input is too large; finch takes at most {} MB at a time", MAX_BODY >> 20))),
                }
            }
            _ => reject(400, "more than one Content-Length"),
        }
    }
}

/// Where the head (request line and headers) ends: the index after the blank line.
pub fn head_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
}

/// Request line and headers (the bytes up to and including the blank line).
pub fn parse_head(head: &[u8]) -> Result<Request, Reject> {
    let text = std::str::from_utf8(head).or_else(|_| reject(400, "the request is not text"))?;
    let mut lines = text.split("\r\n");
    let first = lines.next().unwrap_or("");
    let parts: Vec<&str> = first.split(' ').collect();
    if parts.len() != 3 || parts[0].is_empty() || !parts[0].bytes().all(|b| b.is_ascii_uppercase()) {
        return reject(400, "bad request line");
    }
    if parts[2] != "HTTP/1.1" && parts[2] != "HTTP/1.0" {
        return reject(505, "HTTP/1.1 only");
    }
    let target = parts[1];
    if !target.starts_with('/') {
        return reject(400, "bad request target");
    }
    let (path, q) = target.split_once('?').unwrap_or((target, ""));
    let mut query = Vec::new();
    for pair in q.split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        query.push((unescape(k)?, unescape(v)?));
    }
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue; // the blank line(s) at the end
        }
        let (name, value) = line.split_once(':').ok_or_else(|| Reject(400, "bad header".into()))?;
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)) {
            return reject(400, "bad header name");
        }
        headers.push((name.to_ascii_lowercase(), value.trim_matches(|c| c == ' ' || c == '\t').to_string()));
    }
    Ok(Request { method: parts[0].to_string(), path: unescape(path)?, query, headers })
}

/// %XX and '+' of a query string.
fn unescape(s: &str) -> Result<String, Reject> {
    let b = s.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        match b[i] {
            b'%' => {
                let hex = s.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok()).ok_or_else(|| Reject(400, "bad %-escape".into()))?;
                out.push(hex);
                i += 3;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8(out).or_else(|_| reject(400, "bad %-escape"))
}

/// The Host header must name this server as the browser was sent to it: a page from elsewhere that rebinds its
/// own name to 127.0.0.1 (DNS rebinding) sends its own name.
pub fn host_ok(host: Option<&str>, port: u16) -> bool {
    let Some(h) = host else { return false };
    h == format!("127.0.0.1:{port}")
        || h.eq_ignore_ascii_case(&format!("localhost:{port}"))
        || (port == 80 && (h == "127.0.0.1" || h.eq_ignore_ascii_case("localhost")))
}

/// The token, compared in constant time.
pub fn token_ok(given: Option<&str>, token: &str) -> bool {
    let Some(g) = given else { return false };
    g.len() == token.len() && g.bytes().zip(token.bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0
}

/// Host and token: what every request must have.
pub fn admit(req: &Request, port: u16, token: &str) -> Result<(), Reject> {
    if req.headers_named("host") != 1 || !host_ok(req.header("host"), port) {
        return reject(403, "wrong Host header");
    }
    if !token_ok(req.param("t"), token) {
        return reject(403, "missing or wrong token: open the address finch printed when it started");
    }
    Ok(())
}

fn status_text(code: u16) -> &'static str {
    match code {
        100 => "Continue",
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    }
}

const COMMON: &str = "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n";
/// Nothing on the page loads from anywhere: inline script and style, requests to this server only.
const CSP: &str = "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; \
img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n";

fn respond(s: &mut TcpStream, code: u16, ctype: &str, body: &str) -> std::io::Result<()> {
    let csp = if ctype.starts_with("text/html") { CSP } else { "" };
    let head = format!("HTTP/1.1 {code} {}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\n{COMMON}{csp}\r\n", status_text(code), body.len());
    s.write_all(head.as_bytes())?;
    s.write_all(body.as_bytes())?;
    s.flush()
}

fn err_json(msg: &str) -> String {
    format!("{{\"error\":{}}}", json_str(msg))
}

/// One ancestor entry in a term's lineage: `(go_id, name, prop_score, raw_score)`.
pub type Ancestor<'a> = (&'a str, &'a str, f32, f32);

/// One reported term with its specific -> broader lineage `(chain, extra)`.
pub type TermLineage<'a> = (&'a str, &'a str, f32, f32, Vec<Ancestor<'a>>, Vec<Ancestor<'a>>);

fn ancestor_json(a: &Ancestor<'_>) -> String {
    let f3 = |x: f32| if x.is_finite() { format!("{x:.3}") } else { "0".to_string() };
    format!("[{},{},{},{}]", json_str(a.0), json_str(a.1), f3(a.2), f3(a.3))
}

/// One protein's GUI line: id, header line, length, compute work, terms (GO id, name, score {:.3}, score {:.4},
/// raw score {:.4}, and optional specific -> broader lineage `[chain, extra]`), optional sequence, optional
/// 1-decimal-place per-residue attention focus fold-enrichments (the page's shading), and optional `attention`
/// (finch --attention --on NAME: the weights as the command line writes them, `attention_text`) and `heads`
/// (--attention-heads: the heads' own, `heads_text`).
#[allow(clippy::too_many_arguments)]
pub fn protein_detail_json(
    id: &str,
    header: &str,
    length: usize,
    work: f64,
    work_done: f64,
    terms: &[TermLineage<'_>],
    seq: Option<&str>,
    focus: &[f32],
    attention: Option<&str>,
    heads: Option<&str>,
) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(256 + terms.len() * 128 + seq.map_or(0, str::len) + focus.len() * 6);
    let _ = write!(
        out,
        "{{\"id\":{},\"header\":{},\"length\":{length},\"work\":{work:.6},\"work_done\":{work_done:.6},\"terms\":[",
        json_str(id),
        json_str(header)
    );
    for (i, (go, name, s, r, chain, extra)) in terms.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "[{},{},\"{s:.3}\",\"{s:.4}\",\"{r:.4}\"", json_str(go), json_str(name));
        if !chain.is_empty() || !extra.is_empty() {
            out.push_str(",[");
            for (k, a) in chain.iter().enumerate() {
                if k > 0 {
                    out.push(',');
                }
                out.push_str(&ancestor_json(a));
            }
            out.push_str("],[");
            for (k, a) in extra.iter().enumerate() {
                if k > 0 {
                    out.push(',');
                }
                out.push_str(&ancestor_json(a));
            }
            out.push(']');
        }
        out.push(']');
    }
    out.push(']');
    if let Some(s) = seq {
        let _ = write!(out, ",\"seq\":{}", json_str(s));
    }
    if !focus.is_empty() {
        out.push_str(",\"focus\":[");
        for (i, &v) in focus.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let v = if v.is_finite() && v >= 0.0 { v } else { 0.0 };
            let _ = write!(out, "{v:.1}");
        }
        out.push(']');
    }
    if let Some(a) = attention {
        let _ = write!(out, ",\"attention\":{}", json_str(a));
    }
    if let Some(h) = heads {
        let _ = write!(out, ",\"attention_heads\":{}", json_str(h));
    }
    out.push('}');
    out
}

/// Reads the head (within HEAD_SECONDS in all); returns it and the bytes of the body read with it.
fn read_head(s: &mut TcpStream) -> Result<(Request, Vec<u8>), Reject> {
    let deadline = Instant::now() + Duration::from_secs(HEAD_SECONDS);
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return reject(408, "request timed out");
        }
        let _ = s.set_read_timeout(Some(left.min(Duration::from_secs(READ_SECONDS))));
        let n = match s.read(&mut chunk) {
            Ok(0) => return reject(400, "incomplete request"),
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return reject(408, "request timed out"),
        };
        buf.extend_from_slice(&chunk[..n]);
        if let Some(end) = head_end(&buf) {
            if end > MAX_HEAD {
                return reject(431, "request headers too large");
            }
            let req = parse_head(&buf[..end])?;
            return Ok((req, buf[end..].to_vec()));
        }
        if buf.len() > MAX_HEAD {
            return reject(431, "request headers too large");
        }
    }
}

/// The rest of a body of `length` bytes, `body` holding its start: read as it arrives (memory follows the data, not
/// the Content-Length claimed), within HEAD_SECONDS plus a second per MB.
fn receive(s: &mut TcpStream, mut body: Vec<u8>, length: usize) -> Result<Vec<u8>, Reject> {
    let deadline = Instant::now() + Duration::from_secs(HEAD_SECONDS + (length >> 20) as u64);
    let mut chunk = vec![0u8; 1 << 16];
    body.reserve(length.min(1 << 20).saturating_sub(body.len()));
    while body.len() < length {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return reject(408, "the input did not arrive in time");
        }
        let _ = s.set_read_timeout(Some(left.min(Duration::from_secs(READ_SECONDS))));
        let want = (length - body.len()).min(chunk.len());
        match s.read(&mut chunk[..want]) {
            Ok(0) => return reject(400, "the input did not arrive completely"),
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return reject(408, "the input did not arrive completely (timed out)"),
        }
    }
    Ok(body)
}

fn connection(mut s: TcpStream, info: &Info, jobs: &Sender<Job>) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(READ_SECONDS)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(60)));
    let _ = s.set_nodelay(true);
    if let Err(Reject(code, msg)) = handle(&mut s, info, jobs) {
        let _ = respond(&mut s, code, "application/json", &err_json(&msg));
    }
}

fn handle(s: &mut TcpStream, info: &Info, jobs: &Sender<Job>) -> Result<(), Reject> {
    let (req, body) = read_head(s)?;
    admit(&req, info.port, &info.token)?;
    let length = req.body_length()?;
    // the page is (still or again) open; or it closes, and the remotes' grace starts once no other page is open
    {
        let mut pages = info.pages.lock().unwrap_or_else(|e| e.into_inner());
        let id = req.param("p").filter(|p| !p.is_empty() && p.len() <= 32);
        if req.path == "/bye" {
            if let Some(id) = id {
                pages.open.remove(id);
            }
            if pages.open.is_empty() {
                pages.bye = Some(Instant::now());
            }
        } else {
            if let Some(id) = id.filter(|_| pages.open.len() < 100) {
                pages.open.insert(id.to_string());
            }
            pages.bye = None;
        }
    }
    if req.path == "/bye" {
        return respond(s, 200, "text/plain", "").map_err(|e| Reject(500, e.to_string()));
    }
    if let Some(name) = req.param("on") {
        return remote_request(s, &req, body, length, info, name);
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => {
            let _ = respond(s, 200, "text/html; charset=utf-8", PAGE);
            Ok(())
        }
        ("GET", "/info") => {
            // and the remotes connected now (a page reloaded goes back to the one it was on, without a new job)
            let links = info.links.lock().unwrap_or_else(|e| e.into_inner());
            let on: Vec<String> = links.iter().filter(|w| w.open.load(Ordering::SeqCst)).map(|w| json_str(&w.name)).collect();
            let json = format!("{},\"connected\":[{}]}}", &info.json[..info.json.len() - 1], on.join(","));
            drop(links);
            let _ = respond(s, 200, "application/json", &json);
            Ok(())
        }
        ("POST", "/load") => {
            let (job, rx, _) = make_job(&req, Vec::new(), None, &info.defaults, info.slot)?;
            jobs.send(job).or_else(|_| reject(500, "finch's worker stopped"))?;
            match rx.recv() {
                Ok(Msg::Line(l)) => {
                    let _ = respond(s, 200, "application/json", &l);
                    Ok(())
                }
                Ok(Msg::Fail(code, e)) => Err(Reject(code, e)),
                Err(_) => reject(500, "finch's worker stopped"),
            }
        }
        ("POST", "/predict") => {
            make_job(&req, Vec::new(), None, &info.defaults, info.slot)?; // the settings checked before the body is read
            let (held, body) = take_body(s, &req, body, length)?;
            let (job, rx, cancel) = make_job(&req, body, Some(held), &info.defaults, info.slot)?;
            jobs.send(job).or_else(|_| reject(500, "finch's worker stopped"))?;
            stream(s, &rx, &cancel)
        }
        ("POST", "/tool") => {
            let (job, rx, cancel) = make_job(&req, Vec::new(), None, &info.defaults, info.slot)?;
            jobs.send(job).or_else(|_| reject(500, "finch's worker stopped"))?;
            stream(s, &rx, &cancel)
        }
        (_, "/" | "/info" | "/load" | "/predict" | "/tool") => reject(405, "method not allowed"),
        _ => reject(404, "not found"),
    }
}

/// A request's body (a FASTA file): its claim on MAX_HELD, and its bytes.
fn take_body(s: &mut TcpStream, req: &Request, body: Vec<u8>, length: usize) -> Result<(Held, Vec<u8>), Reject> {
    if body.len() > length {
        return reject(400, "more data than Content-Length says");
    }
    let held = Held::claim(length)?;
    if req.header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) {
        let _ = s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    Ok((held, receive(s, body, length)?))
}

/// The worker's job for /load, /predict or /tool (the page's, or finch serve's): the job, where its lines come, and
/// its STOP. Without a model the default one (`slot`); cards and threads by default as in `defaults`.
fn make_job(req: &Request, body: Vec<u8>, held: Option<Held>, defaults: &Spec, slot: usize) -> Result<(Job, Receiver<Msg>, Arc<AtomicBool>), Reject> {
    let slot = if req.param("model").is_none() { slot } else { choice(req, "model", &MODELS)? };
    let spec = spec(req, defaults)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = sync_channel(QUEUED_LINES);
    let job = match req.path.as_str() {
        "/load" => Job::Load { slot, spec, reply: tx },
        "/predict" => Job::Predict { slot, spec, report: report(req)?, detail: detail(req)?, focus: focus(req)?, attention: attention(req)?, heads: attention_heads(req)?, body, held, reply: tx, cancel: cancel.clone() },
        "/tool" => Job::Tool { tool: choice(req, "tool", &TOOLS)?, slot, spec, reply: tx, cancel: cancel.clone() },
        _ => return reject(404, "not found"),
    };
    Ok((job, rx, cancel))
}

// ---------------------------------------------------------------------------------------------------------------
// Remotes (remote.rs): the page's device "on:NAME" sends its requests to finch serve there

/// A remote the page uses: its thread, which keeps the connection between requests (and with it the remote's job and
/// loaded model) while the page is on this computer or another remote too, until the page closes (/bye) or the
/// remote's idle minutes pass.
struct RemoteWorker {
    name: String,
    jobs: Sender<RemoteJob>,
    gone: Arc<AtomicBool>, // the page left it: the thread ends its connection, also one still being made
    open: Arc<AtomicBool>, // connected now, or connecting for the page's /load
    pending: Arc<AtomicUsize>, // requests sent to its thread and not yet answered
    status: Arc<std::sync::Mutex<String>>, // while it connects: what the remote said last ("waiting for NAME (queued)")
}

/// Counts a remote's request as answered when it goes (before its answer's end reaches the page).
struct Answered(Arc<AtomicUsize>);
impl Drop for Answered {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

struct RemoteJob {
    target: String, // the request as finch serve takes it: /predict?model=..&..
    body: Vec<u8>,
    _held: Option<Held>,
    load: bool, // /load: its answer (a line) is followed by {"done":true}, as the others end
    reply: SyncSender<Msg>,
    cancel: Arc<AtomicBool>,
}

/// Ends the connections to remotes other than `keep`.
fn close_remotes(info: &Info, keep: Option<&str>) {
    let mut links = info.links.lock().unwrap_or_else(|e| e.into_inner());
    links.retain(|w| {
        let k = Some(w.name.as_str()) == keep;
        if !k {
            w.gone.store(true, Ordering::SeqCst);
        }
        k
    });
}

fn remote_request(s: &mut TcpStream, req: &Request, body: Vec<u8>, length: usize, info: &Info, name: &str) -> Result<(), Reject> {
    if req.method != "POST" || !["/load", "/predict", "/tool"].contains(&req.path.as_str()) {
        return reject(404, "not found");
    }
    let r = info.remotes.iter().find(|r| r.name == name).ok_or_else(|| Reject(400, format!("no remote {name} (finch remote list)")))?;
    // the settings checked here as for this computer (finch serve checks them again); without cards and threads,
    // the remote's own (its command's options)
    let mut target = req.path.clone();
    for (i, k) in ["model", "tool", "device", "cards", "threads", "specific", "min", "top", "detail", "focus", "attention", "attention_heads"].iter().filter(|k| req.param(k).is_some()).enumerate() {
        target.push_str(&format!("{}{k}={}", if i == 0 { '?' } else { '&' }, crate::remote::escape(req.param(k).unwrap())));
    }
    if req.param("model").is_some() {
        choice(req, "model", &MODELS)?;
    }
    if req.param("device").is_some() {
        choice(req, "device", &DEVICES)?;
    }
    match req.path.as_str() {
        "/predict" => drop(report(req)?),
        "/tool" => drop(choice(req, "tool", &TOOLS)?),
        _ => {}
    }
    let (held, body) = if req.path == "/predict" {
        let (h, b) = take_body(s, req, body, length)?;
        (Some(h), b)
    } else {
        (None, Vec::new())
    };
    let (tx, rx) = sync_channel(QUEUED_LINES);
    let cancel = Arc::new(AtomicBool::new(false));
    let load = req.path == "/load";
    let sent = {
        let mut links = info.links.lock().unwrap_or_else(|e| e.into_inner());
        if !links.iter().any(|w| w.name == name) {
            let (gone, open, pending) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
            let status = Arc::new(std::sync::Mutex::new(String::new()));
            let jobs = start_remote(r.clone(), gone.clone(), open.clone(), pending.clone(), status.clone());
            links.push(RemoteWorker { name: name.to_string(), jobs, gone, open, pending, status });
        }
        let w = links.iter().find(|w| w.name == name).unwrap();
        // behind another request there (the connection being made, a run stopped that is still ending, a model
        // loading, another tab's run): the page says so rather than a bare "starting"
        if w.pending.fetch_add(1, Ordering::SeqCst) > 0 {
            let status = w.status.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let text = if status.is_empty() { format!("waiting for {name} (an earlier request there is still ending)") } else { status };
            let _ = tx.try_send(Msg::Line(format!("{{\"wait\":{}}}", json_str(&text))));
        }
        let job = RemoteJob { target, body, _held: held, load, reply: tx, cancel: cancel.clone() };
        let sent = w.jobs.send(job).is_ok();
        if !sent {
            w.pending.fetch_sub(1, Ordering::SeqCst);
        }
        sent
    };
    if !sent {
        return reject(500, "finch's remote thread stopped");
    }
    // streamed, /load too: connecting may take long (a job waiting in a queue), and the page shows what the remote says
    stream(s, &rx, &cancel)
}

/// A remote's thread: its jobs, one at a time, over one connection (made for the first, made again after a failure).
fn start_remote(r: crate::remote::Remote, gone: Arc<AtomicBool>, open: Arc<AtomicBool>, pending: Arc<AtomicUsize>,
                said: Arc<std::sync::Mutex<String>>) -> Sender<RemoteJob> {
    use crate::remote::{Link, Reply};
    let (tx, rx) = channel::<RemoteJob>();
    std::thread::spawn(move || {
        let mut link: Option<Link> = None;
        // why the last connection ended, when it was not a failure the page was told of: the next one says it
        // reconnects, and why
        let mut ended: Option<String> = None;
        let mut quiet = Instant::now(); // since the last request ended
        loop {
            // between requests: a connection that ends there (the remote's job reached its time limit, finch serve
            // there was stopped) is seen within seconds, and the next request makes a new one
            let job = match rx.recv_timeout(Duration::from_secs(5)) {
                Ok(j) => j,
                Err(RecvTimeoutError::Timeout) => {
                    if let Some(said) = link.as_mut().and_then(Link::ended) {
                        link = None;
                        open.store(false, Ordering::SeqCst);
                        eprintln!("[{}] the connection ended{}", r.name, if said.is_empty() { String::new() } else { format!(" ({said})") });
                        ended = Some(format!("the connection had ended{}", if said.is_empty() { String::new() } else { format!(": {said}") }));
                    }
                    if link.is_some() && quiet.elapsed() >= Duration::from_secs(r.idle * 60) {
                        link = None;
                        open.store(false, Ordering::SeqCst);
                        eprintln!("[{}] connection closed after {} minute{} without a request", r.name, r.idle, if r.idle == 1 { "" } else { "s" });
                        ended = Some(format!("closed after {} idle minute{}", r.idle, if r.idle == 1 { "" } else { "s" }));
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            };
            let _answered = Answered(pending.clone()); // dropped before `job`, whose end ends the page's answer
            if gone.load(Ordering::SeqCst) {
                let _ = job.reply.send(Msg::Fail(409, format!("{} was closed: choose it again", r.name)));
                continue;
            }
            let stop = || job.cancel.load(Ordering::SeqCst) || gone.load(Ordering::SeqCst);
            // a connection that ended since the last look (just now) is made anew, as one that ended before
            if let Some(said) = link.as_mut().and_then(Link::ended) {
                link = None;
                open.store(false, Ordering::SeqCst);
                ended = Some(format!("the connection had ended{}", if said.is_empty() { String::new() } else { format!(": {said}") }));
            }
            if link.is_none() {
                let reply = job.reply.clone();
                let again = ended.as_ref().map(|why| format!("reconnecting to {} ({why}; a new job there)", r.name));
                let mut status = |text: &str| {
                    let text = match &again {
                        Some(a) if text.starts_with("connecting to ") => a.as_str(),
                        _ => text,
                    };
                    let _ = reply.try_send(Msg::Line(format!("{{\"wait\":{}}}", json_str(text))));
                    *said.lock().unwrap_or_else(|e| e.into_inner()) = text.to_string();
                    eprintln!("{text}");
                };
                // a connection made for the page's /load (the remote chosen) goes on when the page goes away (a reload)
                // and keeps its place in a queue, as switching away does; STOP of a run, the page closed (gone) or
                // the idle minutes end it. Meanwhile it counts as connected: a page reloaded comes back to it.
                let stop_open = || (!job.load && job.cancel.load(Ordering::SeqCst)) || gone.load(Ordering::SeqCst);
                open.store(job.load, Ordering::SeqCst);
                let opened = Link::open(&r, &stop_open, &mut status);
                said.lock().unwrap_or_else(|e| e.into_inner()).clear();
                match opened {
                    Ok(l) => {
                        ended = None;
                        eprintln!("[{}] finch {} is running there", r.name, l.version);
                        link = Some(l);
                        open.store(true, Ordering::SeqCst);
                    }
                    Err(e) => {
                        open.store(false, Ordering::SeqCst);
                        let _ = job.reply.send(Msg::Fail(502, e));
                        continue;
                    }
                }
            }
            let l = link.as_mut().unwrap();
            // what the remote has (its processor's threads, a usable GPU), for the page's CPU threads row
            if l.info.starts_with('{') {
                let _ = job.reply.send(Msg::Line(format!("{{\"remote\":{}}}", l.info)));
            }
            let name = r.name.clone();
            let result = l.request(&job.target, &job.body, &stop, &mut |reply| match reply {
                Reply::Line(x) if x.starts_with("{\"wait\":\"loading ") => job.reply.send(Msg::Line(x.replacen("{\"wait\":\"loading ", &format!("{{\"wait\":\"{name}: loading "), 1))).is_ok(),
                Reply::Line(x) => job.reply.send(Msg::Line(relabel(x, &name))).is_ok(),
                Reply::Fail(code, e) => job.reply.send(Msg::Fail(code, crate::remote::theirs(&e, &name))).is_ok(),
            });
            quiet = Instant::now();
            match result {
                Ok(()) if job.load => drop(job.reply.send(Msg::Line("{\"done\":true}".into()))),
                Ok(()) => {}
                Err(e) => {
                    link = None;
                    open.store(false, Ordering::SeqCst);
                    let _ = job.reply.send(Msg::Fail(502, e));
                }
            }
        }
        open.store(false, Ordering::SeqCst);
        // the page left this remote (or finch ends): the connection ends with `link`
    });
    tx
}

/// A remote's line with the remote's name in what the page shows: "cluster: NVIDIA H100 80GB HBM3 (CUDA)" as the
/// device, "cluster" for info's "this computer". Protein lines pass as they are.
pub fn relabel(line: String, name: &str) -> String {
    if !(line.starts_with("{\"total\"") || line.starts_with("{\"model\"") || line.starts_with("{\"tool\"")) {
        return line;
    }
    let Ok(j) = crate::json::Json::parse(&line) else { return line };
    let s = |k: &str| j.get(k).and_then(|v| v.str()).map(str::to_string);
    if let Some(d) = s("device") {
        return line.replacen(&format!("\"device\":{}", json_str(&d)), &format!("\"device\":{}", json_str(&format!("{name}: {d}"))), 1);
    }
    if let Some(sub) = s("subtitle") {
        let new = if s("tool").as_deref() == Some("info") { name.to_string() } else {
            match sub.split_once(" on ") {
                Some((m, d)) => format!("{m} on {name}: {d}"),
                None => format!("{sub} on {name}"),
            }
        };
        return line.replacen(&format!("\"subtitle\":{}", json_str(&sub)), &format!("\"subtitle\":{}", json_str(&new)), 1);
    }
    line
}

// ---------------------------------------------------------------------------------------------------------------
// finch serve (remote.rs): the worker over the standard input and output

/// One line to the standard output, whole (lines from several threads never mix); a closed output ends finch serve.
fn put_line(line: &str) {
    let mut o = std::io::stdout().lock();
    if o.write_all(line.as_bytes()).and_then(|_| o.write_all(b"\n")).and_then(|_| o.flush()).is_err() {
        std::process::exit(0);
    }
}

/// finch serve's own messages (its standard error, also the device's and the model's) as {"log":TEXT} lines.
#[cfg(unix)]
fn capture_stderr() {
    use std::os::unix::io::FromRawFd;
    extern "C" {
        fn pipe(fds: *mut i32) -> i32;
        fn dup2(old: i32, new: i32) -> i32;
        fn close(fd: i32) -> i32;
    }
    let mut fds = [0i32; 2];
    // SAFETY: plain POSIX calls on descriptors this process owns; the read end is handed to a File once
    unsafe {
        if pipe(fds.as_mut_ptr()) != 0 || dup2(fds[1], 2) < 0 {
            return;
        }
        close(fds[1]);
    }
    let read = unsafe { std::fs::File::from_raw_fd(fds[0]) };
    std::thread::spawn(move || {
        use std::io::BufRead;
        for line in std::io::BufReader::new(read).lines().map_while(Result::ok) {
            put_line(&format!("{{\"log\":{}}}", json_str(&line)));
        }
    });
}
#[cfg(not(unix))]
fn capture_stderr() {}

/// A scheduler may start finch serve on a terminal of its own (PBS's qsub -I, LSF's bsub -Is, srun --pty), which would
/// echo the requests and read them as typed lines (^C, ^D, a line's length limit): it is made to pass bytes as they
/// are, as the connection's own terminal is (remote.rs). Before the first line, so before anything is sent.
fn raw_terminal() {
    use std::io::IsTerminal;
    if std::io::stdin().is_terminal() {
        let ok = std::process::Command::new("stty").args(["raw", "-echo", "-iexten"]).stdin(std::process::Stdio::inherit())
            .status().is_ok_and(|s| s.success());
        if !ok {
            eprintln!("finch serve: its input is a terminal that stty could not set to pass bytes as they are");
        }
    }
}

/// What arrives on finch serve's standard input.
enum Input {
    Request(String, Vec<u8>),
    Stop,
    Bad(String),
    End,
}

const SERVE_HELP: &str = "\
finch serve [--idle MINUTES] [--model ..] [--device ..] [--gpus ..] [--threads ..]
  finch for another computer: requests on the standard input, answers on the standard output (started over ssh by
  finch --on NAME and finch gui; see finch remote --help). Ends when its input ends or after MINUTES (default 60)
  without a request.";

/// `finch serve`.
pub fn serve_main(argv: &[String]) {
    let (mut idle, mut rest) = (60u64, Vec::new());
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--idle" => idle = it.next().and_then(|v| v.parse().ok()).filter(|&m| m > 0).unwrap_or_else(|| crate::fail("--idle: minutes, a whole number from 1")),
            "-h" | "--help" => {
                println!("{SERVE_HELP}");
                return;
            }
            _ => rest.push(a.clone()),
        }
    }
    crate::mapped::read_whole(); // the weights read before the first proteins, and kept in memory
    let st = match setup(&rest, "serve") {
        Ok(st) => st,
        Err(e) => {
            put_line(&format!("finch: {}", crate::plain(&e))); // before the first line: a message for the person
            std::process::exit(1);
        }
    };
    capture_stderr();
    raw_terminal();
    let jobs = start_worker(st.slots.files.clone(), st.isa.clone());
    put_line(&format!("{{\"finch\":\"serve\",\"protocol\":{},\"version\":\"{}\",\"info\":{}}}", crate::remote::PROTOCOL, env!("CARGO_PKG_VERSION"),
                      describe(&st, &[], &st.device)));
    // a blank line every 20 s: if finch at the other end was killed (its ssh left behind, with nobody reading), ssh
    // fails to pass it on and ends, and the hang-up ends finch serve and its job
    std::thread::spawn(|| loop {
        std::thread::sleep(Duration::from_secs(20));
        put_line("");
    });
    let (tx, input) = channel();
    std::thread::spawn(move || {
        let mut rd = std::io::BufReader::new(std::io::stdin().lock());
        let mut line = Vec::new();
        loop {
            line.clear();
            match std::io::BufRead::read_until(&mut rd, b'\n', &mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let text = String::from_utf8_lossy(&line).trim_end_matches(['\r', '\n']).to_string();
            let msg = if text == "stop" {
                Input::Stop
            } else if text.is_empty() {
                continue;
            } else {
                match text.rsplit_once(' ').and_then(|(t, n)| n.parse::<usize>().ok().map(|n| (t.to_string(), n))) {
                    Some((_, n)) if n > MAX_BODY => Input::Bad(format!("the input is over {} MB", MAX_BODY >> 20)),
                    Some((t, n)) => match crate::remote::read_exactly(&mut rd, n) {
                        Ok(body) => Input::Request(t, body),
                        Err(_) => break,
                    },
                    None => Input::Bad(format!("not a request: {}", text.chars().take(60).collect::<String>())),
                }
            };
            let bad = matches!(msg, Input::Bad(_));
            if tx.send(msg).is_err() || bad {
                break; // after a line that is not a request, the rest cannot be read as requests
            }
        }
        let _ = tx.send(Input::End);
    });
    let busy = Arc::new(AtomicUsize::new(0));
    let last = Arc::new(std::sync::Mutex::new(Instant::now()));
    let mut current: Option<Arc<AtomicBool>> = None;
    let end = |e: Option<(u16, &str)>| {
        if let Some((code, msg)) = e {
            put_line(&format!("{{\"error\":{},\"status\":{code}}}", json_str(msg)));
        }
        put_line("{\"end\":true}");
    };
    loop {
        match input.recv_timeout(Duration::from_secs(1)) {
            Ok(Input::Request(target, body)) => {
                // device auto: as finch serve was started (its command's --device, chosen for that computer)
                let job = parse_head(format!("POST {target} HTTP/1.1\r\n\r\n").as_bytes())
                    .map(|mut req| {
                        req.query.retain(|(k, v)| !(k == "device" && v == "auto"));
                        req
                    })
                    .and_then(|req| make_job(&req, body, None, &st.defaults, st.slots.chosen));
                match job {
                    Err(Reject(code, msg)) => end(Some((code, &msg))),
                    Ok((job, rx, cancel)) => {
                        current = Some(cancel);
                        busy.fetch_add(1, Ordering::SeqCst);
                        if jobs.send(job).is_err() {
                            end(Some((500, "finch's worker stopped")));
                            std::process::exit(1);
                        }
                        let (busy, last) = (busy.clone(), last.clone());
                        std::thread::spawn(move || {
                            for msg in rx {
                                match msg {
                                    Msg::Line(l) => put_line(&l),
                                    Msg::Fail(code, e) => put_line(&format!("{{\"error\":{},\"status\":{code}}}", json_str(&e))),
                                }
                            }
                            put_line("{\"end\":true}");
                            *last.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
                            busy.fetch_sub(1, Ordering::SeqCst);
                        });
                    }
                }
            }
            Ok(Input::Stop) => {
                if let Some(c) = &current {
                    c.store(true, Ordering::SeqCst);
                }
            }
            Ok(Input::Bad(e)) => end(Some((400, &e))),
            Ok(Input::End) | Err(RecvTimeoutError::Disconnected) => {
                if let Some(c) = &current {
                    c.store(true, Ordering::SeqCst);
                }
                std::process::exit(0);
            }
            Err(RecvTimeoutError::Timeout) => {
                let quiet = last.lock().unwrap_or_else(|e| e.into_inner()).elapsed();
                if busy.load(Ordering::SeqCst) == 0 && quiet > Duration::from_secs(idle * 60) {
                    eprintln!("finch serve: no request for {idle} minutes; ending");
                    std::thread::sleep(Duration::from_millis(100)); // the message out first
                    std::process::exit(0);
                }
            }
        }
    }
}

/// Sends the worker's lines as they come. An error before the first line becomes an HTTP error; a client that goes
/// away cancels the run.
fn stream(s: &mut TcpStream, rx: &Receiver<Msg>, cancel: &AtomicBool) -> Result<(), Reject> {
    let first = loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(Msg::Line(l)) => break l,
            Ok(Msg::Fail(code, e)) => return Err(Reject(code, e)),
            Err(RecvTimeoutError::Timeout) => {
                if gone(s) {
                    cancel.store(true, Ordering::SeqCst);
                    return Ok(());
                }
            }
            Err(RecvTimeoutError::Disconnected) => return reject(500, "finch's worker stopped"),
        }
    };
    let head = format!("HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson; charset=utf-8\r\n{COMMON}\r\n");
    let send = |s: &mut TcpStream, line: &str| s.write_all(line.as_bytes()).and_then(|_| s.write_all(b"\n")).and_then(|_| s.flush());
    if send(s, &format!("{head}{first}")).is_err() {
        cancel.store(true, Ordering::SeqCst);
        return Ok(());
    }
    loop {
        // between lines (a batch on a processor takes seconds), the page may have gone (STOP): seen within 100 ms
        let msg = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(m) => m,
            Err(RecvTimeoutError::Timeout) => {
                if gone(s) {
                    cancel.store(true, Ordering::SeqCst);
                    break;
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };
        let line = match msg {
            Msg::Line(l) => l,
            Msg::Fail(_, e) => err_json(&e),
        };
        if send(s, &line).is_err() {
            cancel.store(true, Ordering::SeqCst);
            break;
        }
    }
    Ok(())
}

/// Whether the other end closed the connection (the page sends nothing more after its request: a read that ends or
/// resets is a close).
fn gone(s: &TcpStream) -> bool {
    if s.set_nonblocking(true).is_err() {
        return false;
    }
    let closed = match s.peek(&mut [0u8; 1]) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted) => false,
        Err(_) => true,
    };
    let _ = s.set_nonblocking(false);
    closed
}

/// A switch's value (case does not matter): its position in `options`.
fn choice(req: &Request, name: &str, options: &[&str]) -> Result<usize, Reject> {
    let v = req.param(name).unwrap_or("");
    options.iter().position(|o| o.eq_ignore_ascii_case(v)).ok_or_else(|| Reject(400, format!("{name}: {} expected", options.join(" or "))))
}

/// The device the request asks for: device, cards (--gpus: auto, all, a number, or indices such as 0,2) and threads
/// (1 to 4096), each by default as finch gui was started. The cards do not matter to the CPU device.
pub fn spec(req: &Request, defaults: &Spec) -> Result<Spec, Reject> {
    // no device: the default (finch serve: its own --device; the page always says)
    let device = if req.param("device").is_none() && !defaults.device.is_empty() { defaults.device.clone() } else { DEVICES[choice(req, "device", &DEVICES)?].to_string() };
    let explicit_cards = req.param("cards");
    let cards = explicit_cards.map_or(defaults.cards.clone(), |c| c.trim().to_lowercase());
    let valid_list = !cards.is_empty()
        && cards.bytes().all(|b| b.is_ascii_digit() || b == b',')
        && cards.split(',').any(|p| !p.is_empty());
    if !(cards == "auto" || cards == "all" || valid_list) {
        return reject(400, "cards: auto, all, or card numbers (0,2)");
    }
    let threads = match req.param("threads").map(str::trim) {
        None | Some("") => defaults.threads,
        Some(t) => t.parse::<usize>().ok().filter(|n| (1..=4096).contains(n)).map_or_else(|| reject(400, "CPU threads: a whole number from 1"), Ok)?,
    };
    // one card number explicitly sent by the page is that card index (--gpus takes a lone number as a count of cards)
    let cards = if device == "cpu" {
        "auto".to_string()
    } else if explicit_cards.is_some() && cards.bytes().all(|b| b.is_ascii_digit()) && !cards.is_empty() {
        format!("{cards},")
    } else {
        cards
    };
    Ok(Spec { device, cards, threads })
}

/// Whether a prediction's lines carry what the page shows besides the terms: each term's lineage, the sequence, the
/// attention focus (detail=on, the default). finch FASTA --on NAME asks for detail=off: the terms only.
fn detail(req: &Request) -> Result<bool, Reject> {
    match req.param("detail").unwrap_or("on") {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => reject(400, "detail: on or off expected"),
    }
}

/// Whether a prediction with detail computes the attention focus (focus=on, the default; the page's "attention"
/// switch): off leaves the lineage and the sequence, and saves the focus's (small) cost.
fn focus(req: &Request) -> Result<bool, Reject> {
    match req.param("focus").unwrap_or("on") {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => reject(400, "focus: on or off expected"),
    }
}

/// Whether a prediction's lines carry the attention weights as the command line writes them (attention=on: finch
/// FASTA --attention --on NAME, and the page, which saves them; off, the default). With the page's detail they
/// come where the focus does (its switch, its limits).
fn attention(req: &Request) -> Result<bool, Reject> {
    match req.param("attention").unwrap_or("off") {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => reject(400, "attention: on or off expected"),
    }
}

/// Whether the lines that carry the attention weights also carry each pooling head's own (attention_heads=on:
/// finch FASTA --attention-heads --on NAME; off, the default). A parameter of its own: a finch from before it
/// answers without them, and the one that asked says so.
fn attention_heads(req: &Request) -> Result<bool, Reject> {
    match req.param("attention_heads").unwrap_or("off") {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => reject(400, "attention_heads: on or off expected"),
    }
}

/// The report the settings ask for: as `finch FASTA [--no-parents] --min-score MIN --top TOP`.
pub fn report(req: &Request) -> Result<go::Report, Reject> {
    let no_parents = match req.param("specific").unwrap_or("on") {
        "on" => true,
        "off" => false,
        _ => return reject(400, "specific: on or off expected"),
    };
    let min = req.param("min").unwrap_or("").trim();
    let min_score = min.parse::<f32>().ok().filter(|x| (0.0..=1.0).contains(x)).map_or_else(|| reject(400, "min score: a number from 0 to 1, e.g. 0.01"), Ok)?;
    let top = req.param("top").unwrap_or("").trim();
    let top = if top.eq_ignore_ascii_case("all") { Ok(usize::MAX) } else {
        top.parse::<usize>().ok().filter(|&n| n > 0).map_or_else(|| reject(400, "top terms: a whole number, or all"), Ok)
    }?;
    Ok(go::Report { top, min_score, no_parents })
}

// ---------------------------------------------------------------------------------------------------------------
// The worker: the model and the device

enum Job {
    Load { slot: usize, spec: Spec, reply: SyncSender<Msg> },
    Predict { slot: usize, spec: Spec, report: go::Report, detail: bool, focus: bool, attention: bool, heads: bool, body: Vec<u8>, held: Option<Held>, reply: SyncSender<Msg>, cancel: Arc<AtomicBool> },
    Tool { tool: usize, slot: usize, spec: Spec, reply: SyncSender<Msg>, cancel: Arc<AtomicBool> },
}

enum Msg {
    Line(String),
    Fail(u16, String),
}

struct Loaded {
    slot: usize,
    model: Arc<Model>,
    ontology: go::Ontology,
    seconds: f64,                    // loading the weights file took
    device: Option<(Spec, Device, f64)>, // the page's device, the device it opened, and the seconds that took
}

struct Worker {
    files: [Option<PathBuf>; 2],
    isa: String,
    loaded: Option<Loaded>,
    last: Option<Scores>,
}

/// The raw scores of the last run that finished, so that the same input with other report settings (min score, top
/// terms, specific only) is answered from them without the model: the terms are selected again, in milliseconds.
struct Scores {
    key: (u64, usize, String), // the input's hash, the model's switch position, the device's name
    raw: Vec<f32>,             // (proteins, terms)
    focus: Vec<Vec<f32>>,      // per-protein composite attention focus (empty if not computed)
    heads: Vec<Vec<f32>>,      // and with it each protein's pooling heads' own weights
}

/// Limit for streaming raw sequences in the GUI, so giant uploads never bloat browser memory; the per-residue
/// attention focus comes with the sequence. On Metal the focus is made on the processor from the residue states
/// (CUDA and the CPU make it as they pool), so there it keeps a limit of its own.
const MAX_SEQ_RESIDUES: usize = 5_000_000;
const MAX_FOCUS_PROTEINS_METAL: usize = 200;
const MAX_FOCUS_RESIDUES_METAL: usize = 100_000;

/// Raw scores kept at most (1 GB: about 30,000 proteins); a larger run is predicted again.
const MAX_SCORES: usize = 1 << 30;

/// A prediction the page stopped (the connection closed): unwinds out of `run`.
use crate::ops::Stopped as Cancelled;

/// RAII guard for `ops::STOP`, ensuring it is always cleared even on panic unwind.
struct StopGuard;

impl StopGuard {
    fn new(f: Arc<AtomicBool>) -> StopGuard {
        *crate::ops::STOP.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
        StopGuard
    }
}

impl Drop for StopGuard {
    fn drop(&mut self) {
        *crate::ops::STOP.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

fn start_worker(files: [Option<PathBuf>; 2], isa: String) -> Sender<Job> {
    let (tx, rx) = channel::<Job>();
    std::thread::spawn(move || {
        let mut w = Worker { files, isa, loaded: None, last: None }; // made here: a model and a device stay on this thread
        for job in rx {
            // a panic inside a job (a bug, a device failing in a way finch did not foresee) must not end the server
            let reply = match &job {
                Job::Load { reply, .. } | Job::Predict { reply, .. } | Job::Tool { reply, .. } => reply.clone(),
            };
            if let Err(p) = catch_unwind(AssertUnwindSafe(|| w.job(job))) {
                let msg = panic_text(&*p);
                eprintln!("finch: {msg}");
                if let Some(l) = &mut w.loaded {
                    l.device = None; // open it again next time
                }
                let _ = reply.send(Msg::Fail(500, msg));
            }
        }
    });
    tx
}

/// A request body read as the command line reads a FASTA file: (id, header, cleaned sequence) per protein, empty
/// sequences skipped. The id (the header's first word, "query" without headers) goes into the table; the page shows
/// the whole header line as it is in the FASTA.
pub fn read_body(body: &[u8]) -> Result<Vec<(String, String, String)>, String> {
    let raw = crate::gzip::maybe_gunzip(body, Some(MAX_BODY))?;
    let (records, skipped) = seq::proteins(seq::read_records(&seq::decode(&raw))?)?;
    if records.is_empty() && !skipped.empty.is_empty() {
        return Err("no protein sequences (no amino-acid letters)".to_string());
    }
    if records.is_empty() {
        return Err("no sequences".to_string());
    }
    Ok(records.into_iter().map(|r| (r.id, r.header, r.seq)).collect())
}

impl Worker {
    fn job(&mut self, job: Job) {
        match job {
            Job::Load { slot, spec, reply } => {
                let msg = match self.ensure(slot, &spec) {
                    Ok(()) => {
                        let l = self.loaded.as_ref().unwrap();
                        Msg::Line(format!("{{\"model\":{},\"device\":{}}}", json_str(&l.model.name), json_str(&l.device.as_ref().unwrap().1.name)))
                    }
                    Err(e) => Msg::Fail(500, e),
                };
                let _ = reply.send(msg);
            }
            Job::Predict { slot, spec, report, detail, focus, attention, heads, body, held, reply, cancel } => {
                self.predict(slot, &spec, &report, detail, focus, attention, heads, &body, &reply, &cancel);
                drop((body, held)); // the claim on MAX_HELD ends with the body
            }
            Job::Tool { tool, slot, spec, reply, cancel } => {
                self.tool(TOOLS[tool], slot, &spec, &reply, &cancel);
            }
        }
    }

    /// Loads the model of switch position `slot` and opens the device `spec` for it, unless they are what is loaded.
    fn ensure(&mut self, slot: usize, spec: &Spec) -> Result<(), String> {
        if self.loaded.as_ref().map_or(true, |l| l.slot != slot) {
            self.loaded = None; // the old model and its device go first: two models may not fit
            let path = self.files[slot].clone().ok_or_else(|| format!("no {} weights file: finch download {}", MODELS[slot], MODELS[slot].to_lowercase()))?;
            let t = Instant::now();
            let model = Arc::new(Model::load(&path)?);
            let ontology = go::Ontology::new(&model)?;
            let seconds = t.elapsed().as_secs_f64();
            eprintln!("{} ({}) loaded in {seconds:.2} s", model.name, path.display());
            self.loaded = Some(Loaded { slot, model, ontology, seconds, device: None });
        }
        let l = self.loaded.as_mut().unwrap();
        if l.device.as_ref().map_or(true, |(d, _, _)| d != spec) {
            l.device = None;
            let t = Instant::now();
            let dev = open_device(spec, &self.isa, &l.model)?;
            let seconds = t.elapsed().as_secs_f64();
            eprintln!("{} on {} (device {seconds:.2} s)", l.model.name, dev.name);
            l.device = Some((spec.clone(), dev, seconds));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn predict(&mut self, slot: usize, spec: &Spec, report: &go::Report, detail: bool, focus: bool, attention: bool, heads: bool, body: &[u8], reply: &SyncSender<Msg>, cancel: &Arc<AtomicBool>) {
        if cancel.load(Ordering::SeqCst) {
            return;
        }
        let (ids, headers, seqs): (Vec<String>, Vec<String>, Vec<String>) = match read_body(body) {
            Ok(x) => x.into_iter().fold((Vec::new(), Vec::new(), Vec::new()), |mut v, (i, h, s)| {
                v.0.push(i);
                v.1.push(h);
                v.2.push(s);
                v
            }),
            Err(e) => return drop(reply.send(Msg::Fail(400, e))),
        };
        if cancel.load(Ordering::SeqCst) {
            return;
        }
        // a model (or device) to load first: the page says so rather than "starting" (3B on a fresh cluster job: seconds)
        let loading = self.loaded.as_ref().map_or(true, |l| l.slot != slot || l.device.as_ref().map_or(true, |(d, _, _)| d != spec));
        if loading {
            let _ = reply.send(Msg::Line(format!("{{\"wait\":{}}}", json_str(&format!("loading {} ({})", MODELS[slot], spec.device)))));
        }
        if let Err(e) = self.ensure(slot, spec) {
            return drop(reply.send(Msg::Fail(500, e)));
        }
        if cancel.load(Ordering::SeqCst) {
            return;
        }
        let l = self.loaded.as_mut().unwrap();
        let (m, ontology, dev) = (&l.model, &l.ontology, &mut l.device.as_mut().unwrap().1);
        let key = ({
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            body.hash(&mut h);
            h.finish()
        }, slot, dev.name.clone());
        let n = m.terms.len();
        let lengths: Vec<usize> = seqs.iter().map(|s| s.chars().count()).collect();
        let residues: usize = lengths.iter().sum();
        let works: Vec<f64> = lengths.iter().map(|&len| protein_work(m, len)).collect();
        let work_total: f64 = works.iter().sum();
        let want_seq = detail && residues <= MAX_SEQ_RESIDUES;
        // the focus: for the page's shading (within its limits; with attention=on also as the weights, for the
        // page's SAVE as .jsonl), or as the command line's attention weights (asked for outright: no limit)
        let page_focus = want_seq && focus && (dev.path() != "metal" || (seqs.len() <= MAX_FOCUS_PROTEINS_METAL && residues <= MAX_FOCUS_RESIDUES_METAL));
        let attention = attention && (page_focus || !detail);
        let heads = heads && attention;
        let want_focus = page_focus || attention;
        let terms_of = |p: usize, raw: &[f32], focus: &[f32], own: &[f32], work_done: f64| {
            let prop = ontology.propagate(raw);
            let terms: Vec<TermLineage<'_>> = report.select(ontology, &prop, raw).into_iter().map(|j| {
                let (chain_idx, extra_idx) = if detail { ontology.lineage(j, &prop, report.min_score) } else { (Vec::new(), Vec::new()) };
                let map_anc = |idx: Vec<usize>| -> Vec<Ancestor<'_>> {
                    idx.into_iter().map(|a| (m.terms[a].as_str(), m.names[a].as_str(), prop[a], raw[a])).collect()
                };
                (m.terms[j].as_str(), m.names[j].as_str(), prop[j], raw[j], map_anc(chain_idx), map_anc(extra_idx))
            }).collect();
            let seq_opt = want_seq.then_some(seqs[p].as_str());
            let weights = attention.then(|| crate::attention_text(focus));
            let own = heads.then(|| crate::heads_text(own, lengths[p]));
            protein_detail_json(&ids[p], &headers[p], lengths[p], works[p], work_done, &terms, seq_opt, if page_focus { focus } else { &[] }, weights.as_deref(), own.as_deref())
        };
        let budget = dev.budget();
        // kept scores serve again, unless focus is wanted now and they were kept without it
        let kept = self.last.as_ref().is_some_and(|c| c.key == key && (!want_focus || !c.focus.is_empty()));
        let head = format!(
            "{{\"total\":{},\"residues\":{residues},\"work_total\":{work_total:.6},\"kept\":{kept},\"model\":{},\"device\":{}}}",
            seqs.len(), json_str(&m.name), json_str(&dev.name)
        );
        if reply.send(Msg::Line(head)).is_err() {
            return;
        }
        let start = Instant::now();
        let done = |seconds: f64| format!("{{\"done\":true,\"proteins\":{},\"residues\":{residues},\"seconds\":{seconds:.3}}}", seqs.len());
        // the same input on the same model and device as the last run: its scores, selected again
        if let Some(last) = self.last.as_ref().filter(|_| kept) {
            let mut work_done = 0.0f64;
            for p in 0..seqs.len() {
                work_done += works[p];
                let foc = if want_focus { last.focus.get(p).map(Vec::as_slice).unwrap_or(&[]) } else { &[] };
                let own = if heads { last.heads.get(p).map(Vec::as_slice).unwrap_or(&[]) } else { &[] };
                if cancel.load(Ordering::SeqCst) || reply.send(Msg::Line(terms_of(p, &last.raw[p * n..(p + 1) * n], foc, own, work_done))).is_err() {
                    return;
                }
            }
            let _ = reply.send(Msg::Line(done(start.elapsed().as_secs_f64())));
            return;
        }
        self.last = None; // its memory first
        let mut keep: Vec<f32> = if seqs.len() * n * 4 <= MAX_SCORES { vec![0.0; seqs.len() * n] } else { Vec::new() };
        let mut keep_focus: Vec<Vec<f32>> = if !keep.is_empty() && want_focus { vec![Vec::new(); seqs.len()] } else { Vec::new() };
        let mut keep_heads: Vec<Vec<f32>> = keep_focus.clone(); // (kept with the focus: they come with it)
        let work_done = std::cell::Cell::new(0.0f64);
        let _stop = StopGuard::new(cancel.clone());
        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut on_progress = |orig_i: usize, immediate: bool| {
                if cancel.load(Ordering::SeqCst) {
                    resume_unwind(Box::new(Cancelled));
                }
                let done_now = work_done.get() + works[orig_i];
                work_done.set(done_now);
                if !immediate && reply.send(Msg::Line(format!("{{\"work_done\":{done_now:.6}}}"))).is_err() {
                    resume_unwind(Box::new(Cancelled));
                }
            };
            run_opts(m, dev, &seqs, budget, want_focus, Some(&mut on_progress), &mut |p, s| {
                if cancel.load(Ordering::SeqCst) {
                    resume_unwind(Box::new(Cancelled));
                }
                if !keep.is_empty() {
                    keep[p * n..(p + 1) * n].copy_from_slice(&s.raw);
                    if !keep_focus.is_empty() {
                        keep_focus[p] = s.focus.clone();
                        keep_heads[p] = s.heads.clone();
                    }
                }
                if reply.send(Msg::Line(terms_of(p, &s.raw, &s.focus, &s.heads, work_done.get()))).is_err() {
                    resume_unwind(Box::new(Cancelled));
                }
            })
        }));
        let seconds = start.elapsed().as_secs_f64();
        match result {
            Ok(()) => {
                eprintln!("{} proteins, {residues} residues in {seconds:.2} s on {}", seqs.len(), dev.name);
                let _ = reply.send(Msg::Line(done(seconds)));
                if !keep.is_empty() {
                    self.last = Some(Scores { key, raw: keep, focus: keep_focus, heads: keep_heads });
                }
            }
            Err(p) if p.is::<Cancelled>() => eprintln!("run stopped by the page after {seconds:.1} s"),
            Err(p) => {
                let e = panic_text(&*p);
                eprintln!("finch: {e}");
                l.device = None;
                let _ = reply.send(Msg::Fail(500, e));
            }
        }
    }
}

impl Worker {
    /// `finch info`, `test` or `bench` for the page: the same rows as the command line shows, as lines (module doc).
    fn tool(&mut self, tool: &str, slot: usize, spec: &Spec, reply: &SyncSender<Msg>, cancel: &Arc<AtomicBool>) {
        if cancel.load(Ordering::SeqCst) {
            return;
        }
        let start = Instant::now();
        let rows_json = |rows: &[(String, String)]| {
            let r: Vec<String> = rows.iter().map(|(l, v)| format!("[{},{}]", json_str(l), json_str(v))).collect();
            format!("{{\"rows\":[{}]}}", r.join(","))
        };
        let head = |title: &str, subtitle: &str| format!("{{\"tool\":{},\"title\":{},\"subtitle\":{}}}", json_str(tool), json_str(title), json_str(subtitle));
        let done = |ok: bool, start: Instant| format!("{{\"done\":true,\"ok\":{ok},\"seconds\":{:.3}}}", start.elapsed().as_secs_f64());
        if tool == "info" {
            let rows = match crate::info_rows(&spec.cards, spec.threads) {
                Ok(rows) => rows,
                Err(e) => return drop(reply.send(Msg::Fail(500, reword_gpus_err(e)))),
            };
            for line in [head("info", "this computer"), rows_json(&rows), done(true, start)] {
                if reply.send(Msg::Line(line)).is_err() {
                    return;
                }
            }
            return;
        }
        if let Err(e) = self.ensure(slot, spec) {
            return drop(reply.send(Msg::Fail(500, e)));
        }
        if cancel.load(Ordering::SeqCst) {
            return;
        }
        let l = self.loaded.as_mut().unwrap();
        let (seconds, (_, dev, opened)) = (l.seconds, l.device.as_mut().unwrap());
        let (m, startup) = (&l.model, seconds + *opened);
        let title = if tool == "test" { "test" } else { "benchmark" };
        // the model by its slot's name (650M, 3B), or by its own when another file is in that slot (--model FILE)
        let label = if m.name.to_lowercase().contains(&MODELS[slot].to_lowercase()) { MODELS[slot].to_string() } else { m.name.clone() };
        if reply.send(Msg::Line(head(title, &format!("{label} on {}", dev.name)))).is_err() {
            return;
        }
        let _stop = StopGuard::new(cancel.clone());
        let result = catch_unwind(AssertUnwindSafe(|| -> Result<(Vec<(String, String)>, bool), String> {
            if tool == "test" {
                let (rows, limit) = crate::self_test(m, dev);
                let ok = rows.iter().all(|r| r.ok);
                let label = |r: &crate::TestRow| if rows.len() == 1 { "result".to_string() } else {
                    r.name.rsplit_once("[card ").map_or(r.name.clone(), |(_, n)| format!("card {}", n.trim_end_matches(']')))
                };
                Ok((rows.iter().map(|r| (label(r), crate::test_value(r, limit))).collect::<Vec<_>>(), ok))
            } else {
                let budget = dev.budget();
                let rows = crate::bench::bench(m, dev, budget, startup, &mut |p| {
                    let line = format!("{{\"progress\":{:.4},\"next\":{:.4},\"eta\":{:.3},\"line\":{}}}", p.fraction, p.next, p.eta, json_str(&p.line));
                    if cancel.load(Ordering::SeqCst) || reply.send(Msg::Line(line)).is_err() {
                        resume_unwind(Box::new(Cancelled));
                    }
                })?;
                Ok((rows, true))
            }
        }));
        match result {
            Ok(Ok((rows, ok))) => {
                eprintln!("{title} on {}: {:.1} s", dev.name, start.elapsed().as_secs_f64());
                let _ = reply.send(Msg::Line(rows_json(&rows)));
                let _ = reply.send(Msg::Line(done(ok, start)));
            }
            Ok(Err(e)) => {
                eprintln!("finch: {e}");
                l.device = None;
                let _ = reply.send(Msg::Fail(500, e));
            }
            Err(p) if p.is::<Cancelled>() => eprintln!("{title} stopped by the page after {:.1} s", start.elapsed().as_secs_f64()),
            Err(p) => {
                let e = panic_text(&*p);
                eprintln!("finch: {e}");
                l.device = None;
                let _ = reply.send(Msg::Fail(500, e));
            }
        }
    }
}

fn reword_gpus_err(e: String) -> String {
    match e.strip_prefix("--gpus ").and_then(|r| r.split_once(": ")) {
        Some((_, why)) => format!("cards: {}", why.replace("finch info lists", "finch info (advanced: run info) lists")),
        None => e,
    }
}

/// The page's device choice, opened directly through `Device::try_open`.
fn open_device(spec: &Spec, isa: &str, m: &Arc<Model>) -> Result<Device, String> {
    let opts = DeviceOpts { device: spec.device.clone(), gpus: spec.cards.clone(), threads: spec.threads, isa: isa.to_string() };
    Device::try_open(&opts, m).map_err(reword_gpus_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(text: &str) -> Request {
        parse_head(text.as_bytes()).unwrap()
    }

    #[test]
    fn parses_and_bounds_http_requests() {
        let r = req("POST /predict?t=ab%20c&model=650M&min=0.01&x HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Length:  12 \r\nX-A: b:c\r\n\r\n");
        assert_eq!((r.method.as_str(), r.path.as_str()), ("POST", "/predict"));
        assert_eq!((r.param("t"), r.param("model"), r.param("x"), r.param("nope")), (Some("ab c"), Some("650M"), Some(""), None));
        assert_eq!((r.header("host"), r.header("x-a")), (Some("127.0.0.1:8080"), Some("b:c")));
        assert_eq!(r.body_length(), Ok(12));
        assert_eq!(req("GET / HTTP/1.0\r\n\r\n").body_length(), Ok(0));
        let bad = |t: &str| parse_head(t.as_bytes()).unwrap_err().0;
        for (raw, code) in [
            ("GET /\r\n\r\n", 400), ("GET  / HTTP/1.1\r\n\r\n", 400), ("get / HTTP/1.1\r\n\r\n", 400),
            ("GET / HTTP/2\r\n\r\n", 505), ("GET http://x/ HTTP/1.1\r\n\r\n", 400),
            ("GET / HTTP/1.1\r\nno colon\r\n\r\n", 400), ("GET / HTTP/1.1\r\n folded: x\r\n\r\n", 400),
            ("GET /?t=%zz HTTP/1.1\r\n\r\n", 400), ("GET /?t=%f0 HTTP/1.1\r\n\r\n", 400),
        ] {
            assert_eq!(bad(raw), code, "{raw}");
        }
        assert_eq!(parse_head(b"GET / HTTP/1.1\r\nA: \xff\r\n\r\n").unwrap_err().0, 400);
        assert_eq!(head_end(b"GET / HTTP/1.1\r\nHost: x\r\n\r\nBODY"), Some(27));
        assert_eq!(head_end(b"GET / HTTP/1.1\r\nHost: x\r\n"), None);

        // Content-Length bounds & smuggling checks
        let len = |v: &str| req(&format!("POST / HTTP/1.1\r\nContent-Length: {v}\r\n\r\n")).body_length();
        assert_eq!(len("0"), Ok(0));
        assert_eq!(len(&MAX_BODY.to_string()), Ok(MAX_BODY));
        assert_eq!(len(&(MAX_BODY + 1).to_string()).unwrap_err().0, 413);
        assert_eq!(len("99999999999999999999999").unwrap_err().0, 413);
        for v in ["-1", "1e3", ""] {
            assert_eq!(len(v).unwrap_err().0, 400, "{v}");
        }
        assert_eq!(req("POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\n").body_length().unwrap_err().0, 400);
        assert_eq!(req("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n").body_length().unwrap_err().0, 411);
    }

    #[test]
    fn checks_host_and_token() {
        let tok = "0123456789abcdef0123456789abcdef";
        for (h, p) in [("127.0.0.1:5000", 5000), ("localhost:5000", 5000), ("LocalHost:5000", 5000), ("127.0.0.1", 80), ("localhost", 80), ("127.0.0.1:80", 80)] {
            assert!(host_ok(Some(h), p), "{h}:{p}");
        }
        for h in ["127.0.0.1", "127.0.0.1:5001", "evil.example:5000", "localhost.evil.example:5000", "127.0.0.1:5000.evil", "[::1]:5000", ""] {
            assert!(!host_ok(Some(h), 5000), "{h}");
        }
        assert!(!host_ok(None, 5000));
        assert!(token_ok(Some(tok), tok));
        for bad in [Some(&tok[1..]), Some("0123456789abcdef0123456789abcdeF"), Some(""), None] {
            assert!(!token_ok(bad, tok));
        }
        assert_eq!(admit(&req(&format!("GET /?t={tok} HTTP/1.1\r\nHost: 127.0.0.1:5000\r\n\r\n")), 5000, tok), Ok(()));
        for raw in [
            format!("GET /?t={tok} HTTP/1.1\r\nHost: evil.example:5000\r\n\r\n"),
            format!("GET /?t={tok} HTTP/1.1\r\n\r\n"),
            format!("GET /?t={tok} HTTP/1.1\r\nHost: 127.0.0.1:5000\r\nHost: evil.example\r\n\r\n"),
            "GET /?t=wrong HTTP/1.1\r\nHost: 127.0.0.1:5000\r\n\r\n".into(),
            "GET / HTTP/1.1\r\nHost: 127.0.0.1:5000\r\n\r\n".into(),
        ] {
            assert_eq!(admit(&req(&raw), 5000, tok).unwrap_err().0, 403);
        }
        let t1 = token().unwrap();
        assert_eq!(t1.len(), 32);
        assert!(t1.bytes().all(|b| b.is_ascii_hexdigit()) && t1 != token().unwrap());
    }

    #[test]
    fn parses_query_params_body_and_json_escapes() {
        // Device & card spec parsing
        let d = Spec { device: String::new(), cards: "auto".into(), threads: 16 };
        let sp = |q: &str| spec(&req(&format!("POST /predict?{q} HTTP/1.1\r\n\r\n")), &d);
        assert_eq!(sp("device=gpu").unwrap(), Spec { device: "gpu".into(), cards: "auto".into(), threads: 16 });
        assert_eq!(sp("device=gpu&cards=0,2&threads=4").unwrap(), Spec { device: "gpu".into(), cards: "0,2".into(), threads: 4 });
        assert_eq!(sp("device=gpu&cards=1").unwrap().cards, "1,"); // card 1, not one card
        assert_eq!(sp("device=AUTO&cards=All").unwrap().cards, "all");
        assert_eq!(sp("device=cpu&cards=0,2").unwrap().cards, "auto");
        assert_eq!(sp("device=gpu&threads=").unwrap().threads, 16);
        for q in ["device=gpu&cards=two", "device=gpu&cards=", "device=gpu&cards=,,,", "device=gpu&threads=0", "device=gpu&threads=-1", "device=gpu&threads=99999", "device=tpu"] {
            assert_eq!(sp(q).unwrap_err().0, 400, "{q}");
        }
        let d2 = Spec { device: String::new(), cards: "2".into(), threads: 16 };
        assert_eq!(spec(&req("POST /predict?device=gpu HTTP/1.1\r\n\r\n"), &d2).unwrap().cards, "2");

        // Report settings & body parsing
        let r = |q: &str| report(&req(&format!("POST /predict?{q} HTTP/1.1\r\n\r\n")));
        let x = r("specific=on&min=0.01&top=20").unwrap();
        assert_eq!((x.top, x.min_score, x.no_parents), (20, 0.01, true));
        let x = r("specific=off&min=0.5&top=3").unwrap();
        assert_eq!((x.top, x.min_score, x.no_parents), (3, 0.5, false));
        for q in ["specific=on&min=abc&top=20", "specific=on&min=0.1&top=-1", "specific=maybe&min=0.1&top=1"] {
            assert_eq!(r(q).err().unwrap().0, 400, "{q}");
        }
        let own = |v: &[(&str, &str, &str)]| v.iter().map(|(a, b, c)| (a.to_string(), b.to_string(), c.to_string())).collect::<Vec<_>>();
        assert_eq!(read_body(b">a desc \"x\"\tz\nmk ta*\n >empty\n\n>b\r\nGG\n").unwrap(), own(&[("a", "a desc \"x\"\tz", "MKTA"), ("b", "b", "GG")]));
        assert_eq!(read_body(b"mkta").unwrap(), own(&[("query", "query", "MKTA")]));
        assert_eq!(read_body(b">\nGG").unwrap(), own(&[("seq0", "", "GG")]));
        assert!(read_body(b"  \n").is_err() && read_body(b"MK\n>a\nGG").is_err() && read_body(b"\x1f\x8b\x08\x00\x00").is_err());

        // Control-character & JS line-separator JSON escaping
        assert_eq!(json_str("a\"b\\c"), "\"a\\\"b\\\\c\"");
        assert_eq!(json_str("t\tn\nr\r\u{1}\u{1f}\u{7f}"), "\"t\\tn\\nr\\r\\u0001\\u001f\\u007f\"");
        assert_eq!(json_str("é\u{2028}"), "\"é\\u2028\"");
    }
}
