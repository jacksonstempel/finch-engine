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
use crate::{go, protein_work, run_opts, seq, Device, Model};
use std::any::Any;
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

/// Set while the GUI runs: `fail` then unwinds with its message instead of ending the process.
pub static ACTIVE: AtomicBool = AtomicBool::new(false);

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
    let dirs = crate::download::model_dirs();
    let mut found: Vec<(u64, PathBuf)> = Vec::new();
    for d in &dirs {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().to_lowercase();
            if name.starts_with("finch") && name.ends_with(".safetensors") {
                match crate::weights::check(&e.path()) {
                    Ok(()) => found.push((std::fs::metadata(e.path()).map_or(0, |m| m.len()), e.path())),
                    Err(why) => eprintln!("finch: {why}"),
                }
            }
        }
    }
    found.sort();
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
    json: String,   // the answer to /info
    port: u16,
    token: String,
}

fn serve(argv: &[String]) -> Result<(), String> {
    // our options; the rest (--model, --device, --threads, --isa) as the command line reads them
    let (mut port, mut browser, mut rest) = (0u16, true, Vec::new());
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--port" => port = it.next().and_then(|v| v.parse().ok()).ok_or("--port needs a number")?,
            "--no-browser" => browser = false,
            _ => rest.push(a.clone()),
        }
    }
    let args = crate::parse(&rest);
    if let Some(x) = &args.input {
        return Err(format!("gui: unexpected argument {x}"));
    }
    let device = match args.device.as_str() {
        "auto" | "cpu" => args.device.clone(),
        "gpu" | "cuda" | "metal" | "vulkan" => "gpu".to_string(),
        d => return Err(format!("gui: --device {d}: the page offers auto, cpu and gpu")),
    };
    crate::cpu::Isa::select(&args.isa)?;
    // options passed on to each device opened (the instruction set); cards and threads come with each request, by
    // default as finch gui was started
    let base = vec!["--isa".to_string(), args.isa.clone()];
    let defaults = Spec { device: String::new(), cards: args.gpus.clone(), threads: args.threads };
    let slots = find_slots(args.model.as_deref())?;
    let gpu = have_gpu();
    let device = if device == "gpu" && !gpu {
        eprintln!("no GPU found; using auto");
        "auto".to_string()
    } else {
        device
    };
    let missing = slots.files.iter().all(Option::is_none);
    // the NVIDIA cards, by index (the page offers a switch per card when there are several)
    let cards: Vec<String> = crate::cuda::order().map(|mut list| {
        list.sort_by_key(|c| c.0);
        list.into_iter().map(|(i, name, _)| format!("{{\"index\":{i},\"name\":{}}}", json_str(&name))).collect()
    }).unwrap_or_default();
    let models: Vec<String> = MODELS.iter().zip(&slots.files).map(|(name, f)| {
        let file = f.as_ref().map_or("null".to_string(), |p| json_str(&p.file_name().unwrap().to_string_lossy()));
        format!("{{\"name\":\"{name}\",\"file\":{file}}}")
    }).collect();
    let error = if missing { ",\"error\":\"no weights file found: run finch download (or put finch-650m.safetensors next to finch)\"" } else { "" };
    let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("cannot listen on 127.0.0.1:{port}: {e}"))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let info = Arc::new(Info {
        defaults: defaults.clone(),
        json: format!("{{\"models\":[{}],\"gpu\":{gpu},\"model\":\"{}\",\"device\":\"{device}\",\"cards\":[{}],\"gpus\":{},\"threads\":{},\"cpus\":{},\"max_bytes\":{MAX_BODY},\"version\":\"{}\"{error}}}",
                      models.join(","), MODELS[slots.chosen], cards.join(","), json_str(&args.gpus), args.threads,
                      std::thread::available_parallelism().map_or(1, |n| n.get()), env!("CARGO_PKG_VERSION")),
        port,
        token: token()?,
    });

    ACTIVE.store(true, Ordering::SeqCst);
    let jobs = start_worker(slots.files.clone(), base);
    if !missing {
        // load the model the page starts with while the browser opens
        let (tx, _rx) = sync_channel(1);
        let _ = jobs.send(Job::Load { slot: slots.chosen, spec: Spec { device, ..defaults.clone() }, reply: tx });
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

/// A JSON string: quotes, backslashes and control characters escaped.
pub fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\u{7f}' || c == '\u{2028}' || c == '\u{2029}' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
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
/// raw score {:.4}, and optional specific -> broader lineage `[chain, extra]`), optional sequence, and optional
/// 1-decimal-place per-residue attention focus fold-enrichments.
pub fn protein_detail_json(
    id: &str,
    header: &str,
    length: usize,
    work: f64,
    work_done: f64,
    terms: &[TermLineage<'_>],
    seq: Option<&str>,
    focus: &[f32],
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
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => {
            let _ = respond(s, 200, "text/html; charset=utf-8", PAGE);
            Ok(())
        }
        ("GET", "/info") => {
            let _ = respond(s, 200, "application/json", &info.json);
            Ok(())
        }
        ("POST", "/load") => {
            let (slot, spec) = (choice(&req, "model", &MODELS)?, spec(&req, &info.defaults)?);
            let (tx, rx) = sync_channel(1);
            jobs.send(Job::Load { slot, spec, reply: tx }).or_else(|_| reject(500, "finch's worker stopped"))?;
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
            let (slot, spec) = (choice(&req, "model", &MODELS)?, spec(&req, &info.defaults)?);
            let report = report(&req)?;
            if body.len() > length {
                return reject(400, "more data than Content-Length says");
            }
            let held = Held::claim(length)?;
            if req.header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) {
                let _ = s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
            }
            let body = receive(s, body, length)?;
            let (tx, rx) = sync_channel(QUEUED_LINES);
            let cancel = Arc::new(AtomicBool::new(false));
            jobs.send(Job::Predict { slot, spec, report, body, held, reply: tx, cancel: cancel.clone() })
                .or_else(|_| reject(500, "finch's worker stopped"))?;
            stream(s, &rx, &cancel)
        }
        ("POST", "/tool") => {
            let (tool, slot, spec) = (choice(&req, "tool", &TOOLS)?, choice(&req, "model", &MODELS)?, spec(&req, &info.defaults)?);
            let (tx, rx) = sync_channel(QUEUED_LINES);
            let cancel = Arc::new(AtomicBool::new(false));
            jobs.send(Job::Tool { tool, slot, spec, reply: tx, cancel: cancel.clone() }).or_else(|_| reject(500, "finch's worker stopped"))?;
            stream(s, &rx, &cancel)
        }
        (_, "/" | "/info" | "/load" | "/predict" | "/tool") => reject(405, "method not allowed"),
        _ => reject(404, "not found"),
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
    let device = DEVICES[choice(req, "device", &DEVICES)?].to_string();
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
    Predict { slot: usize, spec: Spec, report: go::Report, body: Vec<u8>, held: Held, reply: SyncSender<Msg>, cancel: Arc<AtomicBool> },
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
    base: Vec<String>, // --isa for the devices
    loaded: Option<Loaded>,
    last: Option<Scores>,
}

/// The raw scores of the last run that finished, so that the same input with other report settings (min score, top
/// terms, specific only) is answered from them without the model: the terms are selected again, in milliseconds.
struct Scores {
    key: (u64, usize, String), // the input's hash, the model's switch position, the device's name
    raw: Vec<f32>,             // (proteins, terms)
    focus: Vec<Vec<f32>>,      // per-protein composite attention focus (empty if not computed)
}

/// Limits for computing/streaming per-residue attention focus and raw sequences in the GUI, so giant uploads
/// never bloat browser memory.
const MAX_FOCUS_PROTEINS: usize = 200;
const MAX_FOCUS_RESIDUES: usize = 100_000;
const MAX_SEQ_RESIDUES: usize = 5_000_000;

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

fn start_worker(files: [Option<PathBuf>; 2], base: Vec<String>) -> Sender<Job> {
    let (tx, rx) = channel::<Job>();
    std::thread::spawn(move || {
        let mut w = Worker { files, base, loaded: None, last: None }; // made here: a model and a device stay on this thread
        for job in rx {
            // a panic inside a job (a bug, a device failing in a way finch did not foresee) must not end the server
            let reply = match &job {
                Job::Load { reply, .. } | Job::Predict { reply, .. } | Job::Tool { reply, .. } => reply.clone(),
            };
            if let Err(p) = catch_unwind(AssertUnwindSafe(|| w.job(job))) {
                eprintln!("finch: {}", panic_text(&p));
                if let Some(l) = &mut w.loaded {
                    l.device = None; // open it again next time
                }
                let _ = reply.send(Msg::Fail(500, panic_text(&p)));
            }
        }
    });
    tx
}

fn panic_text(p: &Box<dyn Any + Send>) -> String {
    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "internal error".into())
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
            Job::Predict { slot, spec, report, body, held, reply, cancel } => {
                self.predict(slot, &spec, &report, &body, &reply, &cancel);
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
            let dev = open_device(spec, &self.base, &l.model)?;
            let seconds = t.elapsed().as_secs_f64();
            eprintln!("{} on {} (device {seconds:.2} s)", l.model.name, dev.name);
            l.device = Some((spec.clone(), dev, seconds));
        }
        Ok(())
    }

    fn predict(&mut self, slot: usize, spec: &Spec, report: &go::Report, body: &[u8], reply: &SyncSender<Msg>, cancel: &Arc<AtomicBool>) {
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
        let want_focus = seqs.len() <= MAX_FOCUS_PROTEINS && residues <= MAX_FOCUS_RESIDUES;
        let want_seq = residues <= MAX_SEQ_RESIDUES;
        let terms_of = |p: usize, raw: &[f32], focus: &[f32], work_done: f64| {
            let prop = ontology.propagate(raw);
            let terms: Vec<TermLineage<'_>> = report.select(ontology, &prop, raw).into_iter().map(|j| {
                let (chain_idx, extra_idx) = ontology.lineage(j, &prop, report.min_score);
                let map_anc = |idx: Vec<usize>| -> Vec<Ancestor<'_>> {
                    idx.into_iter().map(|a| (m.terms[a].as_str(), m.names[a].as_str(), prop[a], raw[a])).collect()
                };
                (m.terms[j].as_str(), m.names[j].as_str(), prop[j], raw[j], map_anc(chain_idx), map_anc(extra_idx))
            }).collect();
            let seq_opt = want_seq.then_some(seqs[p].as_str());
            protein_detail_json(&ids[p], &headers[p], lengths[p], works[p], work_done, &terms, seq_opt, focus)
        };
        let budget = dev.budget();
        let kept = self.last.as_ref().is_some_and(|c| c.key == key);
        // batch: kept for backwards compatibility; work_total drives the exact work-based progress bar
        let wave = budget * dev.gpus.as_ref().map_or(1, |g| g.pool.alive().max(1));
        let head = format!(
            "{{\"total\":{},\"residues\":{residues},\"work_total\":{work_total:.6},\"batch\":{wave},\"kept\":{kept},\"model\":{},\"device\":{}}}",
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
                let foc = last.focus.get(p).map(Vec::as_slice).unwrap_or(&[]);
                if cancel.load(Ordering::SeqCst) || reply.send(Msg::Line(terms_of(p, &last.raw[p * n..(p + 1) * n], foc, work_done))).is_err() {
                    return;
                }
            }
            let _ = reply.send(Msg::Line(done(start.elapsed().as_secs_f64())));
            return;
        }
        self.last = None; // its memory first
        let mut keep: Vec<f32> = if seqs.len() * n * 4 <= MAX_SCORES { vec![0.0; seqs.len() * n] } else { Vec::new() };
        let mut keep_focus: Vec<Vec<f32>> = if !keep.is_empty() && want_focus { vec![Vec::new(); seqs.len()] } else { Vec::new() };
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
            run_opts(m, dev, &seqs, budget, None, want_focus, Some(&mut on_progress), &mut |p, s| {
                if cancel.load(Ordering::SeqCst) {
                    resume_unwind(Box::new(Cancelled));
                }
                if !keep.is_empty() {
                    keep[p * n..(p + 1) * n].copy_from_slice(&s.raw);
                    if !keep_focus.is_empty() {
                        keep_focus[p] = s.focus.clone();
                    }
                }
                if reply.send(Msg::Line(terms_of(p, &s.raw, &s.focus, work_done.get()))).is_err() {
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
                    self.last = Some(Scores { key, raw: keep, focus: keep_focus });
                }
            }
            Err(p) if p.is::<Cancelled>() => eprintln!("run stopped by the page after {seconds:.1} s"),
            Err(p) => {
                let e = panic_text(&p);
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
            let mut argv = self.base.clone();
            argv.extend(["--gpus", &spec.cards, "--threads", &spec.threads.to_string()].map(str::to_string));
            let rows = match catch_unwind(AssertUnwindSafe(|| crate::info_rows(&crate::parse(&argv)))) {
                Ok(rows) => rows,
                Err(p) => return drop(reply.send(Msg::Fail(500, panic_text(&p)))),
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
        if reply.send(Msg::Line(head(title, &format!("{} on {}", MODELS[slot], dev.name)))).is_err() {
            return;
        }
        let _stop = StopGuard::new(cancel.clone());
        let result = catch_unwind(AssertUnwindSafe(|| {
            if tool == "test" {
                let (rows, limit) = crate::self_test(m, dev);
                let ok = rows.iter().all(|r| r.ok);
                // the device is in the subtitle: one row is "result", several cards "card N"
                let label = |r: &crate::TestRow| if rows.len() == 1 { "result".to_string() } else {
                    r.name.rsplit_once("[card ").map_or(r.name.clone(), |(_, n)| format!("card {}", n.trim_end_matches(']')))
                };
                (rows.iter().map(|r| (label(r), crate::test_value(r, limit))).collect::<Vec<_>>(), ok)
            } else {
                let budget = dev.budget();
                let rows = crate::bench::bench(m, dev, budget, startup, &mut |p| {
                    let line = format!("{{\"progress\":{:.4},\"next\":{:.4},\"eta\":{:.3},\"line\":{}}}", p.fraction, p.next, p.eta, json_str(&p.line));
                    if cancel.load(Ordering::SeqCst) || reply.send(Msg::Line(line)).is_err() {
                        resume_unwind(Box::new(Cancelled));
                    }
                });
                (rows, true)
            }
        }));
        match result {
            Ok((rows, ok)) => {
                eprintln!("{title} on {}: {:.1} s", dev.name, start.elapsed().as_secs_f64());
                let _ = reply.send(Msg::Line(rows_json(&rows)));
                let _ = reply.send(Msg::Line(done(ok, start)));
            }
            Err(p) if p.is::<Cancelled>() => eprintln!("{title} stopped by the page after {:.1} s", start.elapsed().as_secs_f64()),
            Err(p) => {
                let e = panic_text(&p);
                eprintln!("finch: {e}");
                l.device = None;
                let _ = reply.send(Msg::Fail(500, e));
            }
        }
    }
}

/// The page's device choice, opened as the command line's --device opens it (auto, cpu; gpu = an NVIDIA card through
/// CUDA, else a GPU through Vulkan: Device::open).
fn open_device(spec: &Spec, base: &[String], m: &Arc<Model>) -> Result<Device, String> {
    let mut argv = base.to_vec();
    argv.extend(["--device", &spec.device, "--gpus", &spec.cards, "--threads", &spec.threads.to_string()].map(str::to_string));
    let args = crate::parse(&argv);
    // the page's switch is "cards", not --gpus: its message in those words
    catch_unwind(AssertUnwindSafe(|| Device::open(&args, m))).map_err(|p| {
        let e = panic_text(&p);
        match e.strip_prefix("--gpus ").and_then(|r| r.split_once(": ")) {
            Some((_, why)) => format!("cards: {}", why.replace("finch info lists", "finch info (advanced: run info) lists")),
            None => e,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(text: &str) -> Request {
        parse_head(text.as_bytes()).unwrap()
    }

    #[test]
    fn parses_requests() {
        let r = req("POST /predict?t=ab%20c&model=650M&min=0.01&x HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Length:  12 \r\nX-A: b:c\r\n\r\n");
        assert_eq!((r.method.as_str(), r.path.as_str()), ("POST", "/predict"));
        assert_eq!(r.param("t"), Some("ab c"));
        assert_eq!(r.param("model"), Some("650M"));
        assert_eq!(r.param("x"), Some(""));
        assert_eq!(r.param("nope"), None);
        assert_eq!(r.header("host"), Some("127.0.0.1:8080"));
        assert_eq!(r.header("x-a"), Some("b:c"));
        assert_eq!(r.body_length(), Ok(12));
        assert_eq!(req("GET / HTTP/1.0\r\n\r\n").body_length(), Ok(0));
        let bad = |t: &str| parse_head(t.as_bytes()).unwrap_err().0;
        assert_eq!(bad("GET /\r\n\r\n"), 400);
        assert_eq!(bad("GET  / HTTP/1.1\r\n\r\n"), 400);
        assert_eq!(bad("get / HTTP/1.1\r\n\r\n"), 400);
        assert_eq!(bad("GET / HTTP/2\r\n\r\n"), 505);
        assert_eq!(bad("GET http://x/ HTTP/1.1\r\n\r\n"), 400);
        assert_eq!(bad("GET / HTTP/1.1\r\nno colon\r\n\r\n"), 400);
        assert_eq!(bad("GET / HTTP/1.1\r\n folded: x\r\n\r\n"), 400);
        assert_eq!(bad("GET /?t=%zz HTTP/1.1\r\n\r\n"), 400);
        assert_eq!(bad("GET /?t=%f0 HTTP/1.1\r\n\r\n"), 400);
        assert_eq!(parse_head(b"GET / HTTP/1.1\r\nA: \xff\r\n\r\n").unwrap_err().0, 400);
        assert_eq!(head_end(b"GET / HTTP/1.1\r\nHost: x\r\n\r\nBODY"), Some(27));
        assert_eq!(head_end(b"GET / HTTP/1.1\r\nHost: x\r\n"), None);
    }

    #[test]
    fn limits_the_body() {
        let len = |v: &str| req(&format!("POST / HTTP/1.1\r\nContent-Length: {v}\r\n\r\n")).body_length();
        assert_eq!(len("0"), Ok(0));
        assert_eq!(len(&MAX_BODY.to_string()), Ok(MAX_BODY));
        let over = len(&(MAX_BODY + 1).to_string()).unwrap_err();
        assert_eq!(over.0, 413);
        assert!(over.1.contains("200 MB"), "{}", over.1);
        assert_eq!(len("99999999999999999999999").unwrap_err().0, 413);
        assert_eq!(len("-1").unwrap_err().0, 400);
        assert_eq!(len("1e3").unwrap_err().0, 400);
        assert_eq!(len("").unwrap_err().0, 400);
        assert_eq!(req("POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\n").body_length().unwrap_err().0, 400);
        assert_eq!(req("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n").body_length().unwrap_err().0, 411);
    }

    #[test]
    fn checks_host_and_token() {
        let tok = "0123456789abcdef0123456789abcdef";
        assert!(host_ok(Some("127.0.0.1:5000"), 5000));
        assert!(host_ok(Some("localhost:5000"), 5000));
        assert!(host_ok(Some("LocalHost:5000"), 5000));
        assert!(host_ok(Some("127.0.0.1"), 80));
        assert!(host_ok(Some("localhost"), 80));
        assert!(host_ok(Some("127.0.0.1:80"), 80));
        for h in ["127.0.0.1", "127.0.0.1:5001", "evil.example:5000", "localhost.evil.example:5000", "127.0.0.1:5000.evil", "[::1]:5000", ""] {
            assert!(!host_ok(Some(h), 5000), "{h}");
        }
        assert!(!host_ok(None, 5000));
        assert!(token_ok(Some(tok), tok));
        assert!(!token_ok(Some(&tok[1..]), tok));
        assert!(!token_ok(Some("0123456789abcdef0123456789abcdeF"), tok));
        assert!(!token_ok(Some(""), tok));
        assert!(!token_ok(None, tok));
        let r = |t: &str| req(t);
        assert_eq!(admit(&r(&format!("GET /?t={tok} HTTP/1.1\r\nHost: 127.0.0.1:5000\r\n\r\n")), 5000, tok), Ok(()));
        assert_eq!(admit(&r(&format!("GET /?t={tok} HTTP/1.1\r\nHost: evil.example:5000\r\n\r\n")), 5000, tok).unwrap_err().0, 403);
        assert_eq!(admit(&r(&format!("GET /?t={tok} HTTP/1.1\r\n\r\n")), 5000, tok).unwrap_err().0, 403);
        assert_eq!(admit(&r(&format!("GET /?t={tok} HTTP/1.1\r\nHost: 127.0.0.1:5000\r\nHost: evil.example\r\n\r\n")), 5000, tok).unwrap_err().0, 403);
        assert_eq!(admit(&r("GET /?t=wrong HTTP/1.1\r\nHost: 127.0.0.1:5000\r\n\r\n"), 5000, tok).unwrap_err().0, 403);
        assert_eq!(admit(&r("GET / HTTP/1.1\r\nHost: 127.0.0.1:5000\r\n\r\n"), 5000, tok).unwrap_err().0, 403);
        let t1 = token().unwrap();
        assert_eq!(t1.len(), 32);
        assert!(t1.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(t1, token().unwrap());
    }

    #[test]
    fn writes_json() {
        assert_eq!(json_str("plain"), "\"plain\"");
        assert_eq!(json_str("a\"b\\c"), "\"a\\\"b\\\\c\"");
        assert_eq!(json_str("t\tn\nr\r\u{1}\u{1f}\u{7f}"), "\"t\\tn\\nr\\r\\u0001\\u001f\\u007f\"");
        assert_eq!(json_str("é\u{2028}"), "\"é\\u2028\"");
        let line = protein_detail_json(
            "sp|P1|X\"\\\u{2}",
            "sp|P1|X\"\\\u{2} d\te",
            142,
            1.25,
            1.25,
            &[("GO:0005344", "oxygen \"carrier\" activity", 0.99349, 0.95, vec![("GO:0005488", "binding", 0.99349, 0.98)], vec![])],
            Some("MKTA"),
            &[0.44, 1.26, 58.04, 0.2],
        );
        // what the page parses is what was escaped: through finch's own JSON reader
        let back = crate::json::Json::parse(&line).unwrap();
        assert_eq!(back.get("id").and_then(|j| j.str()), Some("sp|P1|X\"\\\u{2}"));
        assert_eq!(back.get("header").and_then(|j| j.str()), Some("sp|P1|X\"\\\u{2} d\te"));
        assert_eq!(back.get("seq").and_then(|j| j.str()), Some("MKTA"));
        assert!(line.contains("\"focus\":[0.4,1.3,58.0,0.2]"), "{line}");
        assert!(line.contains("[\"GO:0005488\",\"binding\",0.993,0.980]"), "{line}");
        let minimal = protein_detail_json("a", "a", 1, 0.5, 0.5, &[], None, &[]);
        assert_eq!(minimal, "{\"id\":\"a\",\"header\":\"a\",\"length\":1,\"work\":0.500000,\"work_done\":0.500000,\"terms\":[]}");
    }

    #[test]
    fn reads_the_device() {
        let d = Spec { device: String::new(), cards: "auto".into(), threads: 16 };
        let sp = |q: &str| spec(&req(&format!("POST /predict?{q} HTTP/1.1\r\n\r\n")), &d);
        assert_eq!(sp("device=gpu").unwrap(), Spec { device: "gpu".into(), cards: "auto".into(), threads: 16 });
        assert_eq!(sp("device=gpu&cards=0,2&threads=4").unwrap(), Spec { device: "gpu".into(), cards: "0,2".into(), threads: 4 });
        assert_eq!(sp("device=gpu&cards=1").unwrap().cards, "1,"); // card 1, not one card
        assert_eq!(sp("device=AUTO&cards=All").unwrap().cards, "all");
        assert_eq!(sp("device=cpu&cards=0,2").unwrap().cards, "auto"); // the CPU has no cards
        assert_eq!(sp("device=gpu&threads=").unwrap().threads, 16);
        for q in ["device=gpu&cards=two", "device=gpu&cards=", "device=gpu&cards=,,,", "device=gpu&threads=0", "device=gpu&threads=-1", "device=gpu&threads=99999", "device=tpu"] {
            assert_eq!(sp(q).unwrap_err().0, 400, "{q}");
        }
        // default --gpus 2 (a count of cards) is not rewritten to "2," (card index 2) when cards param is omitted
        let d2 = Spec { device: String::new(), cards: "2".into(), threads: 16 };
        assert_eq!(spec(&req("POST /predict?device=gpu HTTP/1.1\r\n\r\n"), &d2).unwrap().cards, "2");
    }

    #[test]
    fn reads_settings_and_input() {
        let r = |q: &str| report(&req(&format!("POST /predict?{q} HTTP/1.1\r\n\r\n")));
        let x = r("specific=on&min=0.01&top=20").unwrap();
        assert_eq!((x.top, x.min_score, x.no_parents), (20, 0.01, true));
        let x = r("specific=off&min=0.5&top=3").unwrap();
        assert_eq!((x.top, x.min_score, x.no_parents), (3, 0.5, false));
        assert_eq!(r("specific=on&min=abc&top=20").err().unwrap().0, 400);
        assert_eq!(r("specific=on&min=0.1&top=-1").err().unwrap().0, 400);
        assert_eq!(r("specific=maybe&min=0.1&top=1").err().unwrap().0, 400);
        let q = req("POST /load?model=3b&device=GPU HTTP/1.1\r\n\r\n");
        assert_eq!((choice(&q, "model", &MODELS), choice(&q, "device", &DEVICES)), (Ok(1), Ok(2)));
        assert_eq!(choice(&req("POST /load?model=7B HTTP/1.1\r\n\r\n"), "model", &MODELS).unwrap_err().0, 400);
        let own = |v: &[(&str, &str, &str)]| v.iter().map(|(a, b, c)| (a.to_string(), b.to_string(), c.to_string())).collect::<Vec<_>>();
        assert_eq!(read_body(b">a desc \"x\"\tz\nmk ta*\n >empty\n\n>b\r\nGG\n").unwrap(), own(&[("a", "a desc \"x\"\tz", "MKTA"), ("b", "b", "GG")]));
        assert_eq!(read_body(b"mkta").unwrap(), own(&[("query", "query", "MKTA")]));
        assert_eq!(read_body(b">\nGG").unwrap(), own(&[("seq0", "", "GG")]));
        assert!(read_body(b"  \n").is_err());
        assert!(read_body(b"MK\n>a\nGG").is_err());
        // gzip-compressed FASTA body works transparently through read_body
        let gz: Vec<u8> = "1f8b08000000000000ff014900b6ff3e73707c5036393930357c4842415f48554d414e0a4d564c535041444b544e564b414157474b5647414841474559474145414c45524d464c53465054544b545946504846444c53480aa234bc3c49000000"
            .as_bytes().chunks_exact(2)
            .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
            .collect();
        let got = read_body(&gz).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, "sp|P69905|HBA_HUMAN");
        assert!(got[0].2.starts_with("MVLSPADKTNVK"));
        assert!(read_body(b"\x1f\x8b\x08\x00\x00").is_err());
    }
}
