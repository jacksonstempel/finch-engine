//! Running finch on another computer: a GPU workstation, or a node of a cluster through its scheduler. There, `finch
//! serve` runs, started over ssh by a command the user chooses (finch knows nothing of any scheduler). Requests go to
//! it as lines on ssh's standard input and its answers come back on ssh's standard output: nothing listens on a port,
//! and nothing but ssh is needed on either side.
//!
//! A remote is a name, an ssh destination and a command (`finch remote add`, or the file remotes.ini in finch's
//! folder):
//!   [name]
//!   ssh = DESTINATION        what `ssh DESTINATION` takes: a Host of ~/.ssh/config, or user@host
//!   command = finch serve    how to start finch serve there, as that computer's shell takes it; on a Slurm cluster
//!                            e.g. srun --gres=gpu:1 --time=2:00:00 finch serve
//!   idle = 15                minutes without a request before the connection (and with it the job) ends
//!   terminal = yes           no: ssh -T and no stty, for an ssh that cannot give a terminal; then a job still waiting
//!                            in a queue is not given up when the connection ends (it ends as soon as it starts)
//!   home = /proj/me/finch    the folder there that `finch remote setup` (setup.rs) installed finch and its weights in:
//!                            a bare word `finch` followed by `serve` in the command then means that folder's finch,
//!                            given by its full path ('/proj/me/finch/finch' serve). Nothing else changes: the path
//!                            goes through any scheduler as an argument, and finch looks for weights next to itself
//!                            first, so no environment variable has to reach the job. Without home, the command is
//!                            run as written (remotes files of 0.9.0 keep working; 0.9.0 itself refuses the key).
//!
//! The connection is `ssh -tt -e none -o BatchMode=yes DESTINATION "stty raw -echo -iexten; COMMAND"`. The terminal
//! (-tt) is there for its hang-up: when the connection ends (finch closes it, finch is killed, the network drops),
//! the remote command gets SIGHUP; finch serve ends, and a scheduler's client gives up its job, even one still
//! waiting in the queue (over a plain pipe it would stay queued). stty makes the terminal pass bytes as they are,
//! without echo; -e none: no ssh escapes (~.) in the data; BatchMode: never wait for a password.
//!
//! The protocol (PROTOCOL): finch serve's first line is
//!   {"finch":"serve","protocol":1,"version":"0.7.0","info":{...as the GUI's /info}}
//! Anything before it (a login message, the scheduler's "queued") is not finch's; nothing is sent before it. A request
//! is a line "TARGET LENGTH" (TARGET as the GUI's: /load?model=650M, /predict?model=..&min=..&top=..&specific=..,
//! /tool?tool=test) followed by LENGTH bytes (the FASTA). The answer is the lines the GUI streams for it, then
//! {"end":true}; a failure is {"error":MESSAGE,"status":CODE}. A line "stop" stops the request in progress. finch
//! serve's messages (its standard error) come as {"log":TEXT}. finch serve ends when its input ends, when ssh hangs
//! up, or after --idle minutes without a request.
use crate::json::Json;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const PROTOCOL: u32 = 1;
const DEFAULT_COMMAND: &str = "finch serve";
const DEFAULT_IDLE: u64 = 15;

#[derive(Clone, Debug, PartialEq)]
pub struct Remote {
    pub name: String,
    pub ssh: String,
    pub command: String,
    pub idle: u64,      // minutes
    pub terminal: bool, // ssh -tt (the hang-up ends the remote side), else ssh -T
    pub home: Option<String>, // the folder finch remote setup installed finch in there (command_line)
}

/// The remotes file: FINCH_REMOTES, else remotes.ini in finch's folder (download::data_dir).
pub fn config_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FINCH_REMOTES").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(p));
    }
    crate::download::data_dir().map(|d| d.join("remotes.ini"))
}

/// A name the page and --on can use: letters, digits, . _ -, at most 32.
pub fn name_ok(n: &str) -> bool {
    !n.is_empty() && n.len() <= 32 && n.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

/// An ssh destination: no spaces, and not an option.
fn dest_ok(d: &str) -> bool {
    !d.is_empty() && !d.starts_with('-') && !d.chars().any(|c| c.is_whitespace() || c.is_control())
}

/// A folder on the remote for home: absolute, and nothing a shell's single quotes cannot hold everywhere (sh, csh,
/// fish): no ' or \\ or control characters.
pub fn home_ok(d: &str) -> bool {
    d.starts_with('/') && !d.chars().any(|c| c == '\'' || c == '\\' || c.is_control())
}

/// The command as the remote's shell gets it: with home, a bare `finch` before `serve` is that folder's finch.
pub fn command_line(r: &Remote) -> String {
    let Some(home) = &r.home else { return r.command.clone() };
    let finch = format!("'{}/finch'", home.trim_end_matches('/'));
    // the words and where they are, so the rest of the command stays as it was written
    let mut words: Vec<(usize, &str)> = Vec::new();
    let mut start = None;
    for (i, c) in r.command.char_indices().chain(std::iter::once((r.command.len(), ' '))) {
        match (c.is_whitespace(), start) {
            (true, Some(s)) => {
                words.push((s, &r.command[s..i]));
                start = None;
            }
            (false, None) => start = Some(i),
            _ => {}
        }
    }
    let mut out = String::new();
    let mut at = 0;
    for (k, &(s, w)) in words.iter().enumerate() {
        if w == "finch" && words.get(k + 1).is_some_and(|n| n.1 == "serve") {
            out.push_str(&r.command[at..s]);
            out.push_str(&finch);
            at = s + w.len();
        }
    }
    out.push_str(&r.command[at..]);
    out
}

/// remotes.ini: [name] sections of key = value lines; # starts a comment line.
pub fn parse_config(text: &str) -> Result<Vec<Remote>, String> {
    let mut list: Vec<Remote> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = raw.trim();
        let at = |m: &str| format!("line {}: {m}", i + 1);
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(n) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            let n = n.trim();
            if !name_ok(n) {
                return Err(at(&format!("[{n}]: a name of letters, digits, . _ or -")));
            }
            if list.iter().any(|r| r.name == n) {
                return Err(at(&format!("[{n}] twice")));
            }
            list.push(Remote { name: n.to_string(), ssh: String::new(), command: DEFAULT_COMMAND.into(), idle: DEFAULT_IDLE, terminal: true, home: None });
            continue;
        }
        let (k, v) = line.split_once('=').ok_or_else(|| at("key = value expected"))?;
        let r = list.last_mut().ok_or_else(|| at("a [name] line first"))?;
        let v = v.trim().to_string();
        match k.trim() {
            "ssh" => r.ssh = v,
            "command" => r.command = v,
            "idle" => r.idle = v.parse().ok().filter(|&m| m > 0).ok_or_else(|| at("idle: minutes, a whole number from 1"))?,
            "terminal" => r.terminal = match v.to_lowercase().as_str() {
                "yes" | "true" | "on" => true,
                "no" | "false" | "off" => false,
                _ => return Err(at("terminal: yes or no")),
            },
            "home" if home_ok(&v) => r.home = Some(v),
            "home" => return Err(at("home: the folder there finch is in, from /, without ' or \\")),
            k => return Err(at(&format!("unknown key {k} (ssh, command, idle, terminal, home)"))),
        }
    }
    for r in &list {
        if !dest_ok(&r.ssh) {
            return Err(format!("[{}]: ssh = an ssh destination (a Host of ~/.ssh/config, or user@host)", r.name));
        }
        if r.command.is_empty() {
            return Err(format!("[{}]: command is empty", r.name));
        }
    }
    Ok(list)
}

/// The configured remotes (none without a file).
pub fn load() -> Result<Vec<Remote>, String> {
    let Some(p) = config_path() else { return Ok(Vec::new()) };
    match std::fs::read_to_string(&p) {
        Ok(t) => parse_config(&t).map_err(|e| format!("{}: {e}", p.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("{}: {e}", p.display())),
    }
}

/// --on NAME: a configured remote, else NAME as an ssh destination running plain `finch serve`.
pub fn find(name: &str) -> Result<Remote, String> {
    if let Some(r) = load()?.into_iter().find(|r| r.name == name) {
        return Ok(r);
    }
    if !dest_ok(name) {
        return Err(format!("--on {name}: not a remote (finch remote list) nor an ssh destination"));
    }
    Ok(Remote { name: name.to_string(), ssh: name.to_string(), command: DEFAULT_COMMAND.into(), idle: DEFAULT_IDLE, terminal: true, home: None })
}

fn section(r: &Remote) -> String {
    format!("[{}]\nssh = {}\ncommand = {}\nidle = {}\n{}{}", r.name, r.ssh, r.command, r.idle, if r.terminal { "" } else { "terminal = no\n" },
            r.home.as_ref().map_or(String::new(), |h| format!("home = {h}\n")))
}

/// A failure finch serve reported, as said here: it speaks of itself as "this computer" and of finch download, which
/// would mean this one; the remote's name and finch remote setup instead.
pub fn theirs(e: &str, name: &str) -> String {
    for m in ["650M", "3B"] {
        if e.starts_with(&format!("no {m} weights file: finch download")) {
            return format!("{name} has no {m} weights file (finch remote setup {name} --model {} installs it)", m.to_lowercase());
        }
    }
    if e.contains("this computer") {
        return format!("{name}: {}", e.replace("this computer", name));
    }
    e.to_string()
}

/// A query value, %-escaped.
pub fn escape(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

// ---------------------------------------------------------------------------------------------------------------
// The connection

/// One line of an answer: a line to pass on, or a failure (status, message).
pub enum Reply {
    Line(String),
    Fail(u16, String),
}

enum Got {
    Line(String),
    Closed,
}

/// An open connection to finch serve on a remote.
pub struct Link {
    pub remote: Remote,
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<Got>,
    pub version: String,
    pub info: String, // finch serve's info, as the GUI's /info
    said: Arc<Mutex<VecDeque<String>>>, // the last lines that were not finch's (ssh's errors, the remote's shell): for a failure's message
}

fn remember(said: &Mutex<VecDeque<String>>, line: &str) {
    let line = line.trim();
    if line.is_empty() {
        return;
    }
    let mut s = said.lock().unwrap_or_else(|e| e.into_inner());
    if s.len() == 6 {
        s.pop_front();
    }
    s.push_back(line.to_string());
}

/// The program that runs ssh: FINCH_SSH, else ssh (Windows 10 and 11 have it; Linux and macOS too).
pub(crate) fn ssh_program() -> String {
    std::env::var("FINCH_SSH").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "ssh".into())
}

/// ssh's options for finch's connections: no escapes (~.) in the data, never wait for a password, notice a dead network.
pub(crate) const SSH_OPTIONS: [&str; 10] =
    ["-e", "none", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"];

impl Link {
    /// Connects and waits for finch serve's first line: as long as the remote takes (a job waiting in a queue), until
    /// `stop` says so. `status` hears what the remote says meanwhile (its scheduler's "queued", a login message).
    pub fn open(r: &Remote, stop: &dyn Fn() -> bool, status: &mut dyn FnMut(&str)) -> Result<Link, String> {
        let mut cmd = Command::new(ssh_program());
        let command = command_line(r);
        cmd.arg(if r.terminal { "-tt" } else { "-T" }).args(SSH_OPTIONS)
            .arg(&r.ssh).arg(if r.terminal { format!("stty raw -echo -iexten; {command}") } else { command })
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        die_with_us(&mut cmd);
        let mut child = cmd.spawn().map_err(|e| format!("cannot run {}: {e} (finch needs an ssh client)", ssh_program()))?;
        die_with_us_child(&child);
        let (stdin, stdout, stderr) = (child.stdin.take().unwrap(), child.stdout.take().unwrap(), child.stderr.take().unwrap());
        let said = Arc::new(Mutex::new(VecDeque::new()));
        let (tx, lines) = channel();
        // ssh's own messages (a refused key, an unknown host) go to its standard error
        let (said2, tx2) = (said.clone(), tx.clone());
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                remember(&said2, &line);
                let _ = tx2.send(Got::Line(format!("\u{0}{line}"))); // marked: not finch's, never a line of an answer
            }
        });
        std::thread::spawn(move || {
            let mut rd = BufReader::with_capacity(1 << 16, stdout);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match rd.read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        while buf.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
                            buf.pop();
                        }
                        if tx.send(Got::Line(String::from_utf8_lossy(&buf).into_owned())).is_err() {
                            return;
                        }
                    }
                }
            }
            let _ = tx.send(Got::Closed);
        });
        let mut link = Link { remote: r.clone(), child, stdin, lines, version: String::new(), info: String::new(), said };
        status(&format!("connecting to {}", r.name));
        loop {
            if stop() {
                return Err("stopped".into());
            }
            match link.lines.recv_timeout(Duration::from_millis(100)) {
                Err(RecvTimeoutError::Timeout) => continue,
                Ok(Got::Closed) | Err(RecvTimeoutError::Disconnected) => return Err(link.lost("finch serve did not start")),
                Ok(Got::Line(l)) => {
                    let text = l.trim_start_matches('\u{0}');
                    if let Some(j) = text.starts_with('{').then(|| Json::parse(text).ok()).flatten().filter(|j| j.get("finch").and_then(Json::str) == Some("serve")) {
                        let protocol = j.get("protocol").and_then(Json::num).unwrap_or(0.0) as u32;
                        link.version = j.get("version").and_then(Json::str).unwrap_or("?").to_string();
                        if protocol != PROTOCOL {
                            return Err(format!("{} runs finch {}, which does not fit finch {} here: use the same version on both (finch remote setup {} installs it there)",
                                               r.name, link.version, env!("CARGO_PKG_VERSION"), r.name));
                        }
                        link.info = info_text(text);
                        return Ok(link);
                    }
                    let text = match text.starts_with('{').then(|| Json::parse(text).ok()).flatten().and_then(|j| j.get("log").and_then(Json::str).map(str::to_string)) {
                        Some(t) => t,
                        None => text.to_string(),
                    };
                    let text = text.as_str();
                    if !l.starts_with('\u{0}') {
                        remember(&link.said, text);
                    }
                    if !text.trim().is_empty() && !text.contains("Warning: Permanently added") {
                        status(&format!("waiting for {} ({})", r.name, text.trim()));
                    }
                }
            }
        }
    }

    /// A failure's message, its main point first (the page shows that much beside RUN): "NAME: what happened (the
    /// last thing ssh or the remote said; what to check)".
    fn lost(&mut self, what: &str) -> String {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let said: Vec<String> = self.said.lock().unwrap_or_else(|e| e.into_inner()).iter()
            .filter(|l| !l.starts_with("Connection to ") && !l.contains("Warning: Permanently added")).cloned().collect();
        let last = said.last().map_or(String::new(), |l| l.trim_end_matches('.').to_string());
        let name = &self.remote.name;
        let hint = if last.contains("serve: no such file") || last.contains("unknown option --idle") {
            format!("; finch there is older than {}: finch remote setup {name} updates it", env!("CARGO_PKG_VERSION"))
        } else if last.contains("ermission denied") || last.contains("Host key verification failed") {
            format!("; check that ssh {} works without a password", self.remote.ssh)
        } else if last.contains("not found") || last.contains("No such file") {
            format!("; is finch installed there? finch remote setup {name} installs it (or give its full path in the command)")
        } else {
            String::new()
        };
        if last.is_empty() { format!("{}: {what}", self.remote.name) } else { format!("{}: {what} ({last}{hint})", self.remote.name) }
    }

    /// Whether the connection is still there between requests: what came meanwhile is read (the remote's messages
    /// kept for a failure's message); None if it is, else the last thing the remote or ssh said (perhaps nothing), as
    /// when the remote's job reached its time limit.
    pub fn ended(&mut self) -> Option<String> {
        loop {
            match self.lines.try_recv() {
                Ok(Got::Line(l)) => {
                    let text = l.trim_start_matches('\u{0}');
                    let text = match text.starts_with('{').then(|| Json::parse(text).ok()).flatten() {
                        Some(j) => j.get("log").and_then(Json::str).unwrap_or("").to_string(),
                        None => text.to_string(),
                    };
                    if !text.trim().is_empty() {
                        remember(&self.said, &text);
                        eprintln!("[{}] {}", self.remote.name, text.trim());
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => return None,
                Ok(Got::Closed) | Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        let said = self.said.lock().unwrap_or_else(|e| e.into_inner());
        Some(said.iter().rev().find(|l| !l.starts_with("Connection to ") && !l.contains("Warning: Permanently added"))
            .map_or(String::new(), |l| l.trim_end_matches('.').to_string()))
    }

    /// Sends a request and passes on its answer's lines until it ends. `each` returns false when nobody wants the
    /// rest: the request is stopped. `stop` stops it too.
    pub fn request(&mut self, target: &str, body: &[u8], stop: &dyn Fn() -> bool, each: &mut dyn FnMut(Reply) -> bool) -> Result<(), String> {
        let sent = self.stdin.write_all(format!("{target} {}\n", body.len()).as_bytes())
            .and_then(|_| self.stdin.write_all(body)).and_then(|_| self.stdin.flush());
        if sent.is_err() {
            return Err(self.lost("the connection was lost"));
        }
        let mut stopped = false;
        loop {
            if !stopped && stop() {
                stopped = true;
                let _ = self.stdin.write_all(b"stop\n").and_then(|_| self.stdin.flush());
            }
            let l = match self.lines.recv_timeout(Duration::from_millis(100)) {
                Err(RecvTimeoutError::Timeout) => continue,
                Ok(Got::Closed) | Err(RecvTimeoutError::Disconnected) => return Err(self.lost("the connection was lost")),
                Ok(Got::Line(l)) => l,
            };
            if l.starts_with('\u{0}') || !l.starts_with('{') {
                let text = l.trim_start_matches('\u{0}');
                remember(&self.said, text);
                if !text.trim().is_empty() {
                    eprintln!("[{}] {}", self.remote.name, text.trim());
                }
                continue;
            }
            let Ok(j) = Json::parse(&l) else {
                eprintln!("[{}] {l}", self.remote.name);
                continue;
            };
            if j.get("end").is_some() {
                return Ok(());
            }
            if let Some(t) = j.get("log").and_then(Json::str) {
                eprintln!("[{}] {t}", self.remote.name);
                continue;
            }
            let reply = match (j.get("error").and_then(Json::str), j.get("status").and_then(Json::num)) {
                (Some(e), Some(code)) => Reply::Fail(code as u16, e.to_string()),
                _ => Reply::Line(l),
            };
            if !stopped && !each(reply) {
                stopped = true;
                let _ = self.stdin.write_all(b"stop\n").and_then(|_| self.stdin.flush());
            }
        }
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        // ssh ends: the remote's terminal hangs up, which ends finch serve (and gives up its job)
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ssh must end when finch does, even when finch is killed (no Drop runs): else it keeps the connection, and with it
// a job waiting in a queue, which nothing would ever give up. Linux: the parent's death signal; Windows: a job object
// that kills its processes when finch's handle to it closes (as finch ends, however it ends).
#[cfg(target_os = "linux")]
pub(crate) fn die_with_us(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;
    extern "C" {
        fn prctl(option: i32, arg2: u64, arg3: u64, arg4: u64, arg5: u64) -> i32;
    }
    const PR_SET_PDEATHSIG: i32 = 1;
    const SIGKILL: u64 = 9;
    // SAFETY: prctl is async-signal-safe, the one call made between fork and exec
    unsafe {
        cmd.pre_exec(|| {
            prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0);
            Ok(())
        });
    }
}
#[cfg(not(target_os = "linux"))]
pub(crate) fn die_with_us(_: &mut Command) {}

#[cfg(windows)]
pub(crate) fn die_with_us_child(child: &Child) {
    use std::os::windows::io::AsRawHandle;
    type Handle = *mut std::ffi::c_void;
    #[repr(C)]
    #[derive(Default)]
    struct Basic {
        per_process_user_time: i64,
        per_job_user_time: i64,
        limit_flags: u32,
        min_working_set: usize,
        max_working_set: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct Extended {
        basic: Basic,
        io: [u64; 6],
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory: usize,
        peak_job_memory: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attributes: *mut std::ffi::c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(job: Handle, class: i32, info: *mut std::ffi::c_void, length: u32) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
    }
    const EXTENDED_LIMIT_INFORMATION: i32 = 9;
    const KILL_ON_JOB_CLOSE: u32 = 0x2000;
    static JOB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // SAFETY: Win32 calls with a structure of the documented layout; the job's handle is kept until finch ends
    let job = *JOB.get_or_init(|| unsafe {
        let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
        if job.is_null() {
            return 0;
        }
        let mut info = Extended::default();
        info.basic.limit_flags = KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, EXTENDED_LIMIT_INFORMATION, &mut info as *mut Extended as *mut _, std::mem::size_of::<Extended>() as u32);
        job as usize
    });
    if job != 0 {
        unsafe {
            AssignProcessToJobObject(job as Handle, child.as_raw_handle() as Handle);
        }
    }
}
#[cfg(not(windows))]
pub(crate) fn die_with_us_child(_: &Child) {}

/// The "info" object of finch serve's first line, as text.
fn info_text(line: &str) -> String {
    match line.find("\"info\":") {
        Some(i) => {
            let rest = &line[i + 7..];
            rest.strip_suffix('}').unwrap_or(rest).to_string()
        }
        None => "{}".to_string(),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// finch remote

pub(crate) const REMOTE_HELP: &str = "\
finch remote: computers finch can run on over ssh (finch FILE --on NAME, finch gui --on NAME, or the page's device)

  finch remote list                         the remotes, and the file they are kept in
  finch remote add NAME DESTINATION [COMMAND ...]
                                            DESTINATION: what ssh takes (a Host of ~/.ssh/config, or user@host);
                                            COMMAND: how to start finch serve there (default: finch serve), e.g.
                                              finch remote add lab me@gpubox.example.org
                                              finch remote add cluster login.example.org \\
                                                  srun --gres=gpu:1 --time=2:00:00 finch serve
  finch remote setup NAME [--dir DIR] [--model 650m|3b|all|none] [--copy] [--weights FILE] [--yes] [--no-test]
                                            install finch and its weights there (this version, from its GitHub
                                            release, checked against the release's SHA256SUMS), then test it
  finch remote remove NAME
  finch remote test NAME                    connect, show what finch sees there, run finch test there

ssh DESTINATION must work without a password (a key). The connection ends when finch here ends (also if it is
killed), when the page is closed, or after 15 idle minutes (switching the page away and back keeps it); with a
scheduler, the job ends with it,
also one still queued.

finch remote setup: run it on your computer, at a terminal: it asks for the folder there (on a cluster, project
storage rather than a small home folder), the weights, and, if the remote has no internet, whether to send the files
from here; it shows the plan, asks to go ahead, then offers to run finch remote test. The remote needs only ssh and sh
(and curl or wget for downloads). Each answer can be given instead (for scripts; a given one is not asked):
  --dir DIR           the folder there (needed when not at a terminal, unless set up before)
  --model M           the weights: 650m (default), 3b, all, or none
  --copy              download here and send the files over ssh
  --weights FILE      send this finch*.safetensors file instead of the weights above
  --yes               go ahead without the last question (it never chooses the folder)
  --no-test           no test at the end (the test starts the command: on a cluster, a job)
Running it again finds what is there: it only fills in what is missing, or replaces a finch of another version. It
writes home = DIR into the remote's section, so a bare finch before serve in the command means DIR/finch (on every
scheduler: the full path is put in the command). FINCH_RELEASE_URL: a folder with the programs and SHA256SUMS to use
instead of GitHub's release (a mirror).

In the file (finch remote list shows where), a remote may also say:
  idle = MINUTES      without a request before the connection ends (default 15)
  terminal = no       for an ssh that cannot give a terminal (ssh -T): a job still queued is then not given up
                      when the connection ends, only once it starts
  home = DIR          finch's folder there (finch remote setup writes it)
The command's options are finch serve's: e.g. finch serve --gpus all to use every card there. On the page and with
--on, device auto means as the command says.";

pub fn main(argv: &[String]) {
    let fail = |m: &str| -> ! { crate::fail(m) };
    let path = config_path().unwrap_or_else(|| fail("no folder for remotes.ini: set FINCH_HOME"));
    let list = load().unwrap_or_else(|e| fail(&e));
    match argv.first().map(String::as_str) {
        None | Some("list") => {
            if list.is_empty() {
                println!("no remotes yet (finch remote add NAME DESTINATION [COMMAND]); they are kept in {}", path.display());
            }
            for r in &list {
                println!("{:12}  ssh {}  then  {}   (idle {} min)", r.name, r.ssh, command_line(r), r.idle);
                if let Some(h) = &r.home {
                    println!("{:12}  finch there: {h}/finch (home = {h}; finch remote setup {} updates it)", "", r.name);
                }
            }
            if !list.is_empty() {
                println!("(kept in {})", path.display());
            }
        }
        Some("add") => {
            let (Some(name), Some(dest)) = (argv.get(1), argv.get(2)) else { fail("usage: finch remote add NAME DESTINATION [COMMAND ...]") };
            if !name_ok(name) {
                fail(&format!("{name}: a name of letters, digits, . _ or - (at most 32)"));
            }
            if !dest_ok(dest) {
                fail(&format!("{dest}: an ssh destination (a Host of ~/.ssh/config, or user@host)"));
            }
            if list.iter().any(|r| &r.name == name) {
                fail(&format!("{name} is there already (finch remote remove {name} first)"));
            }
            let command = if argv.len() > 3 { argv[3..].join(" ") } else { DEFAULT_COMMAND.to_string() };
            let r = Remote { name: name.clone(), ssh: dest.clone(), command, idle: DEFAULT_IDLE, terminal: true, home: None };
            let mut text = std::fs::read_to_string(&path).unwrap_or_default();
            if text.is_empty() {
                text.push_str("# finch remotes (finch remote --help): ssh destination, the command that starts finch serve there,\n# minutes without a request before the connection ends\n");
            }
            if !text.ends_with('\n') {
                text.push('\n');
            }
            text.push('\n');
            text.push_str(&section(&r));
            if let Some(d) = path.parent() {
                let _ = std::fs::create_dir_all(d);
            }
            std::fs::write(&path, text).unwrap_or_else(|e| fail(&format!("{}: {e}", path.display())));
            println!("added {name} (in {})", path.display());
            println!("to install finch there (or update it): finch remote setup {name}; if it is there already, try it: finch remote test {name}");
        }
        Some("remove") => {
            let Some(name) = argv.get(1) else { fail("usage: finch remote remove NAME") };
            if !list.iter().any(|r| &r.name == name) {
                fail(&format!("no remote {name} (finch remote list)"));
            }
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| fail(&format!("{}: {e}", path.display())));
            // the section's lines go, from its [name] to the next section (comments elsewhere stay)
            let mut out = String::new();
            let mut skipping = false;
            for line in text.lines() {
                let t = line.trim();
                if let Some(n) = t.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                    skipping = n.trim() == name;
                }
                if !skipping {
                    out.push_str(line);
                    out.push('\n');
                }
            }
            std::fs::write(&path, out).unwrap_or_else(|e| fail(&format!("{}: {e}", path.display())));
            println!("removed {name}");
        }
        Some("test") => {
            let Some(name) = argv.get(1) else { fail("usage: finch remote test NAME") };
            let r = find(name).unwrap_or_else(|e| fail(&e));
            std::process::exit(if test(&r) { 0 } else { 1 });
        }
        Some("setup") => crate::setup::main(&argv[1..]),
        Some("-h" | "--help" | "help") => println!("{REMOTE_HELP}"),
        Some(x) => fail(&format!("remote: unknown command {x} (finch remote --help)")),
    }
}

/// `finch remote test`: connects, shows what finch sees there, runs its self-test; true if all went well.
pub fn test(r: &Remote) -> bool {
    println!("ssh {}  then  {}", r.ssh, command_line(r));
    let never = || false;
    let start = std::time::Instant::now();
    let mut link = Link::open(r, &never, &mut |s| eprintln!("{s}")).unwrap_or_else(|e| crate::fail(&e));
    println!("finch {} is running on {} ({:.1} s to start)", link.version, r.name, start.elapsed().as_secs_f64());
    if link.version != env!("CARGO_PKG_VERSION") {
        println!("  (finch {} here: finch remote setup {} installs the same version there)", env!("CARGO_PKG_VERSION"), r.name);
    }
    let ok = std::cell::Cell::new(true);
    for target in ["/tool?tool=info", "/tool?tool=test"] {
        link.request(target, b"", &never, &mut |reply| {
            match reply {
                Reply::Fail(_, e) => {
                    ok.set(false);
                    println!("  error: {e}");
                }
                Reply::Line(l) => print_tool_line(&l, &ok),
            }
            true
        }).unwrap_or_else(|e| crate::fail(&e));
    }
    println!("{}", if ok.get() { "all good" } else { "something failed (above)" });
    ok.get()
}

/// A tool's line (/tool's answer) as the command line shows it: the head, rows, the result.
pub fn print_tool_line(l: &str, ok: &std::cell::Cell<bool>) {
    let Ok(j) = Json::parse(l) else { return };
    if let (Some(t), Some(s)) = (j.get("title").and_then(Json::str), j.get("subtitle").and_then(Json::str)) {
        println!("{t}: {s}");
    }
    if let Some(Json::Arr(rows)) = j.get("rows") {
        let rows: Vec<(String, String)> = rows.iter().map(|r| {
            let a = r.arr();
            (a.first().and_then(Json::str).unwrap_or("").to_string(), a.get(1).and_then(Json::str).unwrap_or("").to_string())
        }).collect();
        let width = rows.iter().map(|r| r.0.len()).max().unwrap_or(0);
        for (label, value) in &rows {
            println!("  {label:width$}  {value}");
        }
    }
    if j.get("done").is_some() && j.get("ok") == Some(&Json::Bool(false)) {
        ok.set(false);
    }
}

/// Reads all of a reader (finch serve's request bodies).
pub fn read_exactly(r: &mut impl Read, n: usize) -> std::io::Result<Vec<u8>> {
    let mut v = vec![0u8; n];
    r.read_exact(&mut v)?;
    Ok(v)
}

/// `finch ... --on NAME`: the same run on a remote. The input is read and the output written here (main.rs opened it
/// and closes it), through the same writer as a run here, so the two give the same bytes in every format.
#[allow(clippy::too_many_arguments)]
pub(crate) fn remote_main(args: &crate::Args, name: &str, command: &str, builtin: bool, ids: &[String], seqs: &[String],
                          report: &crate::go::Report, layout: &crate::Layout, out: &mut crate::Out) {
    use crate::fail;
    let r = find(name).unwrap_or_else(|e| fail(&e));
    if args.isa != "auto" || args.batch_tokens > 0 {
        fail("--isa and --batch-tokens work on this computer only, not with --on");
    }
    // the options that choose the model and the device, as the remote's finch serve takes them
    let mut q: Vec<String> = Vec::new();
    match args.model.as_deref().map(str::to_lowercase).as_deref() {
        None => {}
        Some("650m") => q.push("model=650M".into()),
        Some("3b") => q.push("model=3B".into()),
        Some(m) => fail(&format!("--model {m} with --on: 650m or 3b (the weights there)")),
    }
    match args.device.as_str() {
        "auto" => {}
        "cpu" | "gpu" => q.push(format!("device={}", args.device)),
        d => fail(&format!("--device {d} with --on: auto, cpu or gpu")),
    }
    if args.gpus != "auto" {
        q.push(format!("cards={}", escape(&args.gpus)));
    }
    if args.threads_set {
        q.push(format!("threads={}", args.threads));
    }
    let (target, body) = if builtin {
        q.insert(0, format!("tool={command}"));
        (format!("/tool?{}", q.join("&")), Vec::new())
    } else {
        q.push(format!("specific={}", if report.no_parents { "on" } else { "off" }));
        q.push(format!("min={}", report.min_score));
        q.push(format!("top={}", if report.top == usize::MAX { "all".to_string() } else { report.top.to_string() }));
        q.push("detail=off".into()); // the terms only: no lineage, sequence or attention focus
        if args.attention {
            q.push("attention=on".into()); // and the attention weights, as a run here writes them
        }
        if args.heads {
            q.push("attention_heads=on".into());
        }
        // the sequences as read here (cleaned, numbered as the output names them): one FASTA record each
        let mut body = String::with_capacity(seqs.iter().map(|s| s.len() + 16).sum());
        for (k, s) in seqs.iter().enumerate() {
            body.push_str(&format!(">{k}\n{s}\n"));
        }
        (format!("/predict?{}", q.join("&")), body.into_bytes())
    };
    let never = || false;
    let mut link = Link::open(&r, &never, &mut |s| eprintln!("{s}")).unwrap_or_else(|e| fail(&e));
    if link.version != env!("CARGO_PKG_VERSION") {
        eprintln!("{name} runs finch {} (finch {} here; finch remote setup {name} installs the same version there)", link.version, env!("CARGO_PKG_VERSION"));
    }
    let their_version = link.version.clone();
    let ok = std::cell::Cell::new(true);
    let start = std::time::Instant::now();
    let (total, residues) = (seqs.len(), seqs.iter().map(|s| s.chars().count()).sum::<usize>());
    let mut progress = crate::Progress::new(start, total, residues, 0);
    let (mut done, mut done_residues, mut device) = (0usize, 0usize, String::new());
    let mut failure: Option<String> = None;
    let result = link.request(&target, &body, &never, &mut |reply| {
        let line = match reply {
            Reply::Fail(_, e) => {
                failure = Some(theirs(&e, name));
                return false;
            }
            Reply::Line(l) => l,
        };
        if builtin {
            print_tool_line(&line, &ok);
            return true;
        }
        let Ok(j) = Json::parse(&line) else { return true };
        let text = |k: &str| j.get(k).and_then(Json::str).unwrap_or("").to_string();
        if j.get("total").is_some() {
            device = text("device");
            eprintln!("{} on {name}: {device}", text("model"));
        } else if let Some(k) = j.get("id").and_then(Json::str).and_then(|k| k.parse::<usize>().ok()).filter(|&k| k < total) {
            let len = j.get("length").and_then(Json::num).unwrap_or(0.0) as usize;
            // each term: GO id, name, the three scores as strings; anything after (the page's lineage) is not ours
            let terms: Vec<Vec<String>> = j.get("terms").map(Json::arr).unwrap_or(&[]).iter()
                .map(|t| t.arr().iter().take(5).map(|x| x.str().unwrap_or("").to_string()).collect()).collect();
            let terms: Vec<crate::Term> = terms.iter().filter(|t| t.len() == 5).map(|t| [t[0].as_str(), &t[1], &t[2], &t[3], &t[4]]).collect();
            // --attention: the weights as the remote wrote them, one per residue of the sequence sent; a finch there
            // from before --attention does not know the request, and answers without them
            let weights = match j.get("attention").and_then(Json::str) {
                _ if !args.attention => None,
                Some(w) if crate::attention_ok(w, seqs[k].chars().count()) => {
                    // --attention-heads: the heads' own with them, or the finch there is from before it
                    let own = match j.get("attention_heads").and_then(Json::str) {
                        _ if !args.heads => None,
                        Some(h) if crate::heads_ok(h, seqs[k].chars().count()) => Some(h),
                        Some(_) => {
                            failure = Some(format!("{name} answered heads' attention weights that are not one number per residue"));
                            return false;
                        }
                        None => {
                            failure = Some(format!("{name} runs finch {}, which has no --attention-heads (finch remote setup {name} installs finch {} there)", their_version, env!("CARGO_PKG_VERSION")));
                            return false;
                        }
                    };
                    Some((seqs[k].as_str(), w, own))
                }
                Some(_) => {
                    failure = Some(format!("{name} answered attention weights that are not one number per residue"));
                    return false;
                }
                None => {
                    failure = Some(format!("{name} runs finch {}, which has no --attention (finch remote setup {name} installs finch {} there)", their_version, env!("CARGO_PKG_VERSION")));
                    return false;
                }
            };
            layout.protein(out, k, &ids[k], len, &terms, weights);
            done += 1;
            done_residues += len;
            if let Some(line) = progress.result(std::time::Instant::now(), done, done_residues) {
                eprintln!("{line}");
            }
        } else if j.get("done").is_some() && total > 1 {
            let s = j.get("seconds").and_then(Json::num).unwrap_or(0.0).max(1e-9);
            eprintln!("{total} proteins, {residues} residues in {s:.2} s on {name}: {device}: {:.1} proteins/s, {:.0} residues/s ({:.1} s in all, with the connection)",
                      total as f64 / s, residues as f64 / s, start.elapsed().as_secs_f64());
        }
        true
    });
    if let Err(e) = result {
        fail(&e);
    }
    if let Some(e) = failure {
        fail(&e);
    }
    drop(link);
    if builtin {
        std::process::exit(if ok.get() { 0 } else { 1 });
    }
    if done != total {
        fail(&format!("{name} answered {done} of {total} proteins"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_the_config() {
        let t = "# c\n[lab]\nssh = me@box\n\n[hpc]\nssh = login\ncommand = srun --gres=gpu:1 finch serve\nidle = 5\n";
        let l = parse_config(t).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0], Remote { name: "lab".into(), ssh: "me@box".into(), command: "finch serve".into(), idle: 15, terminal: true, home: None });
        assert!(!parse_config("[a]\nssh = x\nterminal = no\n").unwrap()[0].terminal);
        assert!(parse_config("[a]\nssh = x\nterminal = maybe\n").is_err());
        assert_eq!(l[1].command, "srun --gres=gpu:1 finch serve");
        assert_eq!(l[1].idle, 5);
        assert!(parse_config("[a]\nssh = -oProxyCommand=x\n").is_err());
        assert!(parse_config("[a b]\nssh = x\n").is_err());
        assert!(parse_config("ssh = x\n").is_err());
        assert!(parse_config("[a]\n").is_err());
        assert!(parse_config("[a]\nssh = x\nport = 2\n").is_err());
        assert!(parse_config("[a]\nssh=x\n[a]\nssh=y\n").is_err());
    }
    #[test]
    fn home_and_the_command() {
        let l = parse_config("[c]\nssh = login\ncommand = srun -J finch --gres=gpu:1  finch serve --device cpu\nhome = /proj/my finch/\n").unwrap();
        assert_eq!(l[0].home.as_deref(), Some("/proj/my finch/"));
        // only the finch before serve (not the job's name), the rest as written
        assert_eq!(command_line(&l[0]), "srun -J finch --gres=gpu:1  '/proj/my finch/finch' serve --device cpu");
        let mut r = l[0].clone();
        r.home = None;
        assert_eq!(command_line(&r), r.command); // without home: as 0.9.0 sent it
        r.home = Some("/a".into());
        r.command = "finch serve".into();
        assert_eq!(command_line(&r), "'/a/finch' serve");
        r.command = "/opt/finch serve; finch".into();
        assert_eq!(command_line(&r), r.command);
        assert!(parse_config("[c]\nssh = x\nhome = relative/dir\n").is_err());
        assert!(parse_config("[c]\nssh = x\nhome = /it's\n").is_err());
        // written back with the key
        assert!(section(&l[0]).ends_with("home = /proj/my finch/\n"));
        assert_eq!(parse_config(&section(&l[0])).unwrap()[0], l[0]);
    }
    #[test]
    fn their_failures() {
        assert_eq!(theirs("no 3B weights file: finch download 3b", "hpc"), "hpc has no 3B weights file (finch remote setup hpc --model 3b installs it)");
        assert_eq!(theirs("no usable GPU (CUDA: no CUDA device on this computer)", "hpc"), "hpc: no usable GPU (CUDA: no CUDA device on hpc)");
        assert_eq!(theirs("no protein sequences", "hpc"), "no protein sequences");
    }
    #[test]
    fn escapes() {
        assert_eq!(escape("0.01"), "0.01");
        assert_eq!(escape("a b&c=d"), "a%20b%26c%3Dd");
    }
    #[test]
    fn info_of_the_first_line() {
        assert_eq!(info_text("{\"finch\":\"serve\",\"protocol\":1,\"version\":\"0.7.0\",\"info\":{\"gpu\":true}}"), "{\"gpu\":true}");
    }
}
