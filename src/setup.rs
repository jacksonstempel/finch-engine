//! `finch remote setup NAME`: installs finch on a remote over ssh, the program and its weights, as an editor's remote
//! extension installs its server there: nothing to install by hand, no Python needed there.
//!
//! Each step is one connection through the remote's ssh (remote.rs's options, but always ssh -T: no terminal, so the
//! bytes of a file pass as they are) running one sh script. The remote command is always the same line,
//!   sh -c 'IFS= read -r n && s=$(dd bs=1 count=$n 2>/dev/null) && eval "$s"'
//! which every login shell passes on as it is (sh, bash, zsh, csh, fish), and which no local shell touches (finch
//! runs ssh itself, on Windows too). It reads the script's length, then the script, from its standard input (read and
//! dd take exactly those bytes) and runs it with sh; values go into the script quoted for sh. What follows the script
//! is the step's: a file being sent, or nothing until finch closes it, which tells a download there to stop (finch
//! stopped or killed, Ctrl+C), so no download is left running there. The script's answers are lines "finch:KEY=VALUE";
//! anything else (its programs' messages, a login banner) is shown.
//!
//! The steps: look (uname -sm; the folder: finch there and its version, the weights, free space; curl or wget; the
//! release's SHA256SUMS fetched there, which also tells whether it reaches the internet), the plan (shown; a question
//! unless --yes), the program (downloaded there, or here and sent: checked against SHA256SUMS and run once with
//! --version under a temporary name, only then renamed to DIR/finch, so a finch half downloaded or sent is never
//! DIR/finch and a running one is not disturbed), the weights (finch download there, which checks them as always, or
//! this computer's file sent and checked), home = DIR in remotes.ini (remote.rs: a bare finch before serve in the
//! command then means DIR/finch), and finch remote test.
use crate::remote::{self, Remote};
use std::io::{BufRead, BufReader, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const RELEASES: &str = "https://github.com/jacksonstempel/finch-engine/releases/download";
const DEFAULT_DIR: &str = "~/.local/share/finch";
const RUN: &str = "sh -c 'IFS= read -r n && s=$(dd bs=1 count=$n 2>/dev/null) && eval \"$s\"'";
const PROGRAM_BYTES: u64 = 6_000_000; // about the program's size, for the plan and the free-space check

/// Where this version's programs and SHA256SUMS are: FINCH_RELEASE_URL (a mirror; a test's folder), else this
/// version's GitHub release.
fn release_url() -> String {
    match std::env::var("FINCH_RELEASE_URL") {
        Ok(u) if !u.trim().is_empty() => u.trim().trim_end_matches('/').to_string(),
        _ => format!("{RELEASES}/v{VERSION}"),
    }
}

/// The release's program for a computer, by what its `uname -sm` says.
fn asset_for(uname: &str) -> Option<&'static str> {
    match uname.split_whitespace().collect::<Vec<_>>()[..] {
        ["Linux", "x86_64" | "amd64"] => Some("finch-linux-x86_64"),
        ["Darwin", "arm64"] => Some("finch-macos-arm64"),
        ["Darwin", "x86_64"] => Some("finch-macos-x86_64"),
        _ => None,
    }
}

/// A value as one word for sh.
fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// curl's options that keep a download on HTTPS, for an https:// address (a mirror or a test may use another).
fn https_only(url: &str) -> &'static str {
    if url.starts_with("https://") { "--proto =https --proto-redir =https" } else { "" }
}

/// SHA256SUMS: lines "HASH  NAME" (or "HASH *NAME"), as sha256sum writes them.
fn parse_sums(lines: &[String]) -> Vec<(String, String)> {
    lines.iter().filter_map(|l| {
        let (h, n) = l.trim().split_once(char::is_whitespace)?;
        let n = n.trim_start().trim_start_matches('*');
        (h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()) && !n.is_empty()).then(|| (h.to_lowercase(), n.to_string()))
    }).collect()
}

fn size(bytes: u64) -> String {
    if bytes >= 100_000_000 { format!("{:.2} GB", bytes as f64 / 1e9) } else { format!("{:.0} MB", (bytes as f64 / 1e6).max(1.0)) }
}

/// A folder the user gave: as the remote's sh takes it after ~ is replaced, and as remotes.ini can keep it.
fn dir_ok(d: &str) -> bool {
    !d.is_empty() && !d.chars().any(|c| c == '\'' || c == '\\' || c.is_control())
}

// ---------------------------------------------------------------------------------------------------------------
// The scripts (sh, run there)

/// Waits for the program just started in the background ($!), and stops it when finch closes the connection's input
/// (fd 3: a background program's own standard input is /dev/null). Leaves its exit status in $s.
const WAIT: &str = r#"c=$!
( cat <&3 >/dev/null 2>&1; kill $c 2>/dev/null ) >/dev/null 2>&1 &
w=$!
wait $c; s=$?
kill $w 2>/dev/null
exec 3<&-"#;

/// The look: the folder (~ and relative folders from the home folder), what is in it, the tools, the release's sums.
fn look_script(dir: &str, url: &str) -> String {
    format!(r#"d={d}; u={u}
case $d in "~") d=$HOME ;; "~/"*) d=$HOME/${{d#"~/"}} ;; /*) ;; *) d=$HOME/$d ;; esac
echo "finch:uname=$(uname -sm)"
echo "finch:dir=$d"
echo "finch:home=$HOME"
if [ -e "$d/finch" ]; then echo "finch:installed=$("$d/finch" --version 2>&1 | head -n 1)"; fi
for f in "$d"/finch*.safetensors; do if [ -f "$f" ]; then echo "finch:weights=$(wc -c < "$f" | tr -d ' ') ${{f##*/}}"; fi; done
p=$d; while [ ! -d "$p" ]; do p=$(dirname "$p"); done
if [ -w "$p" ]; then echo "finch:writable=yes"; fi
df -Pk "$p" 2>/dev/null | tail -n 1 | {{ read a b c e r; echo "finch:free=$e"; }}
if command -v sha256sum >/dev/null 2>&1 || command -v shasum >/dev/null 2>&1; then echo "finch:sha=yes"; fi
if command -v curl >/dev/null 2>&1; then echo "finch:fetch=curl"; s=$(curl -q -fsSL {proto} --connect-timeout 15 --max-time 60 "$u/SHA256SUMS" 2>&1)
elif command -v wget >/dev/null 2>&1; then echo "finch:fetch=wget"; s=$(wget -q -T 30 -O - "$u/SHA256SUMS" 2>&1)
else s="no curl or wget there"; false; fi
e=$?
if [ $e = 0 ]; then printf '%s\n' "$s" | sed 's/^/finch:sum=/'; else echo "finch:offline=$(printf '%s\n' "$s" | tail -n 1)"; echo "finch:status=$e"; fi
exit 0"#, d = sh_quote(dir), u = sh_quote(url), proto = https_only(url))
}

/// The file at $p checked (SHA-256), then put in place: the program (made runnable, run once) or a weights file.
fn place(sum: &str, file: &str, program: bool) -> String {
    let check = format!(r#"h=$( {{ sha256sum "$p" 2>/dev/null || shasum -a 256 "$p"; }} | cut -d ' ' -f 1 )
if [ "$h" != {sum} ]; then rm -f "$p"; echo "finch:error={file} is not the expected file (its SHA-256 is $h, not {sum}): not installed"; exit 1; fi"#,
                        sum = sh_quote(sum), file = file);
    if program {
        format!(r#"{check}
chmod 755 "$p" || {{ rm -f "$p"; exit 1; }}
v=$("$p" --version 2>&1 | head -n 1)
if [ "$v" != {want} ]; then rm -f "$p"; echo "finch:error=the program does not run there: $v"; exit 1; fi
mv -f "$p" "$d/finch" || {{ rm -f "$p"; exit 1; }}
echo "finch:installed=$v""#, want = sh_quote(&format!("finch {VERSION}")))
    } else {
        format!(r#"{check}
mv -f "$p" "$d"/{f} || {{ rm -f "$p"; exit 1; }}
echo "finch:placed={file}""#, f = sh_quote(file))
    }
}

/// The start of a step that writes into the folder: the folder made, an earlier setup's leftovers removed, $p the
/// temporary name.
fn into(dir: &str) -> String {
    format!(r#"d={d}
mkdir -p "$d" || exit 1
rm -f "$d"/.finch-setup.*
p="$d/.finch-setup.$$""#, d = sh_quote(dir))
}

/// The program downloaded there and installed.
fn fetch_program_script(dir: &str, url: &str, sum: &str) -> String {
    format!(r#"{into}
u={u}
exec 3<&0
if command -v curl >/dev/null 2>&1; then curl -q -fsSL {proto} --retry 3 -o "$p" "$u" 3<&- &
else wget -q -O "$p" "$u" 3<&- & fi
{WAIT}
if [ $s != 0 ]; then rm -f "$p"; echo "finch:error=could not download $u there (exit status $s)"; exit 1; fi
{place}"#, into = into(dir), u = sh_quote(url), proto = https_only(url), place = place(sum, "the program", true))
}

/// A file received on the standard input (all of it, `bytes`) and installed: the program, or weights named `file`.
fn receive_script(dir: &str, file: &str, bytes: u64, sum: &str, program: bool) -> String {
    format!(r#"{into}
cat > "$p" || {{ rm -f "$p"; exit 1; }}
n=$(wc -c < "$p" | tr -d ' ')
if [ "$n" != {bytes} ]; then rm -f "$p"; echo "finch:error=$n of {bytes} bytes arrived (the connection broke?): not installed"; exit 1; fi
{place}"#, into = into(dir), place = place(sum, if program { "the program" } else { file }, program))
}

/// The weights downloaded there by the finch installed there (finch download: resumes, checks).
fn download_script(dir: &str, models: &[&str]) -> String {
    format!(r#"d={d}
exec 3<&0
"$d/finch" download {m} --to "$d" 3<&- &
{WAIT}
exit $s"#, d = sh_quote(dir), m = models.join(" "))
}

// ---------------------------------------------------------------------------------------------------------------
// Running a step

/// Each line of a reader (bytes, not necessarily UTF-8), without its line end.
fn each_line(r: impl Read, mut f: impl FnMut(String)) {
    let mut rd = BufReader::new(r);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match rd.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => return,
            Ok(_) => {
                while buf.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
                    buf.pop();
                }
                f(String::from_utf8_lossy(&buf).into_owned());
            }
        }
    }
}

/// One step: `script` run there, then `data` (a file and its size) sent after it, else nothing until the script
/// ends. Returns its "finch:" answers, or what went wrong.
fn step(r: &Remote, script: &str, data: Option<(&Path, u64)>) -> Result<Vec<(String, String)>, String> {
    let mut cmd = Command::new(remote::ssh_program());
    cmd.arg("-T").args(remote::SSH_OPTIONS).arg(&r.ssh).arg(RUN).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    remote::die_with_us(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| format!("cannot run {}: {e} (finch needs an ssh client)", remote::ssh_program()))?;
    remote::die_with_us_child(&child);
    let (mut stdin, stdout, stderr) = (child.stdin.take().unwrap(), child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let said = Arc::new(Mutex::new(Vec::<String>::new())); // what was shown: for a failure's message
    let show = {
        let (said, name) = (said.clone(), r.name.clone());
        move |line: String| {
            if line.trim().is_empty() || line.contains("Warning: Permanently added") {
                return;
            }
            eprintln!("  {name}: {}", line.trim_end());
            said.lock().unwrap_or_else(|e| e.into_inner()).push(line);
        }
    };
    let show2 = show.clone();
    let errors = std::thread::spawn(move || each_line(stderr, show2));
    let answers = std::thread::spawn(move || {
        let mut answers = Vec::new();
        each_line(stdout, |line| match line.strip_prefix("finch:").and_then(|l| l.split_once('=')) {
            Some((k, v)) => answers.push((k.to_string(), v.to_string())),
            None => show(line),
        });
        answers
    });
    let mut sent = stdin.write_all(format!("{}\n{script}", script.len()).as_bytes());
    let answers = match data {
        Some((path, bytes)) => {
            sent = sent.and_then(|_| send(&mut stdin, path, bytes));
            drop(stdin); // the end of the file
            answers.join().unwrap_or_default()
        }
        None => {
            let a = answers.join().unwrap_or_default();
            drop(stdin); // only now: closed early, it would stop the script's download
            a
        }
    };
    let status = child.wait().map_err(|e| e.to_string())?;
    let _ = errors.join();
    if let Some((_, e)) = answers.iter().find(|a| a.0 == "error") {
        return Err(format!("{}: {e}", r.name));
    }
    if status.success() && sent.is_ok() {
        return Ok(answers);
    }
    let said = said.lock().unwrap_or_else(|e| e.into_inner());
    let last = said.last().map_or(String::new(), |l| l.trim().trim_end_matches('.').to_string());
    let hint = if last.contains("ermission denied") || last.contains("Host key verification failed") {
        format!("; check that ssh {} works without a password (a key)", r.ssh)
    } else if status.code() == Some(255) {
        format!("; check that ssh {} works", r.ssh)
    } else {
        String::new()
    };
    let what = if status.code() == Some(255) { "ssh failed".to_string() } else { format!("a step failed there ({status})") };
    Err(if last.is_empty() { format!("{}: {what}{hint}", r.name) } else { format!("{}: {what}: {last}{hint}", r.name) })
}

/// A file on ssh's standard input, as it is, with its progress at a terminal.
fn send(to: &mut impl Write, path: &Path, bytes: u64) -> std::io::Result<()> {
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 1 << 20];
    let (mut done, mut shown) = (0u64, 0u64);
    let tty = std::io::stderr().is_terminal() && bytes > 50_000_000;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        to.write_all(&buf[..n])?;
        done += n as u64;
        if tty && (done - shown > bytes / 100 || done == bytes) {
            shown = done;
            eprint!("\r  sent {} of {}  ", size(done), size(bytes));
        }
    }
    if tty {
        eprintln!();
    }
    to.flush()
}

// ---------------------------------------------------------------------------------------------------------------
// finch remote setup

/// What the look found there.
#[derive(Debug, Default, PartialEq)]
struct Look {
    uname: String,
    dir: String,                 // the folder, from /
    home: String,                // the home folder there
    installed: Option<String>,   // what DIR/finch --version said
    weights: Vec<(u64, String)>, // finch*.safetensors in the folder
    writable: bool,              // the folder, or the nearest one above it that exists
    free: Option<u64>,           // bytes free there
    sha: bool,                   // sha256sum or shasum
    fetch: Option<String>,       // curl or wget
    sums: Vec<(String, String)>, // the release's SHA256SUMS, fetched there
    offline: Option<String>,     // why that failed
    answered: bool,              // but a server answered (an HTTP error: curl 22, wget 8): it reaches the internet
}

fn read_look(answers: &[(String, String)]) -> Look {
    let mut l = Look::default();
    let mut sums = Vec::new();
    for (k, v) in answers {
        match k.as_str() {
            "uname" => l.uname = v.trim().to_string(),
            "dir" => l.dir = v.clone(),
            "home" => l.home = v.clone(),
            "installed" => l.installed = Some(v.trim().to_string()),
            "weights" => l.weights.extend(v.split_once(' ').and_then(|(n, f)| Some((n.parse().ok()?, f.to_string())))),
            "writable" => l.writable = true,
            "free" => l.free = v.trim().parse::<u64>().ok().map(|k| k * 1024),
            "sha" => l.sha = true,
            "fetch" => l.fetch = Some(v.clone()),
            "sum" => sums.push(v.clone()),
            "status" => l.answered = matches!((l.fetch.as_deref(), v.trim()), (Some("curl"), "22") | (Some("wget"), "8")),
            "offline" => l.offline = Some(if v.trim().is_empty() { "could not download SHA256SUMS".into() } else { v.trim().to_string() }),
            _ => {}
        }
    }
    l.sums = parse_sums(&sums);
    l
}

fn look_at(r: &Remote, dir: &str, url: &str) -> Look {
    let l = step(r, &look_script(dir, url), None).map(|a| read_look(&a)).unwrap_or_else(|e| crate::fail(&e));
    if l.uname.is_empty() || l.dir.is_empty() {
        crate::fail(&format!("{}: no answer from sh there (is its shell a usual one?)", r.name));
    }
    l
}

/// How a weights file gets there.
#[derive(Debug, PartialEq)]
enum Get {
    There,          // in the folder already
    Download,       // finch download there
    Send(PathBuf),  // this computer's file
    Missing,        // neither
}

/// Writes `home = DIR` into the section of `name` (replacing a home line there; after its last key line otherwise),
/// the rest of the file as it was.
fn set_home(text: &str, name: &str, dir: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let (mut inside, mut at) = (false, None);
    for line in text.lines() {
        let t = line.trim();
        if let Some(n) = t.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            inside = n.trim() == name;
            if inside {
                at = Some(out.len() + 1);
            }
        } else if inside && t.split_once('=').is_some_and(|(k, _)| k.trim() == "home") {
            continue;
        } else if inside && !t.is_empty() && !t.starts_with('#') && !t.starts_with(';') {
            at = Some(out.len() + 1);
        }
        out.push(line.to_string());
    }
    let line = format!("home = {dir}");
    match at {
        Some(i) => out.insert(i, line),
        None => out.push(line),
    }
    out.join("\n") + "\n"
}

/// Downloads `url` into `to` on this computer (curl, as finch download does; Windows has curl.exe).
fn fetch_here(url: &str, to: &Path) -> Result<(), String> {
    let mut curl = Command::new(if cfg!(windows) { "curl.exe" } else { "curl" });
    curl.args(["-q", "-fsSL", "--retry", "3"]);
    if url.starts_with("https://") {
        curl.args(["--proto", "=https", "--proto-redir", "=https", "--tlsv1.2"]);
    }
    curl.arg("-o").arg(to).arg("--").arg(url);
    remote::die_with_us(&mut curl);
    match curl.status() {
        Err(_) => Err(format!("curl not found on this computer, to download {url}")),
        Ok(s) if !s.success() => Err(format!("could not download {url} on this computer (curl: {s})")),
        Ok(_) => Ok(()),
    }
}

/// This computer's copy of a weights file (by name and size), where finch looks for weights.
fn weights_here(file: &str, bytes: u64) -> Option<PathBuf> {
    crate::download::model_dirs().into_iter().map(|d| d.join(file)).find(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() == bytes))
}

/// The end of the input at a question (or a refused plan): nothing was changed.
fn stopped() -> ! {
    crate::fail("stopped: nothing changed")
}

/// A question at the terminal, its default in brackets (Enter takes it); None at the end of the input.
fn ask(q: &str, default: &str) -> Option<String> {
    if default.is_empty() { eprint!("{q}: ") } else { eprint!("{q} [{default}]: ") }
    let _ = std::io::stderr().flush();
    let mut a = String::new();
    match std::io::stdin().read_line(&mut a) {
        Ok(0) | Err(_) => {
            eprintln!();
            None
        }
        Ok(_) => Some(if a.trim().is_empty() { default.to_string() } else { a.trim().to_string() }),
    }
}

/// A yes-or-no question; None at the end of the input.
fn yes_no(q: &str, default: bool) -> Option<bool> {
    loop {
        let a = ask(q, if default { "Y/n" } else { "y/N" })?.to_lowercase();
        match a.as_str() {
            "y/n" => return Some(default),
            "y" | "yes" => return Some(true),
            "n" | "no" => return Some(false),
            _ => eprintln!("  y or n, please"),
        }
    }
}

/// A folder as the user may give it: from / or from the home folder (~), and nothing remotes.ini cannot keep.
fn full_dir(d: &str) -> bool {
    dir_ok(d) && (d.starts_with('/') || d == "~" || d.starts_with("~/"))
}

/// What is wrong with the folder the look found, if anything (the user may choose another).
fn folder_problem(look: &Look) -> Option<String> {
    if !remote::home_ok(&look.dir) {
        Some(format!("{}: a folder without ' or \\, please", look.dir))
    } else if !look.writable {
        Some(format!("{}: cannot be written (nor made) there", look.dir))
    } else {
        None
    }
}

/// The folder question, asked until the answer is a folder finch can use; returns its look.
fn choose_folder(r: &Remote, mut look: Look, url: &str) -> Look {
    let mut answer = look.dir.clone();
    loop {
        let free = look.free.map_or(String::new(), |f| format!(" ({} free)", size(f)));
        let a = ask(&format!("Folder on {} for finch and its weights{free}", r.name), &look.dir).unwrap_or_else(|| stopped());
        if !full_dir(&a) {
            eprintln!("  a full path, please (/... or ~/...), without ' or \\");
            continue;
        }
        if a != answer && a != look.dir {
            answer = a;
            look = look_at(r, &answer, url);
        }
        if let Some(p) = folder_problem(&look) {
            eprintln!("  {p}: choose another");
            continue;
        }
        let home = look.home.trim_end_matches('/');
        let in_home = !home.is_empty() && (look.dir == home || look.dir.starts_with(&format!("{home}/")));
        if in_home && look.free.is_some_and(|f| f < 10_000_000_000) {
            eprintln!("  this is in your home folder, with {} free (and home folders often have a small quota)", size(look.free.unwrap()));
            if !yes_no("  Use it anyway?", false).unwrap_or_else(|| stopped()) {
                continue;
            }
        }
        return look;
    }
}

/// The weights question: a numbered choice, those in the folder already marked.
fn choose_models(look: &Look) -> Vec<&'static str> {
    let m = &crate::download::MODELS;
    let mark = |k: usize| if look.weights.iter().any(|w| w.1 == m[k].1 && w.0 == m[k].2) { "  (installed)" } else { "" };
    eprintln!("Weights to install there:");
    eprintln!("  1) 650M  {}{}", size(m[0].2), mark(0));
    eprintln!("  2) 3B    {}{}", size(m[1].2), mark(1));
    eprintln!("  3) both  {}", size(m[0].2 + m[1].2));
    eprintln!("  4) none");
    loop {
        match ask("Choice", "1").unwrap_or_else(|| stopped()).to_lowercase().as_str() {
            "1" | "650m" => return vec!["650m"],
            "2" | "3b" => return vec!["3b"],
            "3" | "both" | "all" => return vec!["650m", "3b"],
            "4" | "none" => return vec![],
            _ => eprintln!("  1, 2, 3 or 4, please"),
        }
    }
}

pub fn main(argv: &[String]) {
    let fail = |m: &str| -> ! { crate::fail(m) };
    let (mut name, mut dir, mut yes, mut copy, mut test) = (None::<String>, None::<String>, false, false, None::<bool>);
    let mut models: Option<Vec<&str>> = None;
    let mut file: Option<PathBuf> = None;
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().unwrap_or_else(|| fail(&format!("{a} needs a value")));
        match a.as_str() {
            "--dir" => dir = Some(value()),
            "--model" => models = Some(match value().to_lowercase().as_str() {
                "650m" => vec!["650m"],
                "3b" => vec!["3b"],
                "all" | "both" => vec!["650m", "3b"],
                "none" => vec![],
                m => fail(&format!("--model {m}: 650m, 3b, all or none")),
            }),
            "--weights" => file = Some(PathBuf::from(value())),
            "--yes" | "-y" => yes = true,
            "--copy" => copy = true,
            "--no-test" => test = Some(false),
            "-h" | "--help" => {
                println!("{}", remote::REMOTE_HELP);
                return;
            }
            o if o.starts_with('-') => fail(&format!("remote setup: unknown option {o} (finch remote --help)")),
            n if name.is_none() => name = Some(n.to_string()),
            n => fail(&format!("remote setup: unexpected {n}")),
        }
    }
    let Some(name) = name else { fail("usage: finch remote setup NAME [--dir DIR] [--model 650m|3b|all|none] [--copy] [--weights FILE] [--yes] [--no-test]") };
    let path = remote::config_path().unwrap_or_else(|| fail("no folder for remotes.ini: set FINCH_HOME"));
    let r = remote::load().unwrap_or_else(|e| fail(&e)).into_iter().find(|r| r.name == name)
        .unwrap_or_else(|| fail(&format!("no remote {name} (finch remote list); first: finch remote add {name} DESTINATION [COMMAND]")));
    if let Some(d) = dir.as_deref().filter(|d| !full_dir(d)) {
        fail(&format!("--dir {d}: a full path (/... or ~/...) without ' or \\"));
    }
    // without a terminal, every answer that has no default must be given
    let tty = std::io::stdin().is_terminal();
    if !tty && dir.is_none() && r.home.is_none() {
        fail("not at a terminal: give the folder on the remote with --dir (e.g. --dir /project/me/finch)");
    }
    if !tty && !yes {
        fail("not at a terminal: add --yes to go ahead without the final question");
    }
    // the weights file to send, if one was given
    let given = file.map(|f| {
        let n = f.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        if !(n.starts_with("finch") && n.ends_with(".safetensors")) || !dir_ok(&n) {
            fail(&format!("--weights {}: a finch*.safetensors file (finch looks for those)", f.display()));
        }
        let bytes = std::fs::metadata(&f).map(|m| m.len()).unwrap_or_else(|e| fail(&format!("{}: {e}", f.display())));
        (f, n, bytes)
    });
    let url = release_url();

    // the questions: the folder, the weights (again with another folder when that one has too little space)
    eprintln!("looking at {} (ssh {}) ...", r.name, r.ssh);
    let start = dir.clone().or(r.home.clone()).unwrap_or_else(|| DEFAULT_DIR.to_string());
    let mut look = look_at(&r, &start, &url);
    let Some(asset) = asset_for(&look.uname) else {
        fail(&format!("{} is {}: finch has programs for Linux x86_64 and macOS (arm64, x86_64) only", r.name, look.uname))
    };
    if !look.sha {
        fail(&format!("{} has neither sha256sum nor shasum, which finch needs to check what it installs", r.name));
    }
    let ask_dir = dir.is_none() && tty;
    let online = look.offline.is_none() && look.fetch.is_some(); // it has the release
    let reach = online || look.answered; // it can download (the weights from Hugging Face)
    let want = format!("finch {VERSION}");
    let (d, have_program, gets) = loop {
        if ask_dir {
            look = choose_folder(&r, look, &url);
        } else if let Some(p) = folder_problem(&look) {
            fail(&format!("{}: {p}: choose another folder with --dir", r.name));
        }
        let d = look.dir.trim_end_matches('/').to_string();
        let d = if d.is_empty() { "/".to_string() } else { d };
        let chosen = match (&models, &given) {
            (Some(m), _) => m.clone(),
            (None, None) if tty => choose_models(&look),
            _ => vec!["650m"],
        };
        let have_program = look.installed.as_deref() == Some(want.as_str());
        let mut gets: Vec<(String, u64, Get)> = Vec::new();
        let there = |file: &str, bytes: u64| look.weights.iter().any(|w| w.1 == file && w.0 == bytes);
        if let Some((f, n, bytes)) = &given {
            gets.push((n.clone(), *bytes, if there(n, *bytes) { Get::There } else { Get::Send(f.clone()) }));
        } else {
            for m in &chosen {
                let (_, file, bytes, _) = *crate::download::MODELS.iter().find(|x| x.0 == *m).unwrap();
                let get = if there(file, bytes) {
                    Get::There
                } else {
                    match (weights_here(file, bytes), reach) {
                        (Some(p), false) => Get::Send(p),
                        (Some(p), true) if copy => Get::Send(p),
                        (_, true) => Get::Download,
                        (None, false) => Get::Missing,
                    }
                };
                gets.push((file.to_string(), bytes, get));
            }
        }
        let new_bytes: u64 = if have_program { 0 } else { PROGRAM_BYTES }
            + gets.iter().filter(|g| matches!(g.2, Get::Download | Get::Send(_))).map(|g| g.1).sum::<u64>();
        match look.free.filter(|&f| new_bytes > 0 && f < new_bytes + 50_000_000) {
            Some(free) if ask_dir => eprintln!("  {d} has {} free, and that needs {}: choose another folder", size(free), size(new_bytes)),
            Some(free) => fail(&format!("{}: {d} has {} free, and finch needs {}: choose another folder with --dir", r.name, size(free), size(new_bytes))),
            None => break (d, have_program, gets),
        }
    };
    let nothing = have_program && gets.iter().all(|g| g.2 == Get::There);
    // no internet there: send from here instead? (asked only when something would be sent)
    let sends = !have_program && !online || gets.iter().any(|g| matches!(g.2, Get::Send(_)) && !copy);
    if !online && !copy && sends && tty {
        let why = look.offline.as_deref().unwrap_or("no curl or wget");
        let what = if gets.iter().any(|g| matches!(g.2, Get::Send(_))) { "the program and this computer's weights" } else { "the program" };
        eprintln!("{} cannot download finch's release ({why}).", r.name);
        if !yes_no(&format!("Send {what} from this computer over ssh instead?"), true).unwrap_or_else(|| stopped()) {
            stopped();
        }
    }
    let program_there = online && !copy;
    let tmp = std::env::temp_dir().join(format!("finch-setup-{}", std::process::id()));
    let mut sum = String::new();
    if !have_program {
        let sums = if program_there {
            look.sums.clone()
        } else {
            let _ = std::fs::create_dir_all(&tmp);
            let at = tmp.join("SHA256SUMS");
            let got = fetch_here(&format!("{url}/SHA256SUMS"), &at).and_then(|_| std::fs::read_to_string(&at).map_err(|e| e.to_string()));
            match got {
                Ok(t) => parse_sums(&t.lines().map(str::to_string).collect::<Vec<_>>()),
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&tmp);
                    let there = look.offline.as_ref().map_or(String::new(), |o| format!("; nor there: {o}"));
                    fail(&format!("no programs of finch {VERSION} at {url} ({e}{there}): is this version released? FINCH_RELEASE_URL can name another folder with them"));
                }
            }
        };
        sum = sums.iter().find(|s| s.1 == asset).map(|s| s.0.clone())
            .unwrap_or_else(|| fail(&format!("{url}/SHA256SUMS lists no {asset}: no program of finch {VERSION} for {}", look.uname)));
    }

    // the plan, and the last question
    let fetch = look.fetch.as_deref().unwrap_or("no curl or wget");
    eprintln!("The plan for {}:", r.name);
    eprintln!("  computer  {} (ssh {}): {}, {}{}", r.name, r.ssh, look.uname, fetch,
              if online {
                  ", reaches the release".to_string()
              } else if look.answered {
                  format!(", does not find the release ({})", look.offline.as_deref().unwrap_or(""))
              } else {
                  format!(", cannot reach the release ({}): no internet there?", look.offline.as_deref().unwrap_or("no curl or wget"))
              });
    eprintln!("  folder    {d}{}", look.free.map_or(String::new(), |f| format!(" ({} free)", size(f))));
    if have_program {
        eprintln!("  program   {want}: there already");
    } else {
        let from = if program_there { "downloaded there" } else { "downloaded here and sent over ssh" };
        let old = look.installed.as_ref().map_or(String::new(), |v| format!("; replaces {v}"));
        eprintln!("  program   {want} ({asset}, about {}) from {url}, {from}, checked against SHA256SUMS{old}", size(PROGRAM_BYTES));
    }
    for (file, bytes, get) in &gets {
        let how = match get {
            Get::There => "there already".to_string(),
            Get::Download => "downloaded there from Hugging Face (finch download, which checks it)".to_string(),
            Get::Send(p) => format!("sent from this computer ({}), then checked", p.display()),
            Get::Missing => format!("{} cannot download it (no internet there?) and this computer does not have it: not installed", r.name),
        };
        eprintln!("  weights   {file} ({}): {how}", size(*bytes));
    }
    if gets.is_empty() {
        eprintln!("  weights   none");
    }
    let mut with = r.clone();
    with.home = Some(d.clone());
    eprintln!("  remote    home = {d} in {}: the command runs {}", path.display(), remote::command_line(&with));
    if !yes && !nothing && !yes_no("Go ahead?", true).unwrap_or(false) {
        let _ = std::fs::remove_dir_all(&tmp);
        stopped();
    }

    // the program
    if !have_program {
        if program_there {
            eprintln!("downloading {asset} there ...");
            step(&r, &fetch_program_script(&d, &format!("{url}/{asset}"), &sum), None).unwrap_or_else(|e| fail(&e));
        } else {
            eprintln!("downloading {asset} here ...");
            let p = tmp.join(asset);
            let got = fetch_here(&format!("{url}/{asset}"), &p).and_then(|_| crate::download::sha256_file(&p).map_err(|e| e.to_string()));
            match got {
                Ok(h) if h == sum => {}
                Ok(h) => {
                    let _ = std::fs::remove_dir_all(&tmp);
                    fail(&format!("{asset} downloaded here is not the expected file (its SHA-256 is {h}, not {sum} from SHA256SUMS): not sent"));
                }
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&tmp);
                    fail(&e);
                }
            }
            let bytes = std::fs::metadata(&p).map_or(0, |m| m.len());
            eprintln!("sending it to {} ({}) ...", r.name, size(bytes));
            let done = step(&r, &receive_script(&d, "finch", bytes, &sum, true), Some((&p, bytes)));
            let _ = std::fs::remove_dir_all(&tmp);
            done.unwrap_or_else(|e| fail(&e));
        }
        eprintln!("{want} is in {d}");
    }
    let _ = std::fs::remove_dir_all(&tmp);
    // the weights
    let download: Vec<&str> = gets.iter().filter(|g| g.2 == Get::Download)
        .filter_map(|g| crate::download::MODELS.iter().find(|m| m.1 == g.0).map(|m| m.0)).collect();
    if !download.is_empty() {
        eprintln!("downloading the weights there (finch download {}) ...", download.join(" "));
        step(&r, &download_script(&d, &download), None).unwrap_or_else(|e| {
            fail(&format!("{e}; run finch remote setup {} again to resume (or --copy: send this computer's weights)", r.name))
        });
    }
    for (file, bytes, get) in &gets {
        if let Get::Send(p) = get {
            eprintln!("checking {} here ...", p.display());
            let h = crate::download::sha256_file(p).unwrap_or_else(|e| fail(&format!("{}: {e}", p.display())));
            eprintln!("sending {file} to {} ({}) ...", r.name, size(*bytes));
            step(&r, &receive_script(&d, file, *bytes, &h, false), Some((p, *bytes))).unwrap_or_else(|e| fail(&e));
        }
    }

    // the remote uses it
    if r.home.as_deref() != Some(d.as_str()) {
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| fail(&format!("{}: {e}", path.display())));
        std::fs::write(&path, set_home(&text, &r.name, &d)).unwrap_or_else(|e| fail(&format!("{}: {e}", path.display())));
        eprintln!("{}: home = {d} (in {})", r.name, path.display());
    }
    if remote::command_line(&with) == with.command {
        eprintln!("note: the command of {} ({}) does not run a bare `finch serve`, so it does not use {d}/finch; to use it, remove the remote and add it again with finch serve in its command",
                  r.name, with.command);
    }
    if nothing {
        eprintln!("{want} and its weights were there already: nothing to install");
    }
    if let Some((file, _, _)) = gets.iter().find(|g| g.2 == Get::Missing) {
        fail(&format!("{} cannot download (no internet there?), and {file} is not on this computer: download it here (finch download), then run finch remote setup {} again",
                      r.name, r.name));
    }
    // the test: asked at a terminal (it starts the command: on a cluster, a job that may wait in the queue)
    let test = test.unwrap_or_else(|| !tty || yes_no("Run a test now? (it starts the command there; a cluster job may wait in the queue)", true).unwrap_or(false));
    if !test {
        println!("set up; try it: finch remote test {}", r.name);
        return;
    }
    std::process::exit(if remote::test(&with) { 0 } else { 1 });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn assets_and_quoting() {
        assert_eq!(asset_for("Linux x86_64"), Some("finch-linux-x86_64"));
        assert_eq!(asset_for("Darwin arm64\n"), Some("finch-macos-arm64"));
        assert_eq!(asset_for("Linux aarch64"), None);
        assert_eq!(asset_for("CYGWIN_NT-10.0 x86_64"), None);
        assert_eq!(sh_quote("/a b/it's"), "'/a b/it'\\''s'");
        assert!(dir_ok("~/proj/my finch") && !dir_ok("a'b") && !dir_ok("a\\b") && !dir_ok("a\nb") && !dir_ok(""));
        assert_eq!(https_only("https://github.com/x"), "--proto =https --proto-redir =https");
        assert_eq!(https_only("file:///tmp/r"), "");
        // the remote command: one line that any login shell passes on as it is (no newline, no \ or ! for csh/fish)
        assert!(!RUN.contains('\n') && !RUN.contains('\\') && !RUN.contains('!'));
    }
    #[test]
    fn reads_sums_and_the_look() {
        let h = "a".repeat(64);
        let sums = parse_sums(&[format!("{h}  finch-linux-x86_64"), format!("{} *finch-windows-x86_64.exe", "B".repeat(64)), "junk".into(), "abc  x".into()]);
        assert_eq!(sums, vec![(h.clone(), "finch-linux-x86_64".into()), ("b".repeat(64), "finch-windows-x86_64.exe".into())]);
        let a = |k: &str, v: &str| (k.to_string(), v.to_string());
        let l = read_look(&[a("uname", "Linux x86_64"), a("dir", "/proj/my finch"), a("installed", "finch 0.8.0"),
                            a("weights", "685046712 finch-650m.safetensors"), a("writable", "yes"), a("free", "1000"), a("sha", "yes"),
                            a("fetch", "curl"), a("sum", &format!("{h}  finch-linux-x86_64")), a("junk", "x")]);
        assert_eq!(l.dir, "/proj/my finch");
        assert_eq!(l.installed.as_deref(), Some("finch 0.8.0"));
        assert_eq!(l.weights, vec![(685046712, "finch-650m.safetensors".to_string())]);
        assert_eq!(l.free, Some(1024 * 1000));
        assert!(l.writable && l.sha && l.offline.is_none());
        assert_eq!(l.sums.len(), 1);
        let l = read_look(&[a("fetch", "curl"), a("offline", "curl: (6) Could not resolve host"), a("status", "6")]);
        assert_eq!(l.offline.as_deref(), Some("curl: (6) Could not resolve host"));
        assert!(!l.answered);
        assert!(read_look(&[a("fetch", "curl"), a("offline", "curl: (22) The requested URL returned error: 404"), a("status", "22")]).answered);
    }
    #[test]
    fn writes_home_into_its_section() {
        let t = "# remotes\n[a]\nssh = x\n\n[b]\nssh = y\ncommand = finch serve\n# note\n\n[c]\nssh = z\n";
        let out = set_home(t, "b", "/p/f");
        assert_eq!(out, "# remotes\n[a]\nssh = x\n\n[b]\nssh = y\ncommand = finch serve\nhome = /p/f\n# note\n\n[c]\nssh = z\n");
        assert_eq!(set_home(&out, "b", "/q"), out.replace("/p/f", "/q")); // replaced, not added
        assert_eq!(set_home("[c]\nssh = z", "c", "/h"), "[c]\nssh = z\nhome = /h\n");
        let l = remote::parse_config(&set_home(t, "c", "/h")).unwrap();
        assert_eq!(l[2].home.as_deref(), Some("/h"));
        assert_eq!(l[1].home, None);
    }
    #[test]
    fn scripts_quote_their_values() {
        let s = look_script("~/my 'dir'", "https://e.org/r");
        assert!(s.starts_with("d='~/my '\\''dir'\\'''; u='https://e.org/r'\n"), "{s}");
        assert!(s.contains("--proto =https"));
        let s = receive_script("/a b", "finch-x.safetensors", 12, &"c".repeat(64), false);
        assert!(s.contains("d='/a b'") && s.contains("!= 12 ]") && s.contains("\"$d\"/'finch-x.safetensors'"), "{s}");
        let s = fetch_program_script("/a", "file:///r/finch-linux-x86_64", "d");
        assert!(s.contains(&format!("!= 'finch {VERSION}' ]")) && !s.contains("--proto"), "{s}");
    }
}
