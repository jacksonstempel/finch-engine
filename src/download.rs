//! Where weights files live, and `finch download`: the weights from the public Hugging Face repository, through curl
//! (finch has no HTTPS of its own; curl comes with Windows 10 and 11 and with nearly every Linux), checked against
//! their SHA-256 before they are used.
use std::path::{Path, PathBuf};
use std::process::Command;

/// The repository and the revision the files are pinned to (their checksums below belong to it).
const REPO: &str = "https://huggingface.co/ut-ornl-cmb/finch-engine/resolve/5ac8eec782ddfb716bb1459b4edf118bba27a814";

/// name, file, bytes, SHA-256
pub(crate) const MODELS: [(&str, &str, u64, &str); 2] = [
    ("650m", "finch-650m.safetensors", 685_046_712, "bc37198a88d63c9166011339b8b507dd2b6aafbb069de8e14ddd7420ec98fcfc"),
    ("3b", "finch-3b.safetensors", 2_885_151_176, "71fe564b198fb18216fb13cb072bc3340d7abc6260ef18fce310f769058b6280"),
];

/// The folder `finch download` puts weights in, searched after the program's folder and the current one: FINCH_HOME
/// if set, else the user's data folder (Windows: %LOCALAPPDATA%\finch; macOS: ~/Library/Application Support/finch;
/// elsewhere $XDG_DATA_HOME/finch or ~/.local/share/finch).
pub fn data_dir() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(d) = var("FINCH_HOME") {
        return Some(d);
    }
    if cfg!(windows) {
        return var("LOCALAPPDATA").map(|d| d.join("finch"));
    }
    if cfg!(target_os = "macos") {
        return var("XDG_DATA_HOME")
            .or_else(|| var("HOME").map(|h| h.join("Library").join("Application Support")))
            .map(|d| d.join("finch"));
    }
    var("XDG_DATA_HOME").or_else(|| var("HOME").map(|h| h.join(".local").join("share"))).map(|d| d.join("finch"))
}

/// Where weights files are looked for, in order: next to the program, the current folder, the data folder.
pub fn model_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        dirs.push(d);
    }
    dirs.push(PathBuf::from("."));
    dirs.extend(data_dir());
    dirs
}

/// Appends a file-name suffix (e.g. `".partial"`, `".ckpt"`) preserving the full OS path.
pub fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// `finch download [650m|3b|all ...] [--to DIR]` (default: 650m into the data folder).
pub fn download(args: &[String]) {
    let mut names = Vec::new();
    let mut to: Option<PathBuf> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--to" => to = Some(PathBuf::from(it.next().unwrap_or_else(|| crate::fail("--to needs a folder")))),
            "all" => names.extend(MODELS.iter().map(|m| m.0)),
            n => names.push(MODELS.iter().find(|m| m.0.eq_ignore_ascii_case(n)).map(|m| m.0)
                .unwrap_or_else(|| crate::fail(&format!("download: unknown model {n} (650m, 3b or all)")))),
        }
    }
    if names.is_empty() {
        names.push("650m");
    }
    names.dedup();
    let dir = to.or_else(data_dir).unwrap_or_else(|| crate::fail("download: no folder for the weights: give --to DIR or set FINCH_HOME"));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| crate::fail(&format!("{}: {e}", dir.display())));
    for name in names {
        let (_, file, bytes, sum) = *MODELS.iter().find(|m| m.0 == name).unwrap();
        let path = dir.join(file);
        let url = format!("{REPO}/{file}");
        if std::fs::metadata(&path).is_ok_and(|m| m.len() == bytes) {
            eprintln!("{file}: already in {}, checking it", dir.display());
            if sha256_file(&path).is_ok_and(|s| s == sum) {
                println!("{}", path.display());
                continue;
            }
            eprintln!("{file}: not the expected file; downloading it again");
        }
        let partial = with_suffix(&path, ".partial");
        if std::fs::symlink_metadata(&partial).is_ok_and(|m| m.file_type().is_symlink()) {
            let _ = std::fs::remove_file(&partial);
        }
        let existing = std::fs::metadata(&partial).map_or(0, |m| m.len());
        if existing > bytes {
            let _ = std::fs::remove_file(&partial);
        }
        if existing != bytes {
            eprintln!("{file} ({:.1} GB) -> {}", bytes as f64 / 1e9, dir.display());
            use std::io::IsTerminal;
            let mut curl = Command::new(if cfg!(windows) { "curl.exe" } else { "curl" });
            curl.args(["-q", "-fL", "--proto", "=https", "--proto-redir", "=https", "--tlsv1.2", "--retry", "3", "-C", "-", "-o"]).arg(&partial);
            curl.arg(if std::io::stderr().is_terminal() { "-#" } else { "-sS" });
            curl.arg("--").arg(&url);
            crate::remote::die_with_us(&mut curl); // killed with finch (finch remote setup stops a download there so)
            match curl.status() {
                Err(_) => crate::fail(&format!("download: curl not found; download {url} with a browser into {}", dir.display())),
                Ok(s) if !s.success() => crate::fail(&format!("download: curl failed for {url} ({s}); run finch download again to resume")),
                Ok(_) => {}
            }
        }
        let got = std::fs::metadata(&partial).map_or(0, |m| m.len());
        if got > bytes {
            let _ = std::fs::remove_file(&partial);
            crate::fail(&format!("download: {file} is {got} bytes, not {bytes}; removed corrupt partial file, run finch download again"));
        }
        if got != bytes {
            crate::fail(&format!("download: {file} is {got} bytes, not {bytes}; run finch download again to resume"));
        }
        eprintln!("{file}: checking it");
        match sha256_file(&partial) {
            Ok(s) if s == sum => {}
            Ok(_) => {
                let _ = std::fs::remove_file(&partial);
                crate::fail(&format!("download: {file} is not the expected file (SHA-256 differs); removed it, try again"));
            }
            Err(e) => crate::fail(&format!("{}: {e}", partial.display())),
        }
        std::fs::rename(&partial, &path).unwrap_or_else(|e| crate::fail(&format!("{}: {e}", path.display())));
        println!("{}", path.display());
    }
}

/// The SHA-256 of a file, in hex.
pub(crate) fn sha256_file(path: &Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finish().iter().map(|b| format!("{b:02x}")).collect())
}

/// SHA-256 (FIPS 180-4), for checking downloads and model fingerprints.
pub(crate) struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    used: usize,
    length: u64,
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    pub(crate) fn new() -> Self {
        Sha256 {
            state: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            block: [0; 64],
            used: 0,
            length: 0,
        }
    }
    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.length += data.len() as u64;
        while !data.is_empty() {
            let n = (64 - self.used).min(data.len());
            self.block[self.used..self.used + n].copy_from_slice(&data[..n]);
            self.used += n;
            data = &data[n..];
            if self.used == 64 {
                let b = self.block;
                self.compress(&b);
                self.used = 0;
            }
        }
    }
    fn compress(&mut self, b: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b2, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let t1 = h.wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25)).wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(K[i]).wrapping_add(w[i]);
            let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22)).wrapping_add((a & b2) ^ (a & c) ^ (b2 & c));
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b2;
            b2 = a;
            a = t1.wrapping_add(t2);
        }
        for (s, v) in self.state.iter_mut().zip([a, b2, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }
    pub(crate) fn finish(mut self) -> [u8; 32] {
        let bits = self.length * 8;
        self.update(&[0x80]);
        while self.used != 56 {
            self.update(&[0]);
        }
        let len = bits.to_be_bytes();
        let mut b = self.block;
        b[56..].copy_from_slice(&len);
        self.compress(&b);
        let mut out = [0u8; 32];
        for (i, s) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&s.to_be_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hex(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        h.finish().iter().map(|b| format!("{b:02x}")).collect()
    }
    #[test]
    fn sha256_known_answers() {
        assert_eq!(hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
                   "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        assert_eq!(hex(&vec![b'a'; 1_000_000]), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }
}
