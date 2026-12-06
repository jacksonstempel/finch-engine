//! End-to-end tests for streaming `finch -` and zero-flag safe auto-resume (`-o FILE`).
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn finch_bin() -> &'static str {
    env!("CARGO_BIN_EXE_finch")
}

fn tiny_model() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/tiny/finch-tiny.safetensors"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("finch-e2e-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Computes the exact same deterministic 128-bit FNV-1a fingerprint as `finch` for simulating an interrupted run.
fn expected_fingerprint(ids: &[&str], seqs: &[&str], model_path: &Path, format_id: u64, top: usize, min_score: f32, no_parents: bool) -> String {
    struct Fnv128(u128);
    impl Fnv128 {
        fn new() -> Self { Self(0x6c62272e07bb0142_62b821756295c58d) }
        fn bytes(&mut self, b: &[u8]) {
            for &x in b {
                self.0 ^= x as u128;
                self.0 = self.0.wrapping_mul(0x0000000001000000_000000000000013b);
            }
        }
        fn u64(&mut self, v: u64) { self.bytes(&v.to_le_bytes()); }
        fn str(&mut self, s: &str) { self.u64(s.len() as u64); self.bytes(s.as_bytes()); }
    }
    let mut h = Fnv128::new();
    h.str("finch-run-1");
    h.u64(seqs.len() as u64);
    for (id, seq) in ids.iter().zip(seqs) {
        h.str(id);
        h.str(seq);
    }
    let model_name = model_path.file_name().unwrap().to_string_lossy();
    h.str(&model_name);
    h.u64(std::fs::metadata(model_path).unwrap().len());
    h.u64(format_id);
    h.u64(top as u64);
    let min_bits = if min_score == 0.0 { 0.0f32.to_bits() } else { min_score.to_bits() };
    h.u64(min_bits as u64);
    h.u64(u64::from(no_parents));
    format!("{:032x}", h.0)
}

#[test]
fn streaming_stdin_jsonl_interactive_batches_and_bare_sequence() {
    let model = tiny_model();
    let mut child = Command::new(finch_bin())
        .args(["-", "--format", "jsonl", "--device", "cpu", "--model"])
        .arg(&model)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn finch -");

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    // Batch 1: 2 proteins terminated by a blank line — must flush immediately while stdin stays open!
    write!(stdin, ">b1_p0\nMKTAYIAKQRQISFVK\n>b1_p1\nMVLSPADKTNVKAAWG\n\n").unwrap();
    stdin.flush().unwrap();

    let mut l0 = String::new();
    let mut l1 = String::new();
    assert!(stdout.read_line(&mut l0).unwrap() > 0);
    assert!(stdout.read_line(&mut l1).unwrap() > 0);
    assert!(l0.contains("\"protein_id\":\"b1_p0\"") && l0.contains("\"length\":16"), "{l0}");
    assert!(l1.contains("\"protein_id\":\"b1_p1\"") && l1.contains("\"length\":16"), "{l1}");

    // Batch 2: 1 protein on the same warm process
    write!(stdin, ">b2_p0\nACDEFGHIKLMNPQRSTVWY\n\n").unwrap();
    stdin.flush().unwrap();

    let mut l2 = String::new();
    assert!(stdout.read_line(&mut l2).unwrap() > 0);
    assert!(l2.contains("\"protein_id\":\"b2_p0\"") && l2.contains("\"length\":20"), "{l2}");

    // Close stdin -> clean EOF exit
    drop(stdin);
    let mut extra = String::new();
    assert_eq!(stdout.read_line(&mut extra).unwrap(), 0);
    let status = child.wait().unwrap();
    assert!(status.success(), "finch - exited with {status}");

    // Bare sequence without '>' headers works identically at EOF
    let mut bare = Command::new(finch_bin())
        .args(["-", "--format", "jsonl", "--device", "cpu", "--model"])
        .arg(&model)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    bare.stdin.take().unwrap().write_all(b"MKTAYIAKQR\n").unwrap();
    let out = bare.wait_with_output().unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("\"protein_id\":\"query\"") && text.contains("\"length\":10"), "{text}");

    // --format json wraps streamed batches in one valid JSON array [...]
    let mut jchild = Command::new(finch_bin())
        .args(["-", "--format", "json", "--device", "cpu", "--model"])
        .arg(&model)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    jchild.stdin.take().unwrap().write_all(b">a\nMKTAY\n\n>b\nMVLSP\n\n").unwrap();
    let jout = jchild.wait_with_output().unwrap();
    assert!(jout.status.success(), "stderr: {}", String::from_utf8_lossy(&jout.stderr));
    let jtext = String::from_utf8(jout.stdout).unwrap();
    assert!(jtext.starts_with("[\n") && jtext.trim_end().ends_with("\n]"), "{jtext}");
    assert!(jtext.contains("\"protein_id\":\"a\"") && jtext.contains("\"protein_id\":\"b\""), "{jtext}");
}

#[test]
fn auto_resume_tsv_jsonl_and_mismatch_overwrite() {
    let dir = temp_dir("resume");
    let model = tiny_model();
    let ids = ["p0", "p1", "p2", "p3"];
    let seqs = [
        "MKTAYIAKQRQISFVKSHFSRQ",
        "MVLSPADKTNVKAAWGKVGAHA",
        "ACDEFGHIKLMNPQRSTVWYAC",
        "GLSDGEWQLVLNVWGKVEADIP",
    ];
    let fasta = dir.join("in.fasta");
    let fasta_text: String = ids.iter().zip(seqs).map(|(id, s)| format!(">{id}\n{s}\n")).collect();
    std::fs::write(&fasta, &fasta_text).unwrap();

    // 1. Produce full reference TSV and JSONL outputs
    let ref_tsv = dir.join("ref.tsv");
    let status = Command::new(finch_bin())
        .arg(&fasta)
        .args(["-o"])
        .arg(&ref_tsv)
        .args(["--device", "cpu", "--model"])
        .arg(&model)
        .output()
        .unwrap();
    assert!(status.status.success(), "ref tsv stderr: {}", String::from_utf8_lossy(&status.stderr));
    let expected_tsv = std::fs::read_to_string(&ref_tsv).unwrap();

    let ref_jsonl = dir.join("ref.jsonl");
    let status = Command::new(finch_bin())
        .arg(&fasta)
        .args(["-o"])
        .arg(&ref_jsonl)
        .args(["--device", "cpu", "--model"])
        .arg(&model)
        .output()
        .unwrap();
    assert!(status.status.success(), "ref jsonl stderr: {}", String::from_utf8_lossy(&status.stderr));
    let expected_jsonl = std::fs::read_to_string(&ref_jsonl).unwrap();

    // 2. Simulate interrupted TSV run after proteins 0 and 1, PLUS a torn trailing line (no newline)
    let out_tsv = dir.join("resumed.tsv");
    let partial_tsv = dir.join("resumed.tsv.partial");
    let ckpt_tsv = dir.join("resumed.tsv.partial.ckpt");
    let mut prefix_tsv = String::new();
    for line in expected_tsv.lines() {
        if line.starts_with("protein_id\t") || line.starts_with("p0\t") || line.starts_with("p1\t") {
            prefix_tsv.push_str(line);
            prefix_tsv.push('\n');
        }
    }
    std::fs::write(&partial_tsv, format!("{prefix_tsv}p2\tGO:0000000\ttorn_without_newline")).unwrap();
    let fp_tsv = expected_fingerprint(&ids, &seqs, &model, 1, usize::MAX, 0.01, false);
    std::fs::write(&ckpt_tsv, format!("finch-ckpt-1 {fp_tsv}\n0\n1\n")).unwrap();

    let res = Command::new(finch_bin())
        .arg(&fasta)
        .args(["-o"])
        .arg(&out_tsv)
        .args(["--device", "cpu", "--model"])
        .arg(&model)
        .output()
        .unwrap();
    assert!(res.status.success(), "resumed tsv stderr: {}", String::from_utf8_lossy(&res.stderr));
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(stderr.contains("resuming from protein 2 of 4"), "expected resume message, got: {stderr}");
    assert_eq!(std::fs::read_to_string(&out_tsv).unwrap(), expected_tsv, "resumed TSV must be byte-identical");
    assert!(!partial_tsv.exists(), ".partial should be renamed away");
    assert!(!ckpt_tsv.exists(), ".ckpt should be removed on clean finish");

    // 3. Simulate interrupted JSONL run with exact byte offsets AND an uncommitted extra line
    let out_jsonl = dir.join("resumed.jsonl");
    let partial_jsonl = dir.join("resumed.jsonl.partial");
    let ckpt_jsonl = dir.join("resumed.jsonl.partial.ckpt");
    let jsonl_lines: Vec<&str> = expected_jsonl.lines().collect();
    assert_eq!(jsonl_lines.len(), 4);
    let line0 = format!("{}\n", jsonl_lines[0]);
    let line1 = format!("{}\n", jsonl_lines[1]);
    let off0 = line0.len();
    let off1 = off0 + line1.len();
    // Write uncommitted complete extra line after off1 to verify exact-offset truncation removes it!
    std::fs::write(&partial_jsonl, format!("{line0}{line1}{{\"uncommitted\":true}}\n")).unwrap();
    let fp_jsonl = expected_fingerprint(&ids, &seqs, &model, 4, usize::MAX, 0.01, false);
    std::fs::write(&ckpt_jsonl, format!("finch-ckpt-1 {fp_jsonl}\n0 {off0}\n1 {off1}\n")).unwrap();

    let res = Command::new(finch_bin())
        .arg(&fasta)
        .args(["-o"])
        .arg(&out_jsonl)
        .args(["--device", "cpu", "--model"])
        .arg(&model)
        .output()
        .unwrap();
    assert!(res.status.success(), "resumed jsonl stderr: {}", String::from_utf8_lossy(&res.stderr));
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(stderr.contains("resuming from protein 2 of 4"), "expected resume message, got: {stderr}");
    assert_eq!(std::fs::read_to_string(&out_jsonl).unwrap(), expected_jsonl, "resumed JSONL must be byte-identical");
    assert!(!partial_jsonl.exists() && !ckpt_jsonl.exists());

    // 4. Mismatched fingerprint starts fresh and overwrites corrupt .partial without resuming
    let out_fresh = dir.join("fresh.tsv");
    let partial_fresh = dir.join("fresh.tsv.partial");
    let ckpt_fresh = dir.join("fresh.tsv.partial.ckpt");
    std::fs::write(&partial_fresh, "CORRUPT OLD PARTIAL\n").unwrap();
    std::fs::write(&ckpt_fresh, "finch-ckpt-1 deadbeefdeadbeefdeadbeefdeadbeef\n0\n1\n").unwrap();

    let res = Command::new(finch_bin())
        .arg(&fasta)
        .args(["-o"])
        .arg(&out_fresh)
        .args(["--device", "cpu", "--model"])
        .arg(&model)
        .output()
        .unwrap();
    assert!(res.status.success(), "fresh tsv stderr: {}", String::from_utf8_lossy(&res.stderr));
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(!stderr.contains("resuming from"), "mismatched fingerprint must not resume: {stderr}");
    assert_eq!(std::fs::read_to_string(&out_fresh).unwrap(), expected_tsv, "mismatched run must start fresh");
    assert!(!partial_fresh.exists() && !ckpt_fresh.exists());

    let _ = std::fs::remove_dir_all(&dir);
}
