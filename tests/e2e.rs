//! Unified end-to-end tests for the `finch` CLI binary, streaming `finch -`, zero-flag auto-resume,
//! native `.fasta.gz`, `finch info --json`, and live `finch gui` HTTP server (auth, predict, cache, cancel).
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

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

/// Minimal RFC 1952 gzip encoder using a stored DEFLATE block (zero dependencies; works on all OSes).
fn gzip_stored(data: &[u8]) -> Vec<u8> {
    assert!(data.len() <= u16::MAX as usize);
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    crc = !crc;
    let len = data.len() as u16;
    let mut out = Vec::with_capacity(10 + 5 + data.len() + 8);
    out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xff]);
    out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&(!len).to_le_bytes());
    out.extend_from_slice(data);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

#[test]
fn cli_formats_gzip_and_info_json() {
    let dir = temp_dir("cli");
    let model = tiny_model();
    let rec1 = ">sp|P1|ONE\nMKTAYIAKQRQISFVKSHFSRQ\n";
    let rec2 = ">sp|P2|TWO\nMVLSPADKTNVKAAWGKVGAHA\n";
    let fasta_text = format!("{rec1}{rec2}");

    let plain = dir.join("in.fasta");
    let gz_single = dir.join("in.fasta.gz");
    let gz_multi = dir.join("multi.fasta.gz");
    let tricky = dir.join("-tricky.fasta");
    std::fs::write(&plain, &fasta_text).unwrap();
    std::fs::write(&gz_single, gzip_stored(fasta_text.as_bytes())).unwrap();
    let mut multi_bytes = gzip_stored(rec1.as_bytes());
    multi_bytes.extend_from_slice(&gzip_stored(rec2.as_bytes()));
    std::fs::write(&gz_multi, &multi_bytes).unwrap();
    std::fs::write(&tricky, &fasta_text).unwrap();

    // 1. All output formats inferred from -o extension (tsv, csv, json, jsonl, gaf)
    let run_out = |ext: &str| -> String {
        let out_path = dir.join(format!("out.{ext}"));
        let res = Command::new(finch_bin())
            .args(["--device", "cpu", "--model"]).arg(&model)
            .arg("-o").arg(&out_path)
            .arg(&plain)
            .output().unwrap();
        assert!(res.status.success(), "{ext} stderr: {}", String::from_utf8_lossy(&res.stderr));
        assert!(!dir.join(format!("out.{ext}.partial")).exists());
        std::fs::read_to_string(&out_path).unwrap()
    };

    let tsv = run_out("tsv");
    assert!(tsv.starts_with("protein_id\tgo_id\tgo_name\tscore\traw_score\n"));
    let csv = run_out("csv");
    assert!(csv.starts_with("protein_id,go_id,go_name,score,raw_score\n"));
    let json = run_out("json");
    assert!(json.starts_with("[\n") && json.trim_end().ends_with(']'));
    let jsonl = run_out("jsonl");
    assert_eq!(jsonl.lines().count(), 2);

    let gaf = run_out("gaf");
    let gaf_lines: Vec<&str> = gaf.lines().collect();
    assert_eq!(gaf_lines[0], "!gaf-version: 2.2");
    assert!(gaf_lines[1].starts_with("!generated-by: finch "));
    assert!(gaf_lines.len() > 2, "expected GAF rows");
    for row in &gaf_lines[2..] {
        let cols: Vec<&str> = row.split('\t').collect();
        assert_eq!(cols.len(), 17, "GAF row must have 17 columns: {row}");
        assert_eq!((cols[0], cols[3], cols[5], cols[6], cols[8], cols[11], cols[14]),
                   ("finch", "enables", "finch:predict", "IEA", "F", "protein", "finch"));
        assert_eq!(cols[13].len(), 8);
    }

    // 2. Plain, single-member .fasta.gz, concatenated multi-member .fasta.gz, gzipped stdin '-', and '-- -tricky.fasta' all match byte-for-byte
    for (label, args) in [
        ("gz", vec![gz_single.to_string_lossy().into_owned()]),
        ("multi-gz", vec![gz_multi.to_string_lossy().into_owned()]),
        ("tricky", vec!["--".into(), tricky.to_string_lossy().into_owned()]),
    ] {
        let out_path = dir.join(format!("{label}.tsv"));
        let res = Command::new(finch_bin())
            .args(["--device", "cpu", "--model"]).arg(&model)
            .arg("-o").arg(&out_path)
            .args(&args)
            .output().unwrap();
        assert!(res.status.success(), "{label} stderr: {}", String::from_utf8_lossy(&res.stderr));
        assert_eq!(std::fs::read_to_string(&out_path).unwrap(), tsv, "{label} output differed from plain FASTA");
    }

    let mut stdin_gz = Command::new(finch_bin())
        .args(["-", "--format", "tsv", "--device", "cpu", "--top", "100000", "--model"]).arg(&model)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().unwrap();
    stdin_gz.stdin.take().unwrap().write_all(&multi_bytes).unwrap();
    let gz_out = stdin_gz.wait_with_output().unwrap();
    assert!(gz_out.status.success(), "stdin gz stderr: {}", String::from_utf8_lossy(&gz_out.stderr));
    assert_eq!(String::from_utf8(gz_out.stdout).unwrap(), tsv, "gzipped stdin output differed");

    // UTF-16 with a byte-order mark (Windows PowerShell's `>`) on stdin, as a file of it reads
    let utf16: Vec<u8> = [0xFF, 0xFE].into_iter().chain(fasta_text.encode_utf16().flat_map(u16::to_le_bytes)).collect();
    let mut stdin_16 = Command::new(finch_bin())
        .args(["-", "--format", "tsv", "--device", "cpu", "--top", "100000", "--model"]).arg(&model)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().unwrap();
    stdin_16.stdin.take().unwrap().write_all(&utf16).unwrap();
    let out_16 = stdin_16.wait_with_output().unwrap();
    assert!(out_16.status.success(), "stdin UTF-16 stderr: {}", String::from_utf8_lossy(&out_16.stderr));
    assert_eq!(String::from_utf8(out_16.stdout).unwrap(), tsv, "UTF-16 stdin output differed");

    // 3. Built-in self-test (`finch test`)
    let test_res = Command::new(finch_bin())
        .args(["test", "--device", "cpu", "--model"]).arg(&model)
        .output().unwrap();
    assert!(test_res.status.success(), "finch test stderr: {}", String::from_utf8_lossy(&test_res.stderr));

    // 4. `finch info --json` reports version, hardware fields, and deterministic 16-hex model fingerprint
    let info_once = || -> String {
        let res = Command::new(finch_bin())
            .args(["info", "--json", "--model"]).arg(&model)
            .output().unwrap();
        assert!(res.status.success(), "info stderr: {}", String::from_utf8_lossy(&res.stderr));
        String::from_utf8(res.stdout).unwrap()
    };
    let info1 = info_once();
    let info2 = info_once();
    assert_eq!(info1, info2, "finch info --json should be deterministic");
    for needle in [
        concat!("\"version\": \"", env!("CARGO_PKG_VERSION"), "\""),
        "\"cpu\":", "\"cuda\":", "\"metal\":", "\"vulkan\":", "\"models\":",
        "\"file\": \"finch-tiny.safetensors\"", "\"fingerprint\": \"",
    ] {
        assert!(info1.contains(needle), "missing {needle} in info --json:\n{info1}");
    }
    let fp_start = info1.find("\"fingerprint\": \"").unwrap() + "\"fingerprint\": \"".len();
    let fp = &info1[fp_start..fp_start + 16];
    assert!(fp.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')), "bad fingerprint: {fp}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn streaming_stdin_interactive_and_bare() {
    let model = tiny_model();
    let mut child = Command::new(finch_bin())
        .args(["-", "--format", "jsonl", "--device", "cpu", "--model"]).arg(&model)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().expect("spawn finch -");

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    // Batch 1 flushes on blank line while stdin remains open
    write!(stdin, ">b1_p0\nMKTAYIAKQRQISFVK\n>b1_p1\nMVLSPADKTNVKAAWG\n\n").unwrap();
    stdin.flush().unwrap();
    let (mut l0, mut l1) = (String::new(), String::new());
    assert!(stdout.read_line(&mut l0).unwrap() > 0);
    assert!(stdout.read_line(&mut l1).unwrap() > 0);
    assert!(l0.contains("\"protein_id\":\"b1_p0\"") && l0.contains("\"length\":16"), "{l0}");
    assert!(l1.contains("\"protein_id\":\"b1_p1\"") && l1.contains("\"length\":16"), "{l1}");

    // Batch 2 on same warm process
    write!(stdin, ">b2_p0\nACDEFGHIKLMNPQRSTVWY\n\n").unwrap();
    stdin.flush().unwrap();
    let mut l2 = String::new();
    assert!(stdout.read_line(&mut l2).unwrap() > 0);
    assert!(l2.contains("\"protein_id\":\"b2_p0\"") && l2.contains("\"length\":20"), "{l2}");

    drop(stdin);
    let mut extra = String::new();
    assert_eq!(stdout.read_line(&mut extra).unwrap(), 0);
    assert!(child.wait().unwrap().success());

    // Bare sequence without '>' headers & --format json wrapper
    let mut bare = Command::new(finch_bin())
        .args(["-", "--format", "jsonl", "--device", "cpu", "--model"]).arg(&model)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().unwrap();
    bare.stdin.take().unwrap().write_all(b"MKTAYIAKQR\n").unwrap();
    let out = bare.wait_with_output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8(out.stdout).unwrap().contains("\"protein_id\":\"query\""));

    let mut jchild = Command::new(finch_bin())
        .args(["-", "--format", "json", "--device", "cpu", "--model"]).arg(&model)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().unwrap();
    jchild.stdin.take().unwrap().write_all(b">a\nMKTAY\n\n>b\nMVLSP\n\n").unwrap();
    let jout = jchild.wait_with_output().unwrap();
    assert!(jout.status.success());
    let jtext = String::from_utf8(jout.stdout).unwrap();
    assert!(jtext.starts_with("[\n") && jtext.trim_end().ends_with("\n]"));
    assert!(jtext.contains("\"protein_id\":\"a\"") && jtext.contains("\"protein_id\":\"b\""));
}

#[test]
fn auto_resume_and_mismatch_recovery() {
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

    // Reference TSV & JSONL, and the checkpoint fingerprint of each run (finch says it with FINCH_DEBUG)
    let ref_tsv = dir.join("ref.tsv");
    let ref_jsonl = dir.join("ref.jsonl");
    let fingerprints: Vec<String> = [&ref_tsv, &ref_jsonl].iter().map(|out| {
        let r = Command::new(finch_bin())
            .arg(&fasta).args(["-o"]).arg(out).args(["--device", "cpu", "--model"]).arg(&model)
            .env("FINCH_DEBUG", "1").output().unwrap();
        let stderr = String::from_utf8_lossy(&r.stderr).into_owned();
        assert!(r.status.success(), "stderr: {stderr}");
        stderr.lines().find_map(|l| l.strip_prefix("checkpoint fingerprint ")).expect("no fingerprint line").to_string()
    }).collect();
    let (fp_tsv, fp_jsonl) = (&fingerprints[0], &fingerprints[1]);
    let expected_tsv = std::fs::read_to_string(&ref_tsv).unwrap();
    let expected_jsonl = std::fs::read_to_string(&ref_jsonl).unwrap();

    // 1. TSV resume: exact byte offsets + torn trailing line + non-contiguous ckpt (0, 1, 3 -> stops at contiguous 2)
    let out_tsv = dir.join("resumed.tsv");
    let partial_tsv = dir.join("resumed.tsv.partial");
    let ckpt_tsv = dir.join("resumed.tsv.partial.ckpt");
    let prefix0: String = expected_tsv.lines()
        .filter(|l| l.starts_with("protein_id\t") || l.starts_with("p0\t"))
        .map(|l| format!("{l}\n"))
        .collect();
    let prefix1: String = expected_tsv.lines()
        .filter(|l| l.starts_with("p1\t"))
        .map(|l| format!("{l}\n"))
        .collect();
    let (tsv_off0, tsv_off1) = (prefix0.len(), prefix0.len() + prefix1.len());
    std::fs::write(&partial_tsv, format!("{prefix0}{prefix1}p2\tGO:0000000\ttorn_without_newline")).unwrap();
    std::fs::write(&ckpt_tsv, format!("finch-ckpt-1 {fp_tsv}\n0 {tsv_off0}\n1 {tsv_off1}\n3 {tsv_off1}\n")).unwrap();

    let res = Command::new(finch_bin())
        .arg(&fasta).args(["-o"]).arg(&out_tsv).args(["--device", "cpu", "--model"]).arg(&model)
        .output().unwrap();
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    assert!(String::from_utf8_lossy(&res.stderr).contains("resuming from protein 2 of 4"));
    assert_eq!(std::fs::read_to_string(&out_tsv).unwrap(), expected_tsv);
    assert!(!partial_tsv.exists() && !ckpt_tsv.exists());

    // 2. JSONL resume: exact byte offsets + uncommitted extra line + torn trailing ckpt line (no \n)
    let out_jsonl = dir.join("resumed.jsonl");
    let partial_jsonl = dir.join("resumed.jsonl.partial");
    let ckpt_jsonl = dir.join("resumed.jsonl.partial.ckpt");
    let jlines: Vec<&str> = expected_jsonl.lines().collect();
    let line0 = format!("{}\n", jlines[0]);
    let line1 = format!("{}\n", jlines[1]);
    let (off0, off1) = (line0.len(), line0.len() + line1.len());
    std::fs::write(&partial_jsonl, format!("{line0}{line1}{{\"uncommitted\":true}}\n")).unwrap();
    std::fs::write(&ckpt_jsonl, format!("finch-ckpt-1 {fp_jsonl}\n0 {off0}\n1 {off1}\n2 999999")).unwrap();

    let res = Command::new(finch_bin())
        .arg(&fasta).args(["-o"]).arg(&out_jsonl).args(["--device", "cpu", "--model"]).arg(&model)
        .output().unwrap();
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    assert!(String::from_utf8_lossy(&res.stderr).contains("resuming from protein 2 of 4"));
    assert_eq!(std::fs::read_to_string(&out_jsonl).unwrap(), expected_jsonl);
    assert!(!partial_jsonl.exists() && !ckpt_jsonl.exists());

    // 3. Mismatched setting (--min-score 0.5 vs saved 0.01 fingerprint) starts fresh instead of resuming
    let out_fresh = dir.join("fresh.tsv");
    let partial_fresh = dir.join("fresh.tsv.partial");
    let ckpt_fresh = dir.join("fresh.tsv.partial.ckpt");
    std::fs::write(&partial_fresh, "CORRUPT OLD PARTIAL\n").unwrap();
    std::fs::write(&ckpt_fresh, format!("finch-ckpt-1 {fp_tsv}\n0 {tsv_off0}\n1 {tsv_off1}\n")).unwrap();

    let res = Command::new(finch_bin())
        .arg(&fasta).args(["-o"]).arg(&out_fresh)
        .args(["--min-score", "0.5", "--device", "cpu", "--model"]).arg(&model)
        .output().unwrap();
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    assert!(!String::from_utf8_lossy(&res.stderr).contains("resuming from"));
    assert!(!std::fs::read_to_string(&out_fresh).unwrap().contains("CORRUPT"));
    assert!(!partial_fresh.exists() && !ckpt_fresh.exists());

    // 4. --attention: a fingerprint of its own; the second table is resumed with the first (cut back to the proteins
    //    the checkpoint has), and without it the run starts afresh
    let att = |out: &std::path::Path| {
        let r = Command::new(finch_bin())
            .arg(&fasta).args(["-o"]).arg(out).args(["--attention", "--device", "cpu", "--model"]).arg(&model)
            .env("FINCH_DEBUG", "1").output().unwrap();
        let stderr = String::from_utf8_lossy(&r.stderr).into_owned();
        assert!(r.status.success(), "stderr: {stderr}");
        stderr
    };
    let stderr = att(&dir.join("att_ref.tsv"));
    let fp_att = stderr.lines().find_map(|l| l.strip_prefix("checkpoint fingerprint ")).expect("no fingerprint line").to_string();
    assert_ne!(&fp_att, fp_tsv);
    assert_eq!(std::fs::read_to_string(dir.join("att_ref.tsv")).unwrap(), expected_tsv);
    let expected_side = std::fs::read_to_string(dir.join("att_ref.attention.tsv")).unwrap();
    let side_lines: Vec<&str> = expected_side.lines().collect();
    assert_eq!(side_lines.len(), 5);
    assert!(side_lines[0] == "protein_id\tsequence\tattention" && side_lines[2].starts_with("p1\tMVLSPADKTNVKAAWGKVGAHA\t"), "{expected_side}");
    let (out_att, side_partial) = (dir.join("att.tsv"), dir.join("att.attention.tsv.partial"));
    let stage = |side: Option<String>| {
        std::fs::write(dir.join("att.tsv.partial"), format!("{prefix0}{prefix1}p2\tGO:0000000\ttorn")).unwrap();
        std::fs::write(dir.join("att.tsv.partial.ckpt"), format!("finch-ckpt-1 {fp_att}\n0 {tsv_off0}\n1 {tsv_off1}\n")).unwrap();
        match side {
            Some(text) => std::fs::write(&side_partial, text).unwrap(),
            None => drop(std::fs::remove_file(&side_partial)),
        }
    };
    // the second table one protein ahead of the checkpoint, and a torn line
    stage(Some(format!("{}\n{}\n{}\n{}\np3\tGLS", side_lines[0], side_lines[1], side_lines[2], side_lines[3])));
    assert!(att(&out_att).contains("resuming from protein 2 of 4"));
    assert_eq!(std::fs::read_to_string(&out_att).unwrap(), expected_tsv);
    assert_eq!(std::fs::read_to_string(dir.join("att.attention.tsv")).unwrap(), expected_side);
    assert!(!side_partial.exists() && !dir.join("att.tsv.partial").exists());
    // a stopped run begun again without --attention: afresh, and what it left of the second table goes
    stage(Some(format!("{}\n{}\n{}\n", side_lines[0], side_lines[1], side_lines[2])));
    let r = Command::new(finch_bin()).arg(&fasta).args(["-o"]).arg(&out_att).args(["--device", "cpu", "--model"]).arg(&model).output().unwrap();
    assert!(r.status.success() && !String::from_utf8_lossy(&r.stderr).contains("resuming from"));
    assert_eq!(std::fs::read_to_string(&out_att).unwrap(), expected_tsv);
    assert!(!side_partial.exists());
    // ... or begun again with --attention-heads (another second table): afresh too
    stage(Some(format!("{}\n{}\n{}\n", side_lines[0], side_lines[1], side_lines[2])));
    let r = Command::new(finch_bin()).arg(&fasta).args(["-o"]).arg(&out_att).args(["--attention-heads", "--device", "cpu", "--model"]).arg(&model).output().unwrap();
    assert!(r.status.success() && !String::from_utf8_lossy(&r.stderr).contains("resuming from"), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(std::fs::read_to_string(&out_att).unwrap(), expected_tsv);
    let with_heads = std::fs::read_to_string(dir.join("att.attention.tsv")).unwrap();
    assert!(!side_partial.exists() && with_heads.lines().count() == 5 && with_heads.starts_with("protein_id\tsequence\tattention\tattention_heads\n"), "{with_heads}");
    for (row, before) in with_heads.lines().zip(&side_lines).skip(1) {
        assert!(row.starts_with(&format!("{before}\t")) && row.contains('|'), "{row}");
    }
    // the second table behind the checkpoint, or gone: afresh
    for side in [Some(format!("{}\n{}\n", side_lines[0], side_lines[1])), None] {
        stage(side);
        assert!(!att(&out_att).contains("resuming from"));
        assert_eq!(std::fs::read_to_string(&out_att).unwrap(), expected_tsv);
        assert_eq!(std::fs::read_to_string(dir.join("att.attention.tsv")).unwrap(), expected_side);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

struct KillOnDrop(Child);
impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn http_request(port: u16, head: &str, body: &[u8]) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    s.write_all(head.as_bytes()).unwrap();
    if !body.is_empty() {
        s.write_all(body).unwrap();
    }
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (hdr, resp_body) = raw.split_once("\r\n\r\n").unwrap_or_else(|| panic!("invalid HTTP response: {raw:?}"));
    let code: u16 = hdr.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, resp_body.to_string())
}

#[test]
fn gui_http_auth_predict_and_cancel() {
    let dir = temp_dir("gui");
    // Place tiny model as finch-650m.safetensors inside FINCH_HOME so `finch gui` discovers it immediately.
    std::fs::copy(tiny_model(), dir.join("finch-650m.safetensors")).unwrap();

    let mut child = Command::new(finch_bin())
        .args(["gui", "--port", "0", "--no-browser"])
        .env("FINCH_HOME", &dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn finch gui");

    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let _guard = KillOnDrop(child);

    // Wait for "finch is running at http://127.0.0.1:<port>/?t=<token>"
    let mut line = String::new();
    assert!(stdout.read_line(&mut line).unwrap() > 0, "gui exited before printing URL");
    let url = line.split("http://127.0.0.1:").nth(1).expect(&line).trim();
    let (port_str, tok) = url.split_once("/?t=").expect(url);
    let port: u16 = port_str.parse().unwrap();

    // 1. Auth checks: missing token & evil Host -> 403
    let (code, _) = http_request(port, &format!("GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"), b"");
    assert_eq!(code, 403);
    let (code, _) = http_request(port, &format!("GET /?t={tok} HTTP/1.1\r\nHost: evil.example:{port}\r\n\r\n"), b"");
    assert_eq!(code, 403);

    // 2. Gzipped POST /predict -> 200 NDJSON with work_total, seq, focus, and term lineage
    let fasta = b">p1 test\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ\n";
    let gz = gzip_stored(fasta);
    let req = format!(
        "POST /predict?t={tok}&model=650m&device=cpu&specific=on&attention=on&min=0.01&top=5 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\n\r\n",
        gz.len()
    );
    let (code, body) = http_request(port, &req, &gz);
    assert_eq!(code, 200, "{body}");
    let lines: Vec<&str> = body.lines().filter(|l| !l.is_empty()).collect();
    assert!(lines.len() >= 2, "{body}");
    // first, when the model (or device) is loaded for this run, a wait line saying so; then the head
    let head = lines.iter().position(|l| l.contains("\"work_total\":")).expect(&body);
    assert!(lines[..head].iter().all(|l| l.starts_with("{\"wait\":\"loading ")), "{body}");
    let prot = lines.iter().find(|l| l.contains("\"terms\":[")).expect(&body);
    assert!(prot.contains("\"id\":\"p1\"") && prot.contains("\"seq\":\"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ\""), "{prot}");
    assert!(prot.contains("\"focus\":["), "{prot}");
    // attention=on (the page's, for its SAVE as .jsonl): the weights as --attention writes them, a value per residue
    let weights = prot.split("\"attention\":\"").nth(1).expect(prot).split('"').next().unwrap();
    assert_eq!(weights.split(' ').count(), 33, "{prot}");
    assert!(weights.split(' ').all(|w| w.len() >= 6 && w.parse::<f32>().is_ok()), "{weights}");

    // 3. Cached re-report on same input with different min -> kept:true and focus preserved
    let req_cached = format!(
        "POST /predict?t={tok}&model=650m&device=cpu&specific=off&min=0.2&top=5 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\n\r\n",
        gz.len()
    );
    let (code, body2) = http_request(port, &req_cached, &gz);
    assert_eq!(code, 200, "{body2}");
    assert!(body2.contains("\"kept\":true") && body2.contains("\"focus\":["), "{body2}");

    // 4. Mid-run TCP socket drop cancels cleanly and leaves the server healthy for the next request
    let big: String = (0..40).map(|i| format!(">big{i}\n{}\n", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ".repeat(10))).collect();
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let hdr = format!(
            "POST /predict?t={tok}&model=650m&device=cpu&specific=on&min=0.01&top=5 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\n\r\n",
            big.len()
        );
        s.write_all(hdr.as_bytes()).unwrap();
        s.write_all(big.as_bytes()).unwrap();
        let mut peek = [0u8; 64];
        let _ = s.read(&mut peek); // read response start, then drop socket mid-prediction!
    }
    let (code, body3) = http_request(port, &req, &gz);
    assert_eq!(code, 200, "server must stay healthy after mid-run cancel: {body3}");
    assert!(body3.contains("\"id\":\"p1\""), "{body3}");

    drop(_guard);
    let _ = std::fs::remove_dir_all(&dir);
}

// --- remotes (finch remote add, --on NAME, finch serve): ssh replaced by a stand-in that runs the command here

/// A remotes file with `here`: ssh through a stand-in, the command finch serve with the tiny model on the CPU.
/// `tty`: the stand-in gives the command a terminal of its own, as `ssh -tt` does (needs python3); else `ssh -T`.
#[cfg(unix)]
fn remote_here(dir: &std::path::Path, tty: bool) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let ssh = if tty {
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_ssh_tty.py"))
    } else {
        // skips ssh's options and the destination, runs the rest with sh (as ssh -T DEST COMMAND)
        let p = dir.join("ssh");
        // (its process id in ssh.pid, for a test that ends the remote as a job's time limit would)
        std::fs::write(&p, format!("#!/bin/sh\nwhile [ $# -gt 0 ]; do case \"$1\" in -e|-o|-p|-i|-l|-J|-F) shift 2;; -*) shift;; *) break;; esac; done\nshift\necho $$ > '{}'\nexec sh -c \"$*\"\n",
                                   dir.join("ssh.pid").display())).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    };
    let ini = dir.join("remotes.ini");
    std::fs::write(&ini, format!("[here]\nssh = nowhere\ncommand = '{}' serve --model '{}' --device cpu\nterminal = {}\n",
                                 finch_bin(), tiny_model().display(), if tty { "yes" } else { "no" })).unwrap();
    (ini, ssh)
}

#[cfg(unix)]
fn python3() -> bool {
    Command::new("python3").arg("--version").output().is_ok_and(|o| o.status.success())
}

/// Runs finch with the remotes file; returns (success, stdout, stderr).
#[cfg(unix)]
fn finch_with(remotes: &(PathBuf, PathBuf), args: &[&str]) -> (bool, Vec<u8>, String) {
    let o = Command::new(finch_bin()).args(args).env("FINCH_REMOTES", &remotes.0).env("FINCH_SSH", &remotes.1)
        .stdin(Stdio::null()).output().unwrap();
    (o.status.success(), o.stdout, String::from_utf8_lossy(&o.stderr).into_owned())
}

#[cfg(unix)]
#[test]
fn remote_on_writes_what_a_run_here_writes() {
    let dir = temp_dir("remote");
    let fasta = dir.join("in.fasta");
    let long = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ".repeat(40); // 1,320 residues: several windows
    std::fs::write(&fasta, format!(">sp|P1|ONE first, \"quoted\"\nMKTAYIAKQRQISFVKSHFSRQ\n>empty\n\n>two\nMVLSPADKTNVKAAWGKVGAHA\n>long\n{long}\n")).unwrap();
    let f = fasta.to_str().unwrap();
    let model = tiny_model();
    let m = model.to_str().unwrap();
    let mut kinds = vec![false];
    if python3() {
        kinds.push(true);
    } else {
        eprintln!("python3 not found: the terminal (ssh -tt) case is skipped");
    }
    for tty in kinds {
        let r = remote_here(&dir, tty);
        for ext in ["tsv", "csv", "json", "jsonl", "gaf"] {
            let (here, there) = (dir.join(format!("here.{ext}")), dir.join(format!("there.{ext}")));
            let (ok, _, err) = finch_with(&r, &[f, "--model", m, "--device", "cpu", "-o", here.to_str().unwrap()]);
            assert!(ok, "{err}");
            let (ok, _, err) = finch_with(&r, &[f, "--on", "here", "-o", there.to_str().unwrap()]);
            assert!(ok, "--on here -o .{ext} (tty {tty}): {err}");
            assert_eq!(std::fs::read(&here).unwrap(), std::fs::read(&there).unwrap(), ".{ext}, tty {tty}");
        }
        // printed, and other report settings
        for extra in [&[][..], &["--no-parents", "--top", "3"][..], &["--min-score", "0.3", "--format", "jsonl"][..]] {
            let (ok, here, err) = finch_with(&r, &[&[f, "--model", m, "--device", "cpu"][..], extra].concat());
            assert!(ok, "{err}");
            let (ok, there, err) = finch_with(&r, &[&[f, "--on", "here"][..], extra].concat());
            assert!(ok, "{err}");
            assert_eq!(String::from_utf8_lossy(&here), String::from_utf8_lossy(&there), "{extra:?}, tty {tty}");
        }
        // --attention: the weights the same here and there (in the JSON, printed, and the second table beside a table)
        for extra in [&["--attention", "--format", "jsonl"][..], &["--attention", "--top", "2"][..], &["--attention-heads", "--format", "jsonl"][..], &["--attention-heads", "--top", "2"][..]] {
            let (ok, here, err) = finch_with(&r, &[&[f, "--model", m, "--device", "cpu"][..], extra].concat());
            assert!(ok && String::from_utf8_lossy(&here).contains("ttention"), "{err}");
            let (ok, there, err) = finch_with(&r, &[&[f, "--on", "here"][..], extra].concat());
            assert!(ok, "{err}");
            assert_eq!(String::from_utf8_lossy(&here), String::from_utf8_lossy(&there), "{extra:?}, tty {tty}");
        }
        let (here, there) = (dir.join("a_here.tsv"), dir.join("a_there.tsv"));
        let (ok, _, err) = finch_with(&r, &[f, "--model", m, "--device", "cpu", "--attention", "-o", here.to_str().unwrap()]);
        assert!(ok, "{err}");
        let (ok, _, err) = finch_with(&r, &[f, "--on", "here", "--attention", "-o", there.to_str().unwrap()]);
        assert!(ok, "{err}");
        assert_eq!(std::fs::read(&here).unwrap(), std::fs::read(dir.join("here.tsv")).unwrap(), "the table itself is as without --attention");
        assert_eq!(std::fs::read(&here).unwrap(), std::fs::read(&there).unwrap());
        let weights = std::fs::read_to_string(dir.join("a_here.attention.tsv")).unwrap();
        assert_eq!(weights.lines().count(), 4, "{weights}");
        assert_eq!(weights, std::fs::read_to_string(dir.join("a_there.attention.tsv")).unwrap());
        let (ok, _, err) = finch_with(&r, &[f, "--model", m, "--device", "cpu", "--attention-heads", "-o", dir.join("h_here.csv").to_str().unwrap()]);
        assert!(ok, "{err}");
        let (ok, _, err) = finch_with(&r, &[f, "--on", "here", "--attention-heads", "-o", dir.join("h_there.csv").to_str().unwrap()]);
        assert!(ok, "{err}");
        let own = std::fs::read_to_string(dir.join("h_here.attention.csv")).unwrap();
        assert!(own.starts_with("protein_id,sequence,attention,attention_heads\n") && own.lines().count() == 4 && own.contains('|'), "{own}");
        assert_eq!(own, std::fs::read_to_string(dir.join("h_there.attention.csv")).unwrap());
        // an .npz is made by a run here
        let (ok, _, err) = finch_with(&r, &[f, "--on", "here", "-o", dir.join("there.npz").to_str().unwrap()]);
        assert!(!ok && err.contains("not with --on") && !dir.join("there.npz").exists() && !dir.join("there.npz.partial").exists(), "{err}");
        // the remote's tools
        let (ok, out, err) = finch_with(&r, &["test", "--on", "here"]);
        assert!(ok && String::from_utf8_lossy(&out).contains("pass"), "test --on: {err}");
        let (ok, out, err) = finch_with(&r, &["info", "--on", "here"]);
        assert!(ok && !out.is_empty(), "info --on: {err}");
    }
    // refusals: an unknown remote, an ssh that is not there
    let r = remote_here(&dir, false);
    let (ok, _, err) = finch_with(&r, &[f, "--on", "nosuch"]);
    assert!(!ok && err.contains("nosuch"), "{err}");
    let (ok, _, err) = finch_with(&(r.0.clone(), dir.join("no-ssh-here")), &[f, "--on", "here"]);
    assert!(!ok && err.contains("ssh"), "{err}");
    // a remote with another finch version: said (and the run goes on)
    std::fs::write(&r.0, format!("[old]\nssh = nowhere\ncommand = '{}' serve --model '{}' --device cpu | sed -u 's/\"version\":\"[^\"]*\"/\"version\":\"0.0.1\"/'\nterminal = no\n",
                                 finch_bin(), tiny_model().display())).unwrap();
    let (ok, _, err) = finch_with(&r, &[f, "--on", "old"]);
    assert!(ok && err.contains("old runs finch 0.0.1 (finch "), "{err}");
    // and one from before --attention (it answers without the weights): said, and nothing is written
    std::fs::write(&r.0, format!("[old]\nssh = nowhere\ncommand = '{}' serve --model '{}' --device cpu | sed -u -e 's/\"version\":\"[^\"]*\"/\"version\":\"0.0.1\"/' -e 's/,\"attention\":\"[^\"]*\"//'\nterminal = no\n",
                                 finch_bin(), tiny_model().display())).unwrap();
    let old_out = dir.join("old.jsonl");
    let (ok, _, err) = finch_with(&r, &[f, "--on", "old", "--attention", "-o", old_out.to_str().unwrap()]);
    assert!(!ok && err.contains("old runs finch 0.0.1, which has no --attention (finch remote setup old"), "{err}");
    assert!(!old_out.exists() && !dir.join("old.jsonl.partial").exists());
    // and one from before --attention-heads (it answers with the weights, without the heads' own)
    std::fs::write(&r.0, format!("[old]\nssh = nowhere\ncommand = '{}' serve --model '{}' --device cpu | sed -u -e 's/\"version\":\"[^\"]*\"/\"version\":\"0.11.0\"/' -e 's/,\"attention_heads\":\"[^\"]*\"//'\nterminal = no\n",
                                 finch_bin(), tiny_model().display())).unwrap();
    let (ok, _, err) = finch_with(&r, &[f, "--on", "old", "--attention", "-o", old_out.to_str().unwrap()]);
    assert!(ok && old_out.exists(), "{err}");
    std::fs::remove_file(&old_out).unwrap();
    let (ok, _, err) = finch_with(&r, &[f, "--on", "old", "--attention-heads", "-o", old_out.to_str().unwrap()]);
    assert!(!ok && err.contains("old runs finch 0.11.0, which has no --attention-heads (finch remote setup old"), "{err}");
    assert!(!old_out.exists() && !dir.join("old.jsonl.partial").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn gui_on_a_remote() {
    let dir = temp_dir("gui-remote");
    std::fs::copy(tiny_model(), dir.join("finch-650m.safetensors")).unwrap();
    let r = remote_here(&dir, false);
    // and `slow`: the same, after 3 s (a job waiting in a queue)
    let ini = std::fs::read_to_string(&r.0).unwrap();
    let slow = ini.replace("[here]", "[slow]").replace("command = ", "command = echo queued; sleep 3; ");
    std::fs::write(&r.0, format!("{ini}\n{slow}")).unwrap();
    let mut child = Command::new(finch_bin())
        .args(["gui", "--port", "0", "--no-browser"])
        .env("FINCH_HOME", &dir).env("FINCH_REMOTES", &r.0).env("FINCH_SSH", &r.1)
        .stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().expect("spawn finch gui");
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let _guard = KillOnDrop(child);
    let mut line = String::new();
    assert!(stdout.read_line(&mut line).unwrap() > 0, "gui exited before printing URL");
    let url = line.split("http://127.0.0.1:").nth(1).expect(&line).trim();
    let (port_str, tok) = url.split_once("/?t=").expect(url);
    let port: u16 = port_str.parse().unwrap();
    let host = format!("Host: 127.0.0.1:{port}");

    let (code, info) = http_request(port, &format!("GET /info?t={tok} HTTP/1.1\r\n{host}\r\n\r\n"), b"");
    assert!(code == 200 && info.contains("\"remotes\":[\"here\",\"slow\"]"), "{info}");
    // the remote chosen: it connects and loads its model (streamed), and is then connected
    let (code, load) = http_request(port, &format!("POST /load?t={tok}&model=650m&device=auto&on=here HTTP/1.1\r\n{host}\r\nContent-Length: 0\r\n\r\n"), b"");
    assert!(code == 200 && load.contains("\"device\":\"here: ") && load.contains("\"done\":true"), "{load}");
    // what the remote has (its processor's threads), for the page's CPU threads row
    assert!(load.lines().any(|l| l.starts_with("{\"remote\":{") && l.contains("\"cpus\":")), "{load}");
    let (_, info) = http_request(port, &format!("GET /info?t={tok} HTTP/1.1\r\n{host}\r\n\r\n"), b"");
    assert!(info.contains("\"connected\":[\"here\"]"), "{info}");
    // a prediction there gives the terms (and the page's detail) as here
    let fasta = b">p1 test\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ\n";
    let predict = |on: &str| {
        let req = format!("POST /predict?t={tok}&model=650m&device=cpu{on}&specific=on&min=0.01&top=5 HTTP/1.1\r\n{host}\r\nContent-Length: {}\r\n\r\n", fasta.len());
        let (code, body) = http_request(port, &req, fasta);
        assert_eq!(code, 200, "{body}");
        body.lines().find(|l| l.contains("\"terms\":[")).expect(&body).to_string()
    };
    let there = predict("&on=here");
    let here = predict("");
    let terms = |l: &str| l[l.find("\"terms\":").unwrap()..].to_string();
    assert_eq!(terms(&there), terms(&here));
    assert!(there.contains("\"focus\":["), "{there}");
    // the attention switch off: the sequence without the focus, here and there (and kept scores without focus
    // are not reused once it is on again)
    for on in ["&on=here", ""] {
        let off = predict(&format!("{on}&focus=off"));
        assert!(off.contains("\"seq\":") && !off.contains("\"focus\":"), "{off}");
        // the weights come where the focus does: not with the switch off; with it, here and there
        assert!(!predict(&format!("{on}&focus=off&attention=on")).contains("\"attention\":"));
        let weights = predict(&format!("{on}&attention=on"));
        assert!(weights.contains("\"attention\":\"") && !weights.contains("attention_heads"), "attention{on}");
        // the heads' own, with them only; the scores kept from the run before serve (they were kept with them)
        let own = predict(&format!("{on}&attention=on&attention_heads=on"));
        let heads = own.split("\"attention_heads\":\"").nth(1).expect(&own).split('"').next().unwrap();
        assert!(heads.split('|').count() > 1 && heads.split('|').all(|h| h.split(' ').count() == 33), "{heads}");
        assert!(!predict(&format!("{on}&attention_heads=on")).contains("attention_heads"), "the heads' weights without attention=on{on}");
        assert!(!predict(&format!("{on}&focus=off&attention=on&attention_heads=on")).contains("attention"));
        assert!(predict(on).contains("\"focus\":["), "focus back on{on}");
    }
    // CPU threads chosen for the remote reach its finch serve
    let req = format!("POST /predict?t={tok}&model=650m&device=cpu&threads=1&on=here&specific=on&min=0.01&top=5 HTTP/1.1\r\n{host}\r\nContent-Length: {}\r\n\r\n", fasta.len());
    let (code, body) = http_request(port, &req, fasta);
    assert!(code == 200 && body.contains("1 thread"), "{body}");
    // a model the remote lacks: said as the remote's, with what installs it there (not finch download here)
    let req = format!("POST /predict?t={tok}&model=3b&device=cpu&on=here&specific=on&min=0.01&top=5 HTTP/1.1\r\n{host}\r\nContent-Length: {}\r\n\r\n", fasta.len());
    let (_, body) = http_request(port, &req, fasta);
    assert!(body.contains("here has no 3B weights file (finch remote setup here --model 3b installs it)"), "{body}");
    // the page back on this computer: the remote stays connected (switching back reuses its job)
    let (code, _) = http_request(port, &format!("POST /load?t={tok}&model=650m&device=cpu HTTP/1.1\r\n{host}\r\nContent-Length: 0\r\n\r\n"), b"");
    assert_eq!(code, 200);
    let (_, info) = http_request(port, &format!("GET /info?t={tok} HTTP/1.1\r\n{host}\r\n\r\n"), b"");
    assert!(info.contains("\"connected\":[\"here\"]"), "still connected after going local: {info}");
    // two pages open (each says its id): one closed, the other keeps the remote
    for p in ["A", "B"] {
        let (code, _) = http_request(port, &format!("GET /info?t={tok}&p={p} HTTP/1.1\r\n{host}\r\n\r\n"), b"");
        assert_eq!(code, 200);
    }
    let (code, _) = http_request(port, &format!("POST /bye?t={tok}&p=A HTTP/1.1\r\n{host}\r\nContent-Length: 0\r\n\r\n"), b"");
    assert_eq!(code, 200);
    std::thread::sleep(std::time::Duration::from_secs(12));
    let (_, info) = http_request(port, &format!("GET /info?t={tok} HTTP/1.1\r\n{host}\r\n\r\n"), b"");
    assert!(info.contains("\"connected\":[\"here\"]"), "one of two pages closed: still connected: {info}");
    // the last page closed (and not back within the grace): the connection ends
    let (code, _) = http_request(port, &format!("POST /bye?t={tok}&p=B HTTP/1.1\r\n{host}\r\nContent-Length: 0\r\n\r\n"), b"");
    assert_eq!(code, 200);
    std::thread::sleep(std::time::Duration::from_secs(12));
    let (_, info) = http_request(port, &format!("GET /info?t={tok} HTTP/1.1\r\n{host}\r\n\r\n"), b"");
    assert!(info.contains("\"connected\":[]"), "closed after the page left: {info}");
    // used again: it connects anew, and says it loads the model there before the run
    let req = format!("POST /predict?t={tok}&model=650m&device=cpu&on=here&specific=on&min=0.01&top=5 HTTP/1.1\r\n{host}\r\nContent-Length: {}\r\n\r\n", fasta.len());
    let (code, body) = http_request(port, &req, fasta);
    assert!(code == 200 && body.contains("{\"wait\":\"connecting to here\"}") && body.contains("{\"wait\":\"here: loading 650M (cpu)\"}") && body.contains("\"terms\":["), "{body}");
    // the remote ends between runs (a job's time limit): seen, and the next run connects anew, saying why
    let pid = std::fs::read_to_string(dir.join("ssh.pid")).unwrap().trim().to_string();
    let _ = Command::new("pkill").args(["-9", "-P", &pid]).status();
    let _ = Command::new("kill").args(["-9", &pid]).status();
    std::thread::sleep(std::time::Duration::from_secs(7));
    let (_, info) = http_request(port, &format!("GET /info?t={tok} HTTP/1.1\r\n{host}\r\n\r\n"), b"");
    assert!(info.contains("\"connected\":[]"), "the remote ended: not connected: {info}");
    let (code, body) = http_request(port, &req, fasta);
    assert!(code == 200 && body.contains("{\"wait\":\"reconnecting to here (the connection had ended") && body.contains("\"terms\":["), "{body}");
    // a page reloaded while the remote it chose still connects (waits in a queue): the connection goes on, and the
    // page comes back to it
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(format!("POST /load?t={tok}&model=650m&device=auto&on=slow HTTP/1.1\r\n{host}\r\nContent-Length: 0\r\n\r\n").as_bytes()).unwrap();
        let mut first = [0u8; 256];
        let n = s.read(&mut first).unwrap();
        assert!(String::from_utf8_lossy(&first[..n]).contains("connecting to slow"));
        std::thread::sleep(std::time::Duration::from_millis(500)); // the remote's "queued" said meanwhile
    }
    std::thread::sleep(std::time::Duration::from_secs(1));
    let (_, info) = http_request(port, &format!("GET /info?t={tok} HTTP/1.1\r\n{host}\r\n\r\n"), b"");
    assert!(info.contains("\"connected\":[\"here\",\"slow\"]"), "reloaded while connecting: {info}");
    // a run then waits for that connection, and says what the remote said last (not a bare "starting")
    let req = format!("POST /predict?t={tok}&model=650m&device=cpu&on=slow&specific=on&min=0.01&top=5 HTTP/1.1\r\n{host}\r\nContent-Length: {}\r\n\r\n", fasta.len());
    let (code, body) = http_request(port, &req, fasta);
    assert!(code == 200 && body.starts_with("{\"wait\":\"waiting for slow (queued)\"}") && !body.contains("connecting")
            && body.contains("\"terms\":["), "connected while the page was away: {body}");
    // a remote that is not configured: refused
    let (code, _) = http_request(port, &format!("POST /load?t={tok}&model=650m&device=auto&on=nosuch HTTP/1.1\r\n{host}\r\nContent-Length: 0\r\n\r\n"), b"");
    assert_eq!(code, 400);
    drop(_guard);
    let _ = std::fs::remove_dir_all(&dir);
}

// --- finch remote setup: the ssh stand-in, and a "release" folder here (FINCH_RELEASE_URL=file://...) with this
// finch as its programs; the tiny model stands in for the weights (--weights)

#[cfg(unix)]
struct SetupWorld {
    dir: PathBuf,
    ini: PathBuf,
    rel: PathBuf,
}

/// A world for setup: the release folder (SHA256SUMS right or, with `bad_sum`, wrong), the ssh stand-ins (`ssh`;
/// `ssh-offline`: no curl or wget there; `ssh-arm`: a computer finch has no program for), and a remote `cl`.
#[cfg(unix)]
fn setup_world(tag: &str) -> SetupWorld {
    use std::os::unix::fs::PermissionsExt;
    let dir = temp_dir(tag);
    let rel = dir.join("release");
    std::fs::create_dir_all(&rel).unwrap();
    for asset in ["finch-linux-x86_64", "finch-macos-arm64", "finch-macos-x86_64"] {
        std::fs::copy(finch_bin(), rel.join(asset)).unwrap();
    }
    write_sums(&rel, false);
    let exe = |p: &std::path::Path, text: &str| {
        std::fs::write(p, text).unwrap();
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    let stand_in = |path: &str| format!("#!/bin/sh\nwhile [ $# -gt 0 ]; do case \"$1\" in -e|-o|-p|-i|-l|-J|-F) shift 2;; -*) shift;; *) break;; esac; done\nshift\n{path}exec sh -c \"$*\"\n");
    exe(&dir.join("ssh"), &stand_in(""));
    for (kind, tools) in [("offline", &[("curl", "exit 7"), ("wget", "exit 4")][..]), ("arm", &[("uname", "echo Linux aarch64")][..])] {
        let bin = dir.join(format!("{kind}-bin"));
        std::fs::create_dir_all(&bin).unwrap();
        for (tool, body) in tools {
            exe(&bin.join(tool), &format!("#!/bin/sh\n{body}\n"));
        }
        exe(&dir.join(format!("ssh-{kind}")), &stand_in(&format!("PATH='{}':\"$PATH\"; export PATH\n", bin.display())));
    }
    std::fs::create_dir_all(dir.join("home")).unwrap();
    let ini = dir.join("remotes.ini");
    std::fs::write(&ini, "# mine\n[cl]\nssh = nowhere\ncommand = finch serve --model tiny --device cpu\nterminal = no\n").unwrap();
    SetupWorld { dir, ini, rel }
}

#[cfg(unix)]
fn write_sums(rel: &std::path::Path, bad: bool) {
    let sum = Command::new("sh").arg("-c").arg("cd \"$1\" && { sha256sum finch-* 2>/dev/null || shasum -a 256 finch-*; }").arg("sh").arg(rel).output().unwrap();
    assert!(sum.status.success());
    let mut text = String::from_utf8(sum.stdout).unwrap();
    if bad {
        text = text.lines().map(|l| format!("{}{}\n", "0".repeat(64), &l[64..])).collect();
    }
    std::fs::write(rel.join("SHA256SUMS"), text).unwrap();
}

/// finch with the world's remotes, release and stand-in `ssh` (a file name in the world's folder); (ok, stdout, stderr).
#[cfg(unix)]
fn finch_in(w: &SetupWorld, ssh: &str, args: &[&str]) -> (bool, Vec<u8>, String) {
    let o = Command::new(finch_bin()).args(args).env("FINCH_REMOTES", &w.ini).env("FINCH_SSH", w.dir.join(ssh))
        .env("FINCH_RELEASE_URL", format!("file://{}", w.rel.display())).env("FINCH_HOME", w.dir.join("home"))
        .stdin(Stdio::null()).output().unwrap();
    (o.status.success(), o.stdout, String::from_utf8_lossy(&o.stderr).into_owned())
}

#[cfg(unix)]
fn leftovers(dir: &std::path::Path) -> Vec<String> {
    std::fs::read_dir(dir).map(|d| d.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(".finch-setup")).collect()).unwrap_or_default()
}

#[cfg(unix)]
#[test]
fn remote_setup_installs_updates_and_refuses() {
    use std::os::unix::fs::MetadataExt;
    let w = setup_world("setup");
    let inst = w.dir.join("inst dir"); // a space: quoting
    let (i, tiny) = (inst.to_str().unwrap().to_string(), tiny_model().to_str().unwrap().to_string());
    let version = format!("finch {}", env!("CARGO_PKG_VERSION"));

    // fresh: downloaded there, checked, the weights sent, home written, tested
    let (ok, out, err) = finch_in(&w, "ssh", &["remote", "setup", "cl", "--dir", &i, "--weights", &tiny, "--yes"]);
    let out = String::from_utf8_lossy(&out);
    assert!(ok && out.contains("all good"), "{out}\n{err}");
    assert!(err.contains("downloaded there"), "{err}");
    assert_eq!(std::fs::read(inst.join("finch")).unwrap(), std::fs::read(finch_bin()).unwrap());
    assert_eq!(std::fs::read(inst.join("finch-tiny.safetensors")).unwrap(), std::fs::read(tiny_model()).unwrap());
    assert!(leftovers(&inst).is_empty());
    let ini = std::fs::read_to_string(&w.ini).unwrap();
    assert!(ini.starts_with("# mine\n") && ini.contains(&format!("terminal = no\nhome = {i}\n")), "{ini}");
    let (ok, out, _) = finch_in(&w, "ssh", &["remote", "list"]);
    assert!(ok && String::from_utf8_lossy(&out).contains(&format!("'{i}/finch' serve")));

    // then --on cl gives what a run here gives
    let fasta = w.dir.join("in.fasta");
    std::fs::write(&fasta, ">a one\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ\n>b\nMVLSPADKTNVKAAWGKVGAHAGEYGAEALERMF\n").unwrap();
    let f = fasta.to_str().unwrap();
    let (ok, here, err) = finch_in(&w, "ssh", &[f, "--model", &tiny, "--device", "cpu", "--format", "tsv"]);
    assert!(ok, "{err}");
    let (ok, there, err) = finch_in(&w, "ssh", &[f, "--on", "cl", "--format", "tsv"]);
    assert!(ok, "{err}");
    assert!(!here.is_empty());
    assert_eq!(String::from_utf8_lossy(&here), String::from_utf8_lossy(&there));

    // again: nothing to do (the program is not replaced), no question needed
    let before = std::fs::metadata(inst.join("finch")).unwrap();
    let (ok, _, err) = finch_in(&w, "ssh", &["remote", "setup", "cl", "--weights", &tiny, "--yes", "--no-test"]);
    assert!(ok && err.contains("nothing to install"), "{err}");
    let after = std::fs::metadata(inst.join("finch")).unwrap();
    assert_eq!((before.ino(), before.mtime_nsec()), (after.ino(), after.mtime_nsec()));
    assert_eq!(std::fs::read_to_string(&w.ini).unwrap(), ini);

    // an older finch there (and a half-finished earlier setup's leftover): replaced
    std::fs::write(inst.join("finch"), "#!/bin/sh\necho 'finch 0.0.1'\n").unwrap();
    std::fs::write(inst.join(".finch-setup.123"), "half").unwrap();
    let (ok, _, err) = finch_in(&w, "ssh", &["remote", "setup", "cl", "--weights", &tiny, "--yes", "--no-test"]);
    assert!(ok && err.contains("replaces finch 0.0.1"), "{err}");
    let v = Command::new(inst.join("finch")).arg("--version").output().unwrap();
    assert_eq!(String::from_utf8_lossy(&v.stdout).trim(), version);
    assert!(leftovers(&inst).is_empty());

    // a program that does not match SHA256SUMS: refused, there and here (--copy); nothing left behind
    write_sums(&w.rel, true);
    for copy in [false, true] {
        let bad = w.dir.join(format!("bad {copy}"));
        let b = bad.to_str().unwrap();
        let args = [&["remote", "setup", "cl", "--dir", b, "--model", "none", "--yes"][..], if copy { &["--copy"][..] } else { &[][..] }].concat();
        let (ok, _, err) = finch_in(&w, "ssh", &args);
        assert!(!ok && err.contains("not the expected file"), "copy {copy}: {err}");
        assert!(!bad.join("finch").exists() && leftovers(&bad).is_empty(), "copy {copy}");
    }
    write_sums(&w.rel, false);

    // --copy: downloaded here, sent over ssh, checked there; works the same
    let two = w.dir.join("two");
    std::fs::write(&w.ini, "[cl]\nssh = nowhere\ncommand = finch serve --model tiny --device cpu\nterminal = no\n").unwrap();
    let (ok, out, err) = finch_in(&w, "ssh", &["remote", "setup", "cl", "--dir", two.to_str().unwrap(), "--weights", &tiny, "--copy", "--yes"]);
    assert!(ok && String::from_utf8_lossy(&out).contains("all good") && err.contains("downloaded here and sent"), "{err}");
    assert_eq!(std::fs::read(two.join("finch")).unwrap(), std::fs::read(finch_bin()).unwrap());
    let (ok, there, err) = finch_in(&w, "ssh", &[f, "--on", "cl", "--format", "tsv"]);
    assert!(ok, "{err}");
    assert_eq!(String::from_utf8_lossy(&here), String::from_utf8_lossy(&there));

    // no internet there (no curl or wget): sent from here; weights neither there nor here: explained
    let three = w.dir.join("three");
    let (ok, _, err) = finch_in(&w, "ssh-offline", &["remote", "setup", "cl", "--dir", three.to_str().unwrap(), "--yes", "--no-test"]);
    assert!(!ok && err.contains("no internet") && err.contains("finch download"), "{err}");
    assert_eq!(std::fs::read(three.join("finch")).unwrap(), std::fs::read(finch_bin()).unwrap());
    // and with a weights file given: sent
    let (ok, _, err) = finch_in(&w, "ssh-offline", &["remote", "setup", "cl", "--dir", three.to_str().unwrap(), "--weights", &tiny, "--yes", "--no-test"]);
    assert!(ok && err.contains("sent from this computer"), "{err}");

    // refusals: a computer finch has no program for, an unknown remote, a folder with a quote
    let (ok, _, err) = finch_in(&w, "ssh-arm", &["remote", "setup", "cl", "--dir", &i, "--yes"]);
    assert!(!ok && err.contains("Linux aarch64"), "{err}");
    let (ok, _, err) = finch_in(&w, "ssh", &["remote", "setup", "nosuch", "--yes"]);
    assert!(!ok && err.contains("finch remote add nosuch"), "{err}");
    let (ok, _, err) = finch_in(&w, "ssh", &["remote", "setup", "cl", "--dir", "/tmp/it's", "--yes"]);
    assert!(!ok && err.contains("without '"), "{err}");
    // not at a terminal, without --yes: asks for it, changes nothing
    let (ok, _, err) = finch_in(&w, "ssh", &["remote", "setup", "cl"]);
    assert!(!ok && err.contains("--yes"), "{err}");
    let _ = std::fs::remove_dir_all(&w.dir);
}

/// finch remote setup at a terminal: each PROMPT=ANSWER typed when PROMPT shows (tests/pty_answers.py); (ok, all it wrote).
#[cfg(unix)]
fn setup_asked(w: &SetupWorld, ssh: &str, answers: &[String], args: &[&str]) -> (bool, String) {
    let o = Command::new("python3").arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/pty_answers.py")).args(answers).arg("--")
        .arg(finch_bin()).args(["remote", "setup"]).args(args)
        .env("FINCH_REMOTES", &w.ini).env("FINCH_SSH", w.dir.join(ssh))
        .env("FINCH_RELEASE_URL", format!("file://{}", w.rel.display())).env("FINCH_HOME", w.dir.join("home"))
        .stdin(Stdio::null()).output().unwrap();
    (o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
}

#[cfg(unix)]
#[test]
fn remote_setup_asks() {
    if !python3() {
        eprintln!("python3 not found: the questions at a terminal are not tested");
        return;
    }
    let w = setup_world("setup-ask");
    let ini = std::fs::read_to_string(&w.ini).unwrap();
    let inst = w.dir.join("asked dir");
    let i = inst.to_str().unwrap().to_string();
    let tiny = tiny_model().to_str().unwrap().to_string();
    let a = |p: &str, x: &str| format!("{p}={x}");

    // not at a terminal, no folder known: refused, naming --dir (--yes does not choose a folder)
    let (ok, _, err) = finch_in(&w, "ssh", &["remote", "setup", "cl", "--yes"]);
    assert!(!ok && err.contains("--dir"), "{err}");
    // the end of the input at a question, or no to the plan: nothing changed
    let (ok, out) = setup_asked(&w, "ssh", &[a("Folder on", "^D")], &["cl"]);
    assert!(!ok && out.contains("nothing changed"), "{out}");
    let (ok, out) = setup_asked(&w, "ssh", &[a("Folder on", "relative"), a("Folder on", &i), a("Choice", "9"), a("Choice", "4"), a("Go ahead", "n")], &["cl"]);
    assert!(!ok && out.contains("a full path") && out.contains("1, 2, 3 or 4") && out.contains("nothing changed"), "{out}");
    assert!(!inst.exists());
    assert_eq!(std::fs::read_to_string(&w.ini).unwrap(), ini);

    // no internet there: asked whether to send from here; then installed, tested, and used
    let (ok, out) = setup_asked(&w, "ssh-offline", &[a("Folder on", &i), a("Send the program", ""), a("Go ahead", ""), a("Run a test", "y")],
                                &["cl", "--weights", &tiny]);
    assert!(ok && out.contains("cannot download") && out.contains("downloaded here and sent") && out.contains("all good"), "{out}");
    assert_eq!(std::fs::read(inst.join("finch")).unwrap(), std::fs::read(finch_bin()).unwrap());
    assert!(std::fs::read_to_string(&w.ini).unwrap().contains(&format!("home = {i}\n")));
    // again: the folder offered is the one set up; nothing to install, so no plan question; no test
    let (ok, out) = setup_asked(&w, "ssh", &[a("Folder on", ""), a("Run a test", "n")], &["cl", "--weights", &tiny]);
    assert!(ok && out.contains(&format!("[{i}]")) && out.contains("nothing to install") && out.contains("try it: finch remote test cl"), "{out}");
    let _ = std::fs::remove_dir_all(&w.dir);
}

/// The arrays of an .npz file as finch writes it (stored members): name -> (shape, data bytes).
fn npz_arrays(bytes: &[u8]) -> std::collections::HashMap<String, (Vec<usize>, Vec<u8>)> {
    let u16_at = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]) as usize;
    let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
    let end = bytes.len() - 22;
    assert_eq!(&bytes[end..end + 4], b"PK\x05\x06", "the archive's end");
    let (count, mut at) = (u16_at(end + 10), u32_at(end + 16));
    let mut arrays = std::collections::HashMap::new();
    for _ in 0..count {
        assert_eq!(&bytes[at..at + 4], b"PK\x01\x02");
        let (size, name_len, local) = (u32_at(at + 24), u16_at(at + 28), u32_at(at + 42));
        let name = String::from_utf8(bytes[at + 46..at + 46 + name_len].to_vec()).unwrap();
        let npy = local + 30 + u16_at(local + 26) + u16_at(local + 28);
        assert_eq!(&bytes[npy..npy + 8], b"\x93NUMPY\x01\x00", "{name}");
        let header_len = u16_at(npy + 8);
        let header = String::from_utf8(bytes[npy + 10..npy + 10 + header_len].to_vec()).unwrap();
        let shape = header.split("'shape': (").nth(1).unwrap().split(')').next().unwrap();
        let shape: Vec<usize> = shape.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse().unwrap()).collect();
        arrays.insert(name.trim_end_matches(".npy").to_string(), (shape, bytes[npy + 10 + header_len..npy + size].to_vec()));
        at += 46 + name_len + u16_at(at + 30) + u16_at(at + 32);
    }
    arrays
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// --attention-heads: each pooling head's own weights beside the composite, the same numbers in every output.
#[test]
fn the_heads_own_attention_weights() {
    let dir = temp_dir("heads");
    let model = tiny_model();
    let long = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ".repeat(40); // 1,320 residues: several windows
    let seqs = ["MKTAYIAKQRQISFVKSHFSRQ", "M", "MKTA", long.as_str()];
    let fasta = dir.join("in.fasta");
    std::fs::write(&fasta, format!(">one\n{}\n>single\n{}\n>four\n{}\n>long\n{}\n", seqs[0], seqs[1], seqs[2], seqs[3])).unwrap();
    let finch = |args: &[&str]| {
        let o = Command::new(finch_bin()).arg(&fasta).args(["--device", "cpu", "--model"]).arg(&model).args(args).current_dir(&dir).output().unwrap();
        (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
    };
    // JSON Lines: as --attention, and a list per head, each of a weight per residue
    let (ok, composite, err) = finch(&["--format", "jsonl", "--attention"]);
    assert!(ok && !composite.contains("attention_heads"), "{err}");
    let (ok, with, err) = finch(&["--format", "jsonl", "--attention-heads"]);
    assert!(ok, "{err}");
    let mut own: Vec<Vec<Vec<f32>>> = Vec::new(); // protein, head, residue
    for ((line, before), seq) in with.lines().zip(composite.lines()).zip(seqs) {
        let (start, heads) = line.split_once(",\"attention_heads\":[[").expect(line);
        assert_eq!(format!("{start}}}"), before);
        let heads: Vec<Vec<f32>> = heads.trim_end_matches("]]}").split("],[").map(|h| h.split(',').map(|v| v.parse().unwrap()).collect()).collect();
        let weights: Vec<f32> = start.split_once(",\"attention\":[").unwrap().1.trim_end_matches(']').split(',').map(|v| v.parse().unwrap()).collect();
        let n = seq.len();
        assert!(heads.len() > 1 && heads.iter().all(|h| h.len() == n) && weights.len() == n, "{} heads", heads.len());
        // each head's weights average 1, and the composite is the heads' mix by sharpness
        let (mut mix, mut total) = (vec![0f64; n], 0f64);
        for h in &heads {
            let mean = h.iter().sum::<f32>() / n as f32;
            assert!((mean - 1.0).abs() < 1e-3 && h.iter().all(|&v| v >= 0.0), "a head's mean {mean}");
            let entropy: f64 = h.iter().map(|&v| v as f64 / n as f64).filter(|&q| q > 0.0).map(|q| -q * q.ln()).sum();
            let sharp = if n > 1 { (1.0 - (entropy / (n as f64).ln()).clamp(0.0, 1.0)).max(0.02).powi(2) } else { 1.0 };
            total += sharp;
            mix.iter_mut().zip(h).for_each(|(o, &v)| *o += sharp * v as f64);
        }
        let worst = mix.iter().zip(&weights).map(|(a, &b)| (a / total - b as f64).abs() / (1.0 + b as f64)).fold(0.0f64, f64::max);
        assert!(worst < 5e-3, "{n} residues: the composite is not the heads' mix ({worst})");
        own.push(heads);
    }
    assert_eq!(own.len(), 4);
    let heads = own[0].len();
    assert!(own.iter().all(|p| p.len() == heads) && own[1].iter().all(|h| h == &[1.0]));
    assert!(own[3].iter().any(|h| h != &own[3][0]), "the heads' weights are all the same");
    let (ok, array, err) = finch(&["--format", "json", "--top", "1", "--attention-heads"]);
    assert!(ok && array.matches("\"attention_heads\":[[").count() == 4 && array.matches("\"attention\":[").count() == 4, "{err}");
    let text = |p: usize, j: usize| own[p][j].iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" ");

    // printed: a line per head after the composite's
    let (ok, printed, err) = finch(&["--top", "2", "--attention-heads"]);
    assert!(ok, "{err}");
    assert_eq!(printed.lines().filter(|l| l.starts_with("attention  ")).count(), 4);
    let lines: Vec<&str> = printed.lines().filter(|l| l.starts_with("attention head ")).collect();
    assert_eq!(lines.len(), 4 * heads);
    assert_eq!(lines[0], format!("attention head 1  {}", text(0, 0)));
    assert_eq!(lines[2 * heads + heads - 1], format!("attention head {heads}  {}", text(2, heads - 1)));

    // the second table: a fourth column, the heads separated by |; the table itself as ever
    let (ok, _, err) = finch(&["-o", "plain.tsv"]);
    assert!(ok, "{err}");
    let (ok, _, err) = finch(&["-o", "with.tsv", "--attention-heads"]);
    assert!(ok, "{err}");
    assert_eq!(std::fs::read(dir.join("plain.tsv")).unwrap(), std::fs::read(dir.join("with.tsv")).unwrap());
    let side = std::fs::read_to_string(dir.join("with.attention.tsv")).unwrap();
    let rows: Vec<Vec<&str>> = side.lines().map(|l| l.split('\t').collect()).collect();
    assert_eq!(rows[0], ["protein_id", "sequence", "attention", "attention_heads"]);
    assert_eq!(rows.len(), 5);
    for (p, row) in rows[1..].iter().enumerate() {
        assert_eq!(row[1], seqs[p]);
        assert_eq!(row[3], (0..heads).map(|j| text(p, j)).collect::<Vec<_>>().join("|"));
    }

    // the .npz: a row per residue, a column per head
    let (ok, _, err) = finch(&["-o", "scores.npz", "--attention-heads"]);
    assert!(ok, "{err}");
    let arrays = npz_arrays(&std::fs::read(dir.join("scores.npz")).unwrap());
    let residues: usize = seqs.iter().map(|s| s.len()).sum();
    assert_eq!(arrays["attention"].0, [residues]);
    assert_eq!(arrays["attention_heads"].0, [residues, heads]);
    let got = floats(&arrays["attention_heads"].1);
    let mut r = 0;
    for p in &own {
        for i in 0..p[0].len() {
            for (j, h) in p.iter().enumerate() {
                assert!((got[r * heads + j] - h[i]).abs() < 6e-5, "residue {r}, head {j}: {} and {}", got[r * heads + j], h[i]);
            }
            r += 1;
        }
    }
    // the rest of the file as with --attention alone
    let (ok, _, err) = finch(&["-o", "composite.npz", "--attention"]);
    assert!(ok, "{err}");
    let fewer = npz_arrays(&std::fs::read(dir.join("composite.npz")).unwrap());
    assert!(!fewer.contains_key("attention_heads") && fewer.len() + 1 == arrays.len());
    assert!(fewer.iter().all(|(name, a)| &arrays[name] == a));
    // a table on the standard output has no place for them either
    let (ok, out, err) = finch(&["--format", "tsv", "--attention-heads"]);
    assert!(!ok && out.is_empty() && err.contains("--attention with a table"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn attention_weights_and_the_npz_matrix() {
    let dir = temp_dir("matrix");
    let model = tiny_model();
    let long = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ".repeat(40); // 1,320 residues: several windows
    let seqs = ["MKTAYIAKQRQISFVKSHFSRQ", "M", long.as_str()];
    let fasta = dir.join("in.fasta");
    std::fs::write(&fasta, format!(">sp|P1|ONE first\n{}\n>single\n{}\n>long\n{}\n", seqs[0], seqs[1], seqs[2])).unwrap();
    let finch = |args: &[&str]| {
        let o = Command::new(finch_bin()).arg(&fasta).args(["--device", "cpu", "--model"]).arg(&model).args(args).current_dir(&dir).output().unwrap();
        (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
    };

    // JSON Lines: the sequence and a weight per residue, the protein's average 1; the rest as without --attention
    let (ok, plain, err) = finch(&["--format", "jsonl", "--min-score", "0"]);
    assert!(ok && !plain.contains("attention"), "{err}");
    let (ok, with, err) = finch(&["--format", "jsonl", "--min-score", "0", "--attention"]);
    assert!(ok, "{err}");
    let mut weights: Vec<Vec<f32>> = Vec::new();
    for ((line, before), seq) in with.lines().zip(plain.lines()).zip(seqs) {
        let (terms, more) = line.split_once(",\"sequence\":").expect(line);
        assert_eq!(format!("{terms}}}"), before);
        let (sequence, values) = more.split_once(",\"attention\":[").expect(more);
        assert_eq!(sequence, format!("\"{seq}\""));
        let values: Vec<f32> = values.trim_end_matches("]}").split(',').map(|v| v.parse().unwrap()).collect();
        assert_eq!(values.len(), seq.len());
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        assert!((mean - 1.0).abs() < 1e-3 && values.iter().all(|&v| v >= 0.0), "mean {mean}");
        weights.push(values);
    }
    assert_eq!(weights.len(), 3);
    assert_eq!(weights[1], [1.0]);
    assert!(weights[2].iter().any(|&v| v > 1.05), "a long protein's weights are not all alike");
    // a JSON array too
    let (ok, array, err) = finch(&["--format", "json", "--top", "1", "--attention"]);
    assert!(ok && array.matches("\"attention\":[").count() == 3 && array.trim_end().ends_with(']'), "{err}");

    // printed: a line after each protein's terms, the same numbers
    let (ok, printed, err) = finch(&["--top", "2", "--attention"]);
    assert!(ok, "{err}");
    let lines: Vec<&str> = printed.lines().filter(|l| l.starts_with("attention  ")).collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[1], "attention  1.0000");
    assert!(with.lines().next().unwrap().contains(&lines[0]["attention  ".len()..].replace(' ', ",")));

    // a table in a file: unchanged, and the weights in a second table beside it; a .csv beside a .csv
    for ext in ["tsv", "csv", "gaf"] {
        let (ok, _, err) = finch(&["-o", &format!("plain.{ext}")]);
        assert!(ok, "{err}");
        let (ok, _, err) = finch(&["-o", &format!("with.{ext}"), "--attention"]);
        assert!(ok, "{err}");
        assert_eq!(std::fs::read(dir.join(format!("plain.{ext}"))).unwrap(), std::fs::read(dir.join(format!("with.{ext}"))).unwrap());
        let side_ext = if ext == "csv" { "csv" } else { "tsv" };
        let side = std::fs::read_to_string(dir.join(format!("with.attention.{side_ext}"))).unwrap();
        let sep = if ext == "csv" { ',' } else { '\t' };
        let rows: Vec<Vec<&str>> = side.lines().map(|l| l.split(sep).collect()).collect();
        assert_eq!(rows[0], ["protein_id", "sequence", "attention"]);
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[1][..2], ["sp|P1|ONE", seqs[0]]);
        assert_eq!(rows[3][2].split(' ').count(), 1320);
        assert_eq!(rows[1][2], lines[0]["attention  ".len()..].to_string());
        assert!(!dir.join(format!("plain.attention.{side_ext}")).exists());
    }
    // a table on the standard output has no place for them: refused before anything is written
    for args in [&["--format", "tsv", "--attention"][..], &["-o", "-", "--attention"][..]] {
        let (ok, out, err) = finch(args);
        assert!(!ok && out.is_empty() && err.contains("--attention with a table"), "{err}");
    }

    // the .npz: every term's score for every protein, as the tables have them to four decimals
    let (ok, _, err) = finch(&["-o", "scores.npz", "--attention"]);
    assert!(ok, "{err}");
    assert!(!dir.join("scores.npz.partial").exists() && !dir.join("scores.attention.tsv").exists());
    let arrays = npz_arrays(&std::fs::read(dir.join("scores.npz")).unwrap());
    let mut names: Vec<&str> = arrays.keys().map(String::as_str).collect();
    names.sort();
    assert_eq!(names, ["attention", "finch_version", "go_ids", "go_names", "lengths", "model", "protein_ids", "raw_scores", "residues", "scores"]);
    // what wrote it (a string each, of no dimension), and the residue each weight is for
    let one = |name: &str| -> String {
        assert!(arrays[name].0.is_empty(), "{name}: {:?}", arrays[name].0);
        arrays[name].1.chunks_exact(4).map(|c| char::from_u32(u32::from_le_bytes(c.try_into().unwrap())).unwrap()).collect()
    };
    assert_eq!(one("finch_version"), env!("CARGO_PKG_VERSION"));
    assert!(!one("model").is_empty());
    assert_eq!(arrays["residues"].1, seqs.concat().as_bytes());
    let terms = arrays["go_ids"].0[0];
    assert!(terms > 1);
    assert_eq!(arrays["scores"].0, [3, terms]);
    assert_eq!(arrays["raw_scores"].0, [3, terms]);
    assert_eq!(arrays["protein_ids"].0, [3]);
    assert_eq!(arrays["go_names"].0, [terms]);
    let lengths: Vec<i32> = arrays["lengths"].1.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(lengths, [22, 1, 1320]);
    let text = |a: &(Vec<usize>, Vec<u8>), i: usize| -> String {
        let width = a.1.len() / 4 / a.0[0];
        a.1[i * width * 4..(i + 1) * width * 4].chunks_exact(4).map(|c| char::from_u32(u32::from_le_bytes(c.try_into().unwrap())).unwrap()).filter(|&c| c != '\0').collect()
    };
    assert_eq!((0..3).map(|i| text(&arrays["protein_ids"], i)).collect::<Vec<_>>(), ["sp|P1|ONE", "single", "long"]);
    let go: Vec<String> = (0..terms).map(|j| text(&arrays["go_ids"], j)).collect();
    let (scores, raw) = (floats(&arrays["scores"].1), floats(&arrays["raw_scores"].1));
    assert!(scores.iter().zip(&raw).all(|(s, r)| s >= r && (0.0..=1.0).contains(s)), "propagated scores are at least the raw ones");
    let (ok, _, err) = finch(&["-o", "all.tsv", "--min-score", "0"]);
    assert!(ok, "{err}");
    let table = std::fs::read_to_string(dir.join("all.tsv")).unwrap();
    let mut seen = 0;
    for row in table.lines().skip(1) {
        let f: Vec<&str> = row.split('\t').collect();
        let p = ["sp|P1|ONE", "single", "long"].iter().position(|&id| id == f[0]).unwrap();
        let j = go.iter().position(|g| g == f[1]).unwrap();
        assert_eq!(text(&arrays["go_names"], j), f[2]);
        let (s, r): (f32, f32) = (f[3].parse().unwrap(), f[4].parse().unwrap());
        assert!((scores[p * terms + j] - s).abs() < 6e-5 && (raw[p * terms + j] - r).abs() < 6e-5, "{row}");
        seen += 1;
    }
    assert_eq!(seen, 3 * terms);
    // its attention: the proteins' weights one after another, as the JSON has them to four decimals
    let all: Vec<f32> = weights.concat();
    let got = floats(&arrays["attention"].1);
    assert_eq!(got.len(), 22 + 1 + 1320);
    assert!(got.iter().zip(&all).all(|(a, b)| (a - b).abs() < 6e-5));
    // without --attention: no such array; from the standard input: the same file
    let (ok, _, err) = finch(&["--format", "npz", "-o", "plain.bin"]);
    assert!(ok, "{err}");
    let plain_arrays = npz_arrays(&std::fs::read(dir.join("plain.bin")).unwrap());
    assert!(!plain_arrays.contains_key("attention") && !plain_arrays.contains_key("residues") && plain_arrays["scores"].1 == arrays["scores"].1);
    let mut child = Command::new(finch_bin()).args(["-", "--device", "cpu", "-o", "piped.npz", "--model"]).arg(&model).current_dir(&dir)
        .stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(&std::fs::read(&fasta).unwrap()).unwrap();
    assert!(child.wait().unwrap().success());
    assert_eq!(std::fs::read(dir.join("piped.npz")).unwrap(), std::fs::read(dir.join("plain.bin")).unwrap());
    // refusals: no name, the standard output, options that choose terms; nothing is left behind
    for (args, said) in [(&["--format", "npz"][..], "needs a name"), (&["--format", "npz", "-o", "-"][..], "needs a name"),
                         (&["-o", "no.npz", "--top", "5"][..], "every term"), (&["-o", "no.npz", "--no-parents"][..], "every term")] {
        let (ok, out, err) = finch(args);
        assert!(!ok && out.is_empty() && err.contains(said), "{args:?}: {err}");
    }
    assert!(!dir.join("no.npz").exists() && !dir.join("no.npz.partial").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
