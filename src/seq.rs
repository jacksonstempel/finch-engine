//! Input sequences: FASTA reading, cleaning, tokens and windows (as the PyTorch reference, predict.py).
use crate::weights::Model;

/// One record of a FASTA text: the id (the header's first word; "query" for a text without headers, `seqN` for an
/// empty header), the header line after '>' as written, and the sequence as written (its lines joined).
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    pub id: String,
    pub header: String,
    pub seq: String,
}

/// The lines of a text: split at "\n", "\r\n" and a lone "\r" (old Mac files), as Python's universal newlines split
/// them (predict.py reads files so).
fn lines(text: &str) -> impl Iterator<Item = &str> {
    text.split(['\n', '\r'])
}

/// The records of a FASTA text. A text without any '>' header is a UniProt or EMBL text entry (the sequences after
/// "SQ"), a GenBank/GenPept entry (after "ORIGIN"), or else one sequence called "query" if it is made of letters
/// (digits, gaps and spaces allowed: a sequence as pages show it); any other text is refused. Refuses text with NUL
/// bytes (a binary file, or UTF-16 that `decode` could not recognize).
pub fn read_records(text: &str) -> Result<Vec<Record>, String> {
    if text.starts_with("\u{1f}\u{8b}") {
        return Err("a gzip-compressed file: unzip it first".to_string());
    }
    if text.contains('\0') {
        return Err("not a text file; give a plain FASTA file".to_string());
    }
    if !lines(text).any(|l| l.trim_start().starts_with('>')) {
        if let Some(records) = flat_file(text) {
            return Ok(records);
        }
        if text.chars().any(|c| !(c.is_alphabetic() || c.is_ascii_digit() || c.is_whitespace() || "*-.".contains(c))) {
            return Err("not a FASTA file and not a sequence".to_string());
        }
        return Ok(vec![Record { id: "query".to_string(), header: "query".to_string(), seq: text.to_string() }]);
    }
    let mut out: Vec<Record> = Vec::new();
    for line in lines(text).map(str::trim).filter(|l| !l.is_empty()) {
        if let Some(header) = line.strip_prefix('>') {
            let id = header.split_whitespace().next().map(str::to_string).unwrap_or_else(|| format!("seq{}", out.len()));
            out.push(Record { id, header: header.to_string(), seq: String::new() });
        } else {
            match out.last_mut() {
                Some(r) => r.seq.push_str(line),
                None => return Err("sequence data before the first '>' header".to_string()),
            }
        }
    }
    Ok(out)
}

/// The entries of a UniProt/EMBL text file (ID, AC, ..., SQ, the sequence, //) or a GenBank/GenPept file (LOCUS, ...,
/// ORIGIN, the numbered sequence, //); None if the text is neither. The id: the first accession (AC), else the
/// entry name (ID, LOCUS).
fn flat_file(text: &str) -> Option<Vec<Record>> {
    let first = lines(text).find(|l| !l.trim().is_empty())?;
    let genbank = first.starts_with("LOCUS ");
    if !genbank && !first.starts_with("ID   ") {
        return None;
    }
    let (mut out, mut name, mut acc, mut seq, mut in_seq) = (Vec::new(), String::new(), String::new(), String::new(), false);
    let word = |l: &str| l.split(|c: char| c.is_whitespace() || c == ';').filter(|w| !w.is_empty()).nth(1).unwrap_or("").to_string();
    let end = |out: &mut Vec<Record>, name: &mut String, acc: &mut String, seq: &mut String| {
        if !name.is_empty() || !acc.is_empty() || !seq.is_empty() {
            let id = [std::mem::take(acc), std::mem::take(name)].into_iter().find(|s| !s.is_empty()).unwrap_or_else(|| format!("seq{}", out.len()));
            out.push(Record { id: id.clone(), header: id, seq: std::mem::take(seq) });
        }
    };
    for line in lines(text) {
        if line.starts_with("//") {
            end(&mut out, &mut name, &mut acc, &mut seq);
            in_seq = false;
        } else if in_seq {
            seq.push_str(line);
        } else if (genbank && line.starts_with("ORIGIN")) || (!genbank && line.starts_with("SQ   ")) {
            in_seq = true;
        } else if line.starts_with("LOCUS ") || line.starts_with("ID   ") {
            name = word(line);
        } else if line.starts_with("AC   ") && acc.is_empty() {
            acc = word(line);
        }
    }
    end(&mut out, &mut name, &mut acc, &mut seq);
    (!out.is_empty()).then_some(out)
}

/// Longest protein finch takes, in residues (the longest known proteins have about 36,000). Longer inputs are
/// almost always a mistake (a file without '>' headers read as one sequence, or a file that is not FASTA); refusing
/// them keeps memory and time bounded.
pub const MAX_RESIDUES: usize = 100_000;

/// Records left out of a prediction, by id.
#[derive(Debug, Default, PartialEq)]
pub struct Skipped {
    pub empty: Vec<String>,      // nothing, or no amino-acid letter at all (only X, digits, punctuation)
    pub nucleotide: Vec<String>, // DNA or RNA
}

/// Whether a cleaned sequence contains at least one standard amino-acid letter.
pub fn has_amino_acid(seq: &str) -> bool {
    seq.chars().any(|c| "ACDEFGHIKLMNPQRSTVWY".contains(c))
}

/// A DNA or RNA sequence: at least 20 letters, 90% of them A, C, G, T, U or N, with at least three of the four bases
/// at 5% or more each (so that a low-complexity protein, poly-N or poly-A, is not taken for one).
pub fn is_nucleotide(seq: &str) -> bool {
    let n = seq.chars().count();
    let count = |set: &str| seq.chars().filter(|c| set.contains(*c)).count();
    let bases = ["A", "C", "G", "TU"].iter().filter(|b| count(b) * 20 >= n).count();
    n >= 20 && count("ACGTUN") * 10 >= n * 9 && bases >= 3
}

/// The ids given so far, for `dedup_ids`: a whole input's, or a stream's across its batches.
#[derive(Default)]
struct Ids {
    seen: std::collections::HashSet<String>,
    next_k: std::collections::HashMap<String, usize>, // the next suffix to try for a repeated id
}

/// Make repeated record ids unique (the second "a" becomes "a_2"), without taking an id already present in `records`
/// or given before (`ids`, which then holds these too).
fn dedup_ids(records: &mut [Record], ids: &mut Ids) {
    let taken: std::collections::HashSet<String> = records.iter().map(|r| r.id.clone()).collect();
    for r in records {
        if !ids.seen.insert(r.id.clone()) {
            let k = ids.next_k.entry(r.id.clone()).or_insert(2);
            let id = loop {
                let candidate = format!("{}_{k}", r.id);
                *k += 1;
                if !taken.contains(&candidate) && !ids.seen.contains(&candidate) {
                    break candidate;
                }
            };
            ids.seen.insert(id.clone());
            r.id = id;
        }
    }
}

/// The proteins to predict from the records of a FASTA text: sequences cleaned (`clean`); empty ones (no amino-acid
/// letter) and DNA/RNA left out; repeated ids made unique (the second "a" becomes "a_2"). An error if one is longer
/// than MAX_RESIDUES, or if every sequence is DNA/RNA; no proteins at all is not an error (an empty input).
pub fn proteins(records: Vec<Record>) -> Result<(Vec<Record>, Skipped), String> {
    let total = records.len();
    let mut skipped = Skipped::default();
    let mut out = Vec::new();
    for r in records {
        let seq = clean(&r.seq);
        if !has_amino_acid(&seq) {
            skipped.empty.push(r.id);
        } else if is_nucleotide(&seq) {
            skipped.nucleotide.push(r.id);
        } else {
            out.push(Record { seq, ..r });
        }
    }
    if out.is_empty() && !skipped.nucleotide.is_empty() {
        return Err("DNA or RNA: finch takes protein sequences".to_string());
    }
    if let Some(r) = out.iter().find(|r| r.seq.chars().count() > MAX_RESIDUES) {
        let why = if r.id == "query" && total == 1 { " (a text without '>' headers is read as one sequence)" } else { "" };
        return Err(format!("{} has {} residues; finch takes proteins of at most {MAX_RESIDUES}{why}", r.id, r.seq.chars().count()));
    }
    dedup_ids(&mut out, &mut Ids::default());
    Ok((out, skipped))
}

/// Summary of records skipped or flagged while streaming FASTA lazily from a reader (`StreamReader`).
#[derive(Debug, Default)]
pub struct StreamStats {
    pub empty_count: usize,
    pub empty_sample: Vec<String>,
    pub nucleotide_count: usize,
    pub nucleotide_sample: Vec<String>,
    pub odd_count: usize,
    pub odd_first: Option<String>,
}

/// One event yielded by `StreamReader::next_event`.
pub enum StreamEvent {
    /// A batch of cleaned proteins flushed by token budget, blank line (non-delimited), or EOF.
    Batch(Vec<Record>),
    /// End of a blank-line-delimited request (`FINCH_STREAM_DELIM=1`): remaining records or a per-request error.
    DelimEnd(Result<Vec<Record>, String>),
    /// Interactive `@<path>` file directive (`FINCH_STREAM_DELIM=1`).
    File(String),
    /// `%npz <path>` before a request (`FINCH_STREAM_DELIM=1`): that request's scores go to this .npz file (the
    /// Python Session's predict_matrix), and its answer is one line that says so.
    Matrix(String),
}

enum StreamMode {
    Start,
    Fasta,
    NonFasta(String),
}

/// Lazy streaming FASTA reader for `finch -`: yields batches of cleaned, validated proteins in constant RAM.
///
/// A batch flushes when:
/// - a blank line arrives while at least one complete sequence is buffered (interactive request boundary),
/// - accumulated window tokens reach `budget` (constant-RAM streaming of arbitrarily large Unix pipes), or
/// - EOF is reached (also handles bare sequences without '>' headers and UniProt/GenBank flat entries).
pub struct StreamReader<R> {
    reader: R,
    buf: Vec<u8>,
    pending: std::collections::VecDeque<String>,
    first_chunk: bool,
    delim: bool,
    mode: StreamMode,
    current: Option<Record>,
    record_count: usize,
    ready: Vec<Record>,
    ready_tokens: usize,
    req_valid: usize,
    req_empty: Vec<String>,
    req_nuc: usize,
    // the ids written so far (the whole stream's; a request's with `delim`): ids stay unique across batches, at the
    // cost of tens of bytes per protein
    ids: Ids,
    blank_ended: Option<String>, // the record a blank line ended, until the next header (for its error message)
    eof: bool,
    pub stats: StreamStats,
}

impl<R: std::io::BufRead> StreamReader<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            buf: Vec::with_capacity(4096),
            pending: std::collections::VecDeque::new(),
            first_chunk: true,
            delim: false,
            mode: StreamMode::Start,
            current: None,
            record_count: 0,
            ready: Vec::new(),
            ready_tokens: 0,
            req_valid: 0,
            req_empty: Vec::new(),
            req_nuc: 0,
            ids: Ids::default(),
            blank_ended: None,
            eof: false,
            stats: StreamStats::default(),
        }
    }

    pub fn with_delim(mut self, delim: bool) -> Self {
        self.delim = delim;
        self
    }

    fn reset_req(&mut self) {
        self.mode = StreamMode::Start;
        self.current = None;
        self.ready.clear();
        self.ready_tokens = 0;
        self.req_valid = 0;
        self.req_empty.clear();
        self.req_nuc = 0;
        self.ids = Ids::default();
    }

    /// A request that cannot be read (`FINCH_STREAM_DELIM`): its error is its answer; `drain`: the rest of it, up to
    /// its blank line, is skipped first.
    fn failed_req(&mut self, e: String, drain: bool) -> StreamEvent {
        if drain {
            self.drain_to_blank();
        }
        self.reset_req();
        StreamEvent::DelimEnd(Err(e))
    }

    /// Drains lines up to and including the next blank line (or EOF) after an interactive error or `@path`.
    fn drain_to_blank(&mut self) {
        while let Ok(Some(line)) = self.next_line() {
            if line.trim().is_empty() {
                break;
            }
        }
    }

    fn make_record(&mut self, header: &str) -> Record {
        let id = header.split_whitespace().next().map(str::to_string).unwrap_or_else(|| format!("seq{}", self.record_count));
        self.record_count += 1;
        Record { id, header: header.to_string(), seq: String::new() }
    }

    fn push_cleaned(&mut self, r: Record, window: usize) -> Result<(), String> {
        let seq = clean(&r.seq);
        if !has_amino_acid(&seq) {
            self.stats.empty_count += 1;
            if self.stats.empty_sample.len() < 4 {
                self.stats.empty_sample.push(r.id.clone());
            }
            if self.delim {
                self.req_empty.push(r.id);
            }
        } else if is_nucleotide(&seq) {
            self.stats.nucleotide_count += 1;
            if self.stats.nucleotide_sample.len() < 4 {
                self.stats.nucleotide_sample.push(r.id);
            }
            if self.delim {
                self.req_nuc += 1;
            }
        } else {
            let len = seq.chars().count();
            if len > MAX_RESIDUES {
                return Err(format!("{} has {len} residues; finch takes proteins of at most {MAX_RESIDUES}", r.id));
            }
            if seq.chars().any(|c| !c.is_alphabetic()) {
                self.stats.odd_count += 1;
                if self.stats.odd_first.is_none() {
                    self.stats.odd_first = Some(r.id.clone());
                }
            }
            let tokens: usize = windows(len, window).iter().map(|&(_, s)| s + 2).sum();
            self.ready_tokens += tokens;
            self.req_valid += 1;
            self.ready.push(Record { seq, ..r });
        }
        Ok(())
    }

    fn take_ready(&mut self) -> Vec<Record> {
        let mut out = std::mem::take(&mut self.ready);
        self.ready_tokens = 0;
        dedup_ids(&mut out, &mut self.ids);
        out
    }

    fn finish_delim_req(&mut self) -> StreamEvent {
        let out = self.take_ready();
        let res = if self.req_valid == 0 && self.req_nuc > 0 {
            Err("DNA or RNA: finch takes protein sequences".to_string())
        } else if self.req_valid == 0 && !self.req_empty.is_empty() {
            let n = self.req_empty.len();
            let sample = format!("{}{}", self.req_empty[..n.min(3)].join(", "), if n > 3 { ", ..." } else { "" });
            Err(format!("no protein sequences ({} without amino-acid letters: {sample})", if n == 1 { "the one".to_string() } else { format!("all {n}") }))
        } else {
            Ok(out)
        };
        self.reset_req();
        StreamEvent::DelimEnd(res)
    }

    /// The end of a request without '>' headers (`FINCH_STREAM_DELIM`: a bare sequence, UniProt or GenBank entries):
    /// read as a file is, and answered like a FASTA request, its error as its answer.
    fn finish_delim_text(&mut self, text: &str, window: usize) -> StreamEvent {
        let records = match read_records(text) {
            Ok(records) => records,
            Err(e) => return self.failed_req(e, false),
        };
        for r in records {
            if let Err(e) = self.push_cleaned(r, window) {
                return self.failed_req(e, false);
            }
        }
        self.finish_delim_req()
    }

    /// Reads the next raw line (handling UTF-8 BOM, Latin-1 fallback, CRLF, and lone CR). Returns `Ok(None)` at EOF.
    fn next_line(&mut self) -> Result<Option<String>, String> {
        if let Some(line) = self.pending.pop_front() {
            return Ok(Some(line));
        }
        if self.eof {
            return Ok(None);
        }
        self.buf.clear();
        let n = self.reader.read_until(b'\n', &mut self.buf).map_err(|e| format!("standard input: {e}"))?;
        if n == 0 {
            self.eof = true;
            return Ok(None);
        }
        let mut slice: &[u8] = &self.buf;
        if self.first_chunk {
            self.first_chunk = false;
            if slice.starts_with(&[0x1f, 0x8b]) {
                return Err("a gzip-compressed file: unzip it first".to_string());
            }
            if let Some(rest) = slice.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
                slice = rest;
            }
        }
        if slice.contains(&0) {
            return Err("not a text file; give a plain FASTA file".to_string());
        }
        if slice.ends_with(b"\n") {
            slice = &slice[..slice.len() - 1];
        }
        if slice.ends_with(b"\r") {
            slice = &slice[..slice.len() - 1];
        }
        let line = match std::str::from_utf8(slice) {
            Ok(s) => s.to_string(),
            Err(_) => slice.iter().map(|&b| b as char).collect(),
        };
        if line.contains('\r') {
            let mut parts = line.split('\r');
            let first = parts.next().unwrap_or("").to_string();
            for p in parts {
                self.pending.push_back(p.to_string());
            }
            return Ok(Some(first));
        }
        Ok(Some(line))
    }

    /// Returns the next streaming event, or `Ok(None)` at EOF.
    pub fn next_event(&mut self, window: usize, budget: usize) -> Result<Option<StreamEvent>, String> {
        let budget = budget.max(1);
        loop {
            let Some(raw_line) = self.next_line()? else {
                // EOF
                match std::mem::replace(&mut self.mode, StreamMode::Start) {
                    StreamMode::Start => return Ok(None),
                    StreamMode::NonFasta(text) => {
                        if self.delim {
                            return Ok(Some(self.finish_delim_text(&text, window)));
                        }
                        for r in read_records(&text)? {
                            self.push_cleaned(r, window)?;
                        }
                        return Ok((!self.ready.is_empty()).then(|| StreamEvent::Batch(self.take_ready())));
                    }
                    StreamMode::Fasta => {
                        if let Some(r) = self.current.take() {
                            if let Err(e) = self.push_cleaned(r, window) {
                                return if self.delim { Ok(Some(self.failed_req(e, false))) } else { Err(e) };
                            }
                        }
                        return if self.delim {
                            Ok(Some(self.finish_delim_req()))
                        } else {
                            Ok((!self.ready.is_empty()).then(|| StreamEvent::Batch(self.take_ready())))
                        };
                    }
                }
            };
            match &mut self.mode {
                StreamMode::Start => {
                    let trimmed = raw_line.trim();
                    if trimmed.is_empty() {
                        if self.delim {
                            return Ok(Some(self.finish_delim_req()));
                        }
                        continue;
                    }
                    if self.delim {
                        // the path as sent, spaces included (only the line ending is gone)
                        if let Some(path) = raw_line.strip_prefix('@') {
                            let path = path.to_string();
                            self.drain_to_blank();
                            return Ok(Some(StreamEvent::File(path)));
                        }
                        // the request follows on the next line
                        if let Some(path) = raw_line.strip_prefix("%npz ") {
                            return Ok(Some(StreamEvent::Matrix(path.to_string())));
                        }
                    }
                    if let Some(header) = trimmed.strip_prefix('>') {
                        self.mode = StreamMode::Fasta;
                        self.current = Some(self.make_record(header));
                    } else {
                        let mut text = raw_line;
                        text.push('\n');
                        self.mode = StreamMode::NonFasta(text);
                    }
                }
                StreamMode::NonFasta(text) => {
                    if self.delim && raw_line.trim().is_empty() {
                        // its blank line ends this request too: without it the request was answered only at the end
                        // of the input, and the next request's '>' header made the whole text an error that ended finch
                        let text = std::mem::take(text);
                        return Ok(Some(self.finish_delim_text(&text, window)));
                    }
                    text.push_str(&raw_line);
                    text.push('\n');
                }
                StreamMode::Fasta => {
                    let trimmed = raw_line.trim();
                    if trimmed.is_empty() {
                        if self.delim {
                            if let Some(r) = self.current.take() {
                                if let Err(e) = self.push_cleaned(r, window) {
                                    return Ok(Some(self.failed_req(e, false)));
                                }
                            }
                            return Ok(Some(self.finish_delim_req()));
                        }
                        if self.current.as_ref().is_some_and(|r| !r.seq.is_empty()) {
                            if let Some(r) = self.current.take() {
                                self.blank_ended = Some(r.id.clone());
                                self.push_cleaned(r, window)?;
                            }
                        }
                        if !self.ready.is_empty() {
                            return Ok(Some(StreamEvent::Batch(self.take_ready())));
                        }
                    } else if let Some(header) = trimmed.strip_prefix('>') {
                        if let Some(r) = self.current.take() {
                            if let Err(e) = self.push_cleaned(r, window) {
                                return if self.delim { Ok(Some(self.failed_req(e, true))) } else { Err(e) };
                            }
                        }
                        self.blank_ended = None;
                        self.current = Some(self.make_record(header));
                        if self.ready_tokens >= budget && !self.ready.is_empty() {
                            return Ok(Some(StreamEvent::Batch(self.take_ready())));
                        }
                    } else if let Some(r) = self.current.as_mut() {
                        r.seq.push_str(trimmed);
                    } else {
                        // a blank line flushes at once (an interactive input is answered when the user pauses), so
                        // in a stream it also ends the record it falls in: its first part has been predicted already
                        let e = match self.blank_ended.take() {
                            Some(id) => format!("a blank line inside record {id}: in `finch -` a blank line ends a record and \
                                                 sends it at once (remove blank lines inside records, or give the file by name)"),
                            None => "sequence data before the first '>' header".to_string(),
                        };
                        return if self.delim { Ok(Some(self.failed_req(e, true))) } else { Err(e) };
                    }
                }
            }
        }
    }

    /// Returns the next batch of cleaned, validated proteins, or `Ok(None)` when the stream reaches EOF.
    #[cfg(test)]
    pub fn next_batch(&mut self, window: usize, budget: usize) -> Result<Option<Vec<Record>>, String> {
        match self.next_event(window, budget)? {
            Some(StreamEvent::Batch(v)) => Ok(Some(v)),
            Some(StreamEvent::DelimEnd(r)) => r.map(Some),
            Some(StreamEvent::File(_) | StreamEvent::Matrix(_)) | None => Ok(None),
        }
    }
}

/// How many of these (cleaned) sequences contain characters that are not letters (digits, gaps, punctuation, a
/// '*' inside), and the first such sequence's index: they are read as unknown residues, which is rarely what was
/// meant (a GenBank-style file with position numbers, an alignment with gaps).
pub fn odd_characters(seqs: &[&str]) -> (usize, Option<usize>) {
    let odd: Vec<usize> = (0..seqs.len()).filter(|&i| seqs[i].chars().any(|c| !c.is_alphabetic())).collect();
    (odd.len(), odd.first().copied())
}

/// Text of an input file: UTF-8 (a byte-order mark is dropped), or UTF-16 with a byte-order mark (what Windows
/// PowerShell's `>` writes) or without one (ASCII text with every other byte 0); other bytes are read as Latin-1
/// rather than refused.
pub fn decode(bytes: &[u8]) -> String {
    let utf16 = |b: &[u8], le: bool| {
        let units: Vec<u16> = b.chunks_exact(2).map(|c| if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) }).collect();
        String::from_utf16_lossy(&units)
    };
    // UTF-16 without a mark: an even length, every byte at one parity 0 and none at the other
    let zero_at = |parity: usize| {
        bytes.len() >= 2 && bytes.len() % 2 == 0
            && bytes.iter().skip(parity).step_by(2).all(|&b| b == 0)
            && bytes.iter().skip(1 - parity).step_by(2).all(|&b| b != 0)
    };
    match bytes {
        [0xFF, 0xFE, rest @ ..] => utf16(rest, true),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, false),
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        _ if zero_at(1) => utf16(bytes, true),
        _ if zero_at(0) => utf16(bytes, false),
        _ => String::from_utf8(bytes.to_vec()).unwrap_or_else(|_| bytes.iter().map(|&b| b as char).collect()),
    }
}

/// Upper case; whitespace, digits (position numbers) and gaps ('-', '.') removed; one trailing stop '*' removed.
pub fn clean(seq: &str) -> String {
    let mut s: String = seq.chars().filter(|c| !c.is_whitespace() && !c.is_ascii_digit() && *c != '-' && *c != '.').flat_map(char::to_uppercase).collect();
    if s.ends_with('*') {
        s.pop();
    }
    s
}

/// One token per character; any character outside the vocabulary is <unk>.
pub fn tokens(m: &Model, seq: &str) -> Vec<u32> {
    seq.chars().map(|c| if c.is_ascii() { m.lut[c as usize] } else { m.unk }).collect()
}

/// Residues over which a window hands over to the next one; window starts are `window - OVERLAP` apart.
pub const OVERLAP: usize = 256;

/// (start, size) of the windows of a protein of `length` residues: one window up to `window` residues; otherwise
/// full windows starting at 0, window - OVERLAP, 2 (window - OVERLAP), ... and a last one that ends at the last
/// residue. When a protein grows past a point where the count changes, the new window is an existing one moved by
/// one residue, so no other window changes.
pub fn windows(length: usize, window: usize) -> Vec<(usize, usize)> {
    if length <= window {
        return vec![(0, length)];
    }
    let stride = window.saturating_sub(OVERLAP).max(1);
    let mut out: Vec<(usize, usize)> = (0..length - window).step_by(stride).map(|start| (start, window)).collect();
    out.push((length - window, window));
    out
}

/// Appends the residue states `x` (rows of `width`) of the window that starts at residue `start` to `states`, the
/// residue states of the protein up to the end of the previous window. The previous window hands over to this one
/// over its last n = min(overlap, OVERLAP) residues: there the state becomes (1 - w) * earlier + w * later with
/// w = 1 / (n + 1), ..., n / (n + 1); before them the earlier window's states stay, after them come this window's.
/// (predict.py's join(), with the same float32 operations.)
pub fn join(states: &mut Vec<f32>, x: &[f32], start: usize, width: usize) {
    let end = states.len() / width;
    assert!(start <= end, "windows must not leave a gap");
    let n = (end - start).min(OVERLAP);
    for r in end - n..end {
        let (earlier, later) = handover(end, start, r);
        let new = &x[(r - start) * width..(r - start + 1) * width];
        for (s, &y) in states[r * width..(r + 1) * width].iter_mut().zip(new) {
            *s = *s * earlier + y * later;
        }
    }
    states.extend_from_slice(&x[(end - start) * width..]);
}

/// The factors (earlier, later) of `join` at residue `r`, for a window that starts at `start` when the windows before
/// it end at `end`: (1, 0) before the hand-over, (0, 1) from `end` on. The one definition of the weights.
pub fn handover(end: usize, start: usize, r: usize) -> (f32, f32) {
    let n = (end - start).min(OVERLAP);
    let w = ((r + n + 1).saturating_sub(end).min(n + 1)) as f64 / (n + 1) as f64;
    ((1.0 - w) as f32, w as f32)
}

/// What `join` does, as one weight per window residue: the joined state of a residue is the sum over the windows
/// that hold it of weight * that window's state (a window's `later` factor there, times the `earlier` factors of the
/// windows after it). For a backend that joins on its own (the CUDA path's blend); most weights are 0 or 1.
pub fn join_weights(windows: &[(usize, usize)]) -> Vec<Vec<f32>> {
    let end = |k: usize| windows[k - 1].0 + windows[k - 1].1; // where the windows before window k end
    windows.iter().enumerate().map(|(k, &(start, size))| (start..start + size).map(|r| {
        let own = if k == 0 { 1.0 } else { handover(end(k), start, r).1 };
        (k + 1..windows.len()).fold(own, |w, j| w * handover(end(j), windows[j].0, r).0)
    }).collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn windows_overlap_and_end_at_the_last_residue() {
        assert_eq!(windows(1, 1022), [(0, 1)]);
        assert_eq!(windows(1022, 1022), [(0, 1022)]);
        assert_eq!(windows(1023, 1022), [(0, 1022), (1, 1022)]);
        assert_eq!(windows(1788, 1022), [(0, 1022), (766, 1022)]);
        assert_eq!(windows(1789, 1022), [(0, 1022), (766, 1022), (767, 1022)]);
        assert_eq!(windows(2045, 1022), [(0, 1022), (766, 1022), (1023, 1022)]);
        assert_eq!(windows(3000, 1022), [(0, 1022), (766, 1022), (1532, 1022), (1978, 1022)]);
        for length in [1023, 1500, 1789, 2554, 2555, 9000] {
            let w = windows(length, 1022);
            assert_eq!(w.len(), (length - OVERLAP).div_ceil(1022 - OVERLAP));
            assert_eq!(w.last().unwrap().0 + 1022, length);
            assert!(w.windows(2).all(|p| p[0].0 < p[1].0 && p[0].0 + 1022 - p[1].0 >= OVERLAP));
        }
    }
    #[test]
    fn join_hands_over_across_the_last_residues_of_the_earlier_window() {
        // three windows of constant states 1, 3 and 7 (width 2) over a protein of 1,790 residues
        let (length, width) = (1790, 2);
        let mut states = Vec::new();
        for (&(start, size), value) in windows(length, 1022).iter().zip([1f32, 3.0, 7.0]) {
            join(&mut states, &vec![value; size * width], start, width);
        }
        assert_eq!(states.len(), length * width);
        let at = |r: usize| states[r * width + 1];
        assert!((0..766).all(|r| at(r) == 1.0)); // window 0 alone
        assert!((1022..1532).all(|r| at(r) == 3.0)); // window 1 alone
        assert!((1788..1790).all(|r| at(r) == 7.0)); // window 2 alone, after window 1 ends
        for j in 0..256 {
            let w = (j + 1) as f64 / 257.0;
            assert_eq!(at(766 + j), 1.0 * (1.0 - w) as f32 + 3.0 * w as f32);
            assert_eq!(at(1532 + j), 3.0 * (1.0 - w) as f32 + 7.0 * w as f32);
        }
        // the same through the weights: residue by residue, the weighted sum of the windows' states
        let (wins, weights) = (windows(length, 1022), join_weights(&windows(length, 1022)));
        for r in 0..length {
            let terms = wins.iter().zip(&weights).zip([1f32, 3.0, 7.0]).filter(|((w, _), _)| (w.0..w.0 + w.1).contains(&r));
            let sum: f32 = terms.map(|((w, weight), value)| weight[r - w.0] * value).sum();
            assert_eq!(sum, at(r), "residue {r}");
        }
        assert!(weights.iter().flatten().all(|&w| (0.0..=1.0).contains(&w)));
        assert_eq!(join_weights(&[(0, 5)]), [[1.0; 5]]);
        // one window: the states are copied as they are
        let mut one = Vec::new();
        join(&mut one, &[0.5, -0.0, 2.0, 4.0], 0, 2);
        assert_eq!(one, [0.5, -0.0, 2.0, 4.0]);
    }
    /// (ids, sequences) of a FASTA text
    fn read_fasta(text: &str) -> Result<(Vec<String>, Vec<String>), String> {
        Ok(read_records(text)?.into_iter().map(|r| (r.id, r.seq)).unzip())
    }
    fn owned(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn clean_and_fasta() {
        assert_eq!(clean("mk t\nay*"), "MKTAY");
        assert_eq!(clean("MK**"), "MK*");
        let (ids, seqs) = read_fasta(">a desc\nMK\nTA\n\n>\nGG\n").unwrap();
        assert_eq!((ids, seqs), (vec!["a".to_string(), "seq1".to_string()], vec!["MKTA".to_string(), "GG".to_string()]));
        assert_eq!(read_fasta("MKTA\nYY").unwrap().1, ["MKTA\nYY"]);
        assert_eq!(read_fasta(&decode(b"\xEF\xBB\xBF>a\r\nMK\r\n")).unwrap(), (vec!["a".to_string()], vec!["MK".to_string()]));
        assert_eq!(decode(b"\xFF\xFE>\0a\0\r\0\n\0M\0K\0"), ">a\r\nMK");
        assert_eq!(decode(b"MK\xE9"), "MK\u{e9}");
    }

    #[test]
    fn line_endings_and_encodings() {
        // a lone CR ends a line (old Mac files; Python's universal newlines, as predict.py reads): this was read as
        // one header line and gave "no sequences"
        let want = (owned(&["a", "b"]), owned(&["MKTA", "GG"]));
        for text in [">a x\nMK\nTA\n>b\nGG\n", ">a x\r\nMK\r\nTA\r\n>b\r\nGG\r\n", ">a x\rMK\rTA\r>b\rGG\r", ">a x\r\rMK\n\rTA\r\n\n>b\rGG"] {
            assert_eq!(read_fasta(text).unwrap(), want, "{text:?}");
        }
        // UTF-16 without a byte-order mark: was read as Latin-1 with a NUL after every letter
        let le: Vec<u8> = ">a\nMK\n".bytes().flat_map(|b| [b, 0]).collect();
        let be: Vec<u8> = ">a\nMK\n".bytes().flat_map(|b| [0, b]).collect();
        assert_eq!(decode(&le), ">a\nMK\n");
        assert_eq!(decode(&be), ">a\nMK\n");
        assert_eq!(decode(b"\xFE\xFF\0>\0a\0\n\0M"), ">a\nM");
        // a binary file (NUL bytes): a clear error, not a protein of unknown residues
        assert!(read_records(&decode(b">a\nMK\0\x01\x02TA\n")).unwrap_err().contains("not a text file"));
        assert!(read_records("MK\0").is_err());
        assert!(read_records(&decode(b"\x1f\x8b\x08\0\0")).unwrap_err().contains("gzip"));
        // invalid UTF-8 is read as Latin-1, not refused
        assert_eq!(read_fasta(&decode(b">a\xff\nMK")).unwrap(), (owned(&["a\u{ff}"]), owned(&["MK"])));
    }

    #[test]
    fn proteins_and_their_limits() {
        let recs = |t: &str| read_records(t).unwrap();
        let (p, skipped) = proteins(recs(">a\nmk ta*\n>e\n\n>f\n*\n>b\nG-G.1\n>x\nXXX-1\n")).unwrap();
        assert_eq!(p.iter().map(|r| (r.id.as_str(), r.seq.as_str())).collect::<Vec<_>>(), [("a", "MKTA"), ("b", "GG")]);
        assert_eq!(skipped.empty, ["e", "f", "x"]);
        // DNA and RNA left out (a short peptide of those letters kept); only DNA: an error
        let dna = "ATGGCGATTGCGACCGGTAAA";
        let (p, skipped) = proteins(recs(&format!(">d\n{dna}\n>r\n{}\n>p\nGATTACA\n", dna.replace('T', "U")))).unwrap();
        assert_eq!((p.len(), skipped.nucleotide), (1, owned(&["d", "r"])));
        assert!(proteins(recs(&format!(">d\n{dna}\n"))).unwrap_err().contains("DNA"));
        // low-complexity proteins of those letters are proteins
        for p in ["N".repeat(30), "A".repeat(30), "GA".repeat(15), "NNNNNQNNNNNNNNNNANNNNNNNN".to_string()] {
            assert_eq!(proteins(recs(&format!(">p\n{p}\n"))).unwrap().0.len(), 1, "{p}");
        }
        // repeated ids made unique, without taking an id that is already there
        let (p, _) = proteins(recs(">a\nMK\n>a\nMK\n>a_2\nMK\n>a\nMK\n")).unwrap();
        assert_eq!(p.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["a", "a_3", "a_2", "a_4"]);
        assert_eq!(odd_characters(&["MKTA", "G-G.1", "XBZUOJ", "MK*A"]), (2, Some(1)));
        assert_eq!(odd_characters(&["MKTA"]), (0, None));
        for text in ["", "\n\r\n ", ">a\n>b\n", ">a\n*\n", "  \t"] {
            assert!(proteins(recs(text)).unwrap().0.is_empty(), "{text:?}");
        }
        // text that is not FASTA: refused; a sequence as pages show it (numbers, spaces): taken
        assert!(read_records("protein_id\tgo_id\nP1\tGO:1\n").is_err());
        assert_eq!(proteins(recs("1 mktayiakqr qisf 15\n")).unwrap().0[0].seq, "MKTAYIAKQRQISF");
        // the longest protein taken, and one residue more
        let long = "M".repeat(MAX_RESIDUES);
        assert_eq!(proteins(recs(&format!(">t\n{long}\n"))).unwrap().0[0].seq.len(), MAX_RESIDUES);
        let e = proteins(recs(&format!(">t\n{long}M\n"))).unwrap_err();
        assert!(e.contains("t has 100001 residues"), "{e}");
        let e = proteins(recs(&format!("{long}M"))).unwrap_err();
        assert!(e.contains("without '>' headers"), "{e}");
    }

    #[test]
    fn uniprot_and_genbank_entries() {
        let uniprot = "ID   HBA_HUMAN   Reviewed;   142 AA.\nAC   P69905; P01922;\nDE   RecName: Full=Hemoglobin;\nSQ   SEQUENCE   12 AA;  1 MW;\n     MVLSPADKTN VK\n//\nID   X_HUMAN\nAC   Q1;\nSQ   SEQUENCE\n     GG\n//\n";
        let (p, _) = proteins(read_records(uniprot).unwrap()).unwrap();
        assert_eq!(p.iter().map(|r| (r.id.as_str(), r.seq.as_str())).collect::<Vec<_>>(), [("P69905", "MVLSPADKTNVK"), ("Q1", "GG")]);
        let genbank = "LOCUS       NP_000549   142 aa   linear\nDEFINITION  hemoglobin.\nORIGIN      \n        1 mvlspadktn vk\n//\n";
        let (p, _) = proteins(read_records(genbank).unwrap()).unwrap();
        assert_eq!(p.iter().map(|r| (r.id.as_str(), r.seq.as_str())).collect::<Vec<_>>(), [("NP_000549", "MVLSPADKTNVK")]);
    }

    /// Deterministic random numbers (xorshift64*), so that a failing case can be replayed from its seed.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Fuzzing the reader: random FASTA-like files made of pieces (headers, residues in any case, every kind of line
    /// end, byte-order marks, NUL, invalid UTF-8, '>' inside sequences, gaps, digits, whitespace), and pure random
    /// bytes. Nothing may panic; a file built from known records must read back as them with every line ending;
    /// the reader must agree with itself across encodings.
    #[test]
    fn fuzz_fasta_reader() {
        const PIECES: [&[u8]; 24] = [b">", b">sp|P1|X desc", b"> ", b"\n", b"\r\n", b"\r", b"MKTAYIAKQR", b"mktay", b"XBZUOJ", b"*", b"-", b".",
            b"123", b" ", b"\t", b"\xEF\xBB\xBF", b"\xFF\xFE", b"\0", b"\xC3\xA9", b"\xFF", b"\xE2\x80\xA8", b">>", b"#", b"\x0B"];
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for case in 0..20_000 {
            let bytes: Vec<u8> = if case % 4 == 0 {
                (0..rng.below(300)).map(|_| rng.next() as u8).collect()
            } else {
                (0..rng.below(40)).flat_map(|_| PIECES[rng.below(PIECES.len())].iter().copied()).collect()
            };
            let text = decode(&bytes);
            if let Ok(records) = read_records(&text) {
                assert!(!records.is_empty(), "case {case}: {bytes:?}");
                for r in &records {
                    assert!(!r.id.is_empty() && !r.id.chars().any(char::is_whitespace), "case {case}: id {:?}", r.id);
                    assert!(!r.seq.contains(['\n', '\r']) || r.id == "query", "case {case}");
                }
                if let Ok((p, _)) = proteins(records.clone()) {
                    assert!(p.iter().all(|r| !r.seq.is_empty() && !r.seq.chars().any(char::is_whitespace)), "case {case}");
                }
            } else {
                assert!(text.contains('\0') || lines(&text).map(str::trim).find(|l| !l.is_empty()).is_some_and(|l| !l.starts_with('>')), "case {case}");
            }
        }
        // records -> FASTA text with random wrapping and line ends -> the same records
        let alphabet: Vec<char> = "ACDEFGHIKLMNPQRSTVWYXBZUOJacdefghiklmnpqrstvwy*-.".chars().collect();
        for case in 0..2_000 {
            let n = 1 + rng.below(6);
            let recs: Vec<(String, String)> = (0..n).map(|i| {
                let id = format!("p{case}_{i}|{}", rng.below(1000));
                let seq: String = (0..rng.below(3000)).map(|_| alphabet[rng.below(alphabet.len())]).collect();
                (id, seq)
            }).collect();
            for end in ["\n", "\r\n", "\r"] {
                let mut text = String::new();
                for (id, seq) in &recs {
                    text += &format!(">{id} some description{end}");
                    let chars: Vec<char> = seq.chars().collect();
                    let wrap = 1 + rng.below(120);
                    for line in chars.chunks(wrap) {
                        text += &line.iter().collect::<String>();
                        text += end;
                        if rng.below(10) == 0 {
                            text += end; // blank lines are skipped
                        }
                    }
                }
                let got = read_records(&text).unwrap();
                assert_eq!(got.iter().map(|r| (r.id.clone(), r.seq.clone())).collect::<Vec<_>>(), recs, "case {case} {end:?}");
                // the same file as UTF-16 (both byte orders, with and without a mark) and with a UTF-8 mark
                let le: Vec<u8> = text.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
                let be: Vec<u8> = text.encode_utf16().flat_map(|u| u.to_be_bytes()).collect();
                for bytes in [le.clone(), be.clone(), [&[0xFF, 0xFE][..], &le].concat(), [&[0xFE, 0xFF][..], &be].concat(),
                              [&[0xEF, 0xBB, 0xBF][..], text.as_bytes()].concat()] {
                    assert_eq!(read_records(&decode(&bytes)).unwrap(), got, "case {case}");
                }
            }
        }
    }

    #[test]
    fn many_and_long_proteins_read_quickly() {
        // 100,000 tiny proteins and one titin-sized protein: linear time
        let t = std::time::Instant::now();
        let text: String = (0..100_000).map(|i| format!(">p{i}\nMK\n")).collect();
        let (p, _) = proteins(read_records(&text).unwrap()).unwrap();
        assert_eq!(p.len(), 100_000);
        let titin = format!(">titin\n{}\n", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWUAQSPDDNLVSDYQQGKGEP".repeat(200));
        let (p, _) = proteins(read_records(&titin).unwrap()).unwrap();
        assert!(p[0].seq.len() > 40_000);
        let w = windows(p[0].seq.len(), 1022);
        let weights = join_weights(&w);
        assert_eq!(weights.len(), w.len());
        assert!(t.elapsed().as_secs_f64() < 20.0, "{:?}", t.elapsed());
    }

    #[test]
    fn stream_reader_flushes_on_blank_lines_budget_and_eof() {
        use std::io::Cursor;
        // (a) blank lines flush interactive batches immediately
        let input = ">p0\nMKTAY\n>p1\nMVLSP\n\n>p2\nGG\n\n\n>p3\nACDEF\n";
        let mut sr = StreamReader::new(Cursor::new(input.as_bytes()));
        let b1 = sr.next_batch(1022, 4096).unwrap().unwrap();
        let b2 = sr.next_batch(1022, 4096).unwrap().unwrap();
        let b3 = sr.next_batch(1022, 4096).unwrap().unwrap();
        assert!(sr.next_batch(1022, 4096).unwrap().is_none());
        assert_eq!(b1.iter().map(|r| (r.id.as_str(), r.seq.as_str())).collect::<Vec<_>>(), [("p0", "MKTAY"), ("p1", "MVLSP")]);
        assert_eq!(b2.iter().map(|r| (r.id.as_str(), r.seq.as_str())).collect::<Vec<_>>(), [("p2", "GG")]);
        assert_eq!(b3.iter().map(|r| (r.id.as_str(), r.seq.as_str())).collect::<Vec<_>>(), [("p3", "ACDEF")]);

        // (b) budget flushes batches without blank lines (constant RAM)
        let input = ">a\nMKTAYIAKQR\n>b\nMVLSPADKTN\n>c\nGG\n";
        let mut sr = StreamReader::new(Cursor::new(input.as_bytes()));
        let b1 = sr.next_batch(1022, 10).unwrap().unwrap(); // "a" has 12 tokens >= 10
        let b2 = sr.next_batch(1022, 10).unwrap().unwrap(); // "b" has 12 tokens >= 10
        let b3 = sr.next_batch(1022, 10).unwrap().unwrap(); // "c" flushed at EOF
        assert!(sr.next_batch(1022, 10).unwrap().is_none());
        assert_eq!(b1.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["a"]);
        assert_eq!(b2.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["b"]);
        assert_eq!(b3.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["c"]);

        // (c) bare sequence without '>' headers works identically at EOF
        let mut sr = StreamReader::new(Cursor::new(b"mk ta*\n"));
        let b = sr.next_batch(1022, 4096).unwrap().unwrap();
        assert_eq!((b[0].id.as_str(), b[0].seq.as_str()), ("query", "MKTA"));
        assert!(sr.next_batch(1022, 4096).unwrap().is_none());

        // skips empty and nucleotide records, keeps valid ones
        let dna = "ATGGCGATTGCGACCGGTAAA";
        let mixed = format!(">empty\n---\n>dna\n{dna}\n>ok\nMKTAY\n");
        let mut sr = StreamReader::new(Cursor::new(mixed.as_bytes()));
        let b = sr.next_batch(1022, 4096).unwrap().unwrap();
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].id, "ok");
        assert_eq!(sr.stats.empty_count, 1);
        assert_eq!(sr.stats.nucleotide_count, 1);

        // UTF-8 BOM, CRLF, and gzip/NUL errors
        let mut sr = StreamReader::new(Cursor::new(b"\xEF\xBB\xBF>a\r\nMK\r\n"));
        let b = sr.next_batch(1022, 4096).unwrap().unwrap();
        assert_eq!((b[0].id.as_str(), b[0].seq.as_str()), ("a", "MK"));
        assert!(StreamReader::new(Cursor::new(b"\x1f\x8b\x08\0")).next_batch(1022, 4096).unwrap_err().contains("gzip"));
        assert!(StreamReader::new(Cursor::new(b">a\nMK\0TA\n")).next_batch(1022, 4096).unwrap_err().contains("not a text file"));

        // ids stay unique across batches (a blank line or the token budget ends a batch), as in a file
        let input = ">x
MK
>x
MK

>x
MK
>x_2
MK
>x
MK
";
        let mut sr = StreamReader::new(Cursor::new(input.as_bytes()));
        let mut ids = Vec::new();
        while let Some(b) = sr.next_batch(1022, 1).unwrap() {
            ids.extend(b.into_iter().map(|r| r.id));
        }
        assert_eq!(ids, ["x", "x_2", "x_3", "x_2_2", "x_4"]);

        // a blank line inside a record ends it (its first part is predicted) and says so at the next sequence line
        let mut sr = StreamReader::new(Cursor::new(&b">a
MKTAY

IAKQR
"[..]));
        assert_eq!(sr.next_batch(1022, 4096).unwrap().unwrap()[0].seq, "MKTAY");
        assert!(sr.next_batch(1022, 4096).unwrap_err().contains("blank line inside record a"));

        // FINCH_STREAM_DELIM: a request without '>' headers is answered at its blank line, as a FASTA request is, and
        // a request that is not a sequence gets its error without ending the stream
        let input = "mk ta*\n\nLOCUS       NP_1   3 aa\nORIGIN\n        1 gg\n//\n\nprotein_id\tgo_id\n\n>b\nMVLSP\n\nmktay\n";
        let mut sr = StreamReader::new(Cursor::new(input.as_bytes())).with_delim(true);
        let mut answers = Vec::new();
        while let Some(ev) = sr.next_event(1022, 4096).unwrap() {
            match ev {
                StreamEvent::DelimEnd(r) => answers.push(r.map(|v| v.into_iter().map(|r| (r.id, r.seq)).collect::<Vec<_>>())),
                _ => panic!("only request ends expected"),
            }
        }
        let ok = |id: &str, seq: &str| Ok(vec![(id.to_string(), seq.to_string())]);
        assert_eq!(answers.len(), 5, "{answers:?}");
        assert_eq!((&answers[0], &answers[1]), (&ok("query", "MKTA"), &ok("NP_1", "GG")));
        assert!(answers[2].as_ref().unwrap_err().contains("not a FASTA file"));
        assert_eq!((&answers[3], &answers[4]), (&ok("b", "MVLSP"), &ok("query", "MKTAY")));
    }
}
