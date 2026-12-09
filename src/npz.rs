//! `--format npz`: every protein's score for every term, as a NumPy .npz file (`numpy.load` reads it).
//!
//! An .npz is a ZIP archive of .npy arrays, stored without compression. The arrays:
//!   scores       float32 (proteins, terms)   the scores, propagated up the ontology (what a table's `score` is)
//!   raw_scores   float32 (proteins, terms)   the model's scores before that (`raw_score`)
//!   protein_ids  str (proteins)              in the input's order
//!   lengths      int32 (proteins)            residues
//!   go_ids       str (terms)                 in the weights file's order
//!   go_names     str (terms)
//!   model        str                         the model's name (finch-650m), and
//!   finch_version str                        the finch that wrote the file
//!   attention    float32 (residues of all proteins)   with --attention: protein p's weights follow those of the
//!                                            proteins before it (numpy.split(attention, numpy.cumsum(lengths)[:-1]))
//!   attention_heads float32 (residues of all proteins, heads)   with --attention-heads: each pooling head's own
//!                                            weights, a row per residue (split as attention)
//!   residues     1-byte str (residues of all proteins)   with --attention: the residue each weight is for, as finch
//!                                            read the sequences
//!
//! The proteins and the terms are known before the first score, so every array has its place in the file from the
//! start: the small ones are written at once, and a protein's rows are written where they belong as it is done (the
//! score matrices are never held in memory: a few megabytes of rows at a time, handed to a thread that writes them,
//! so that a disk that makes a write wait does not make the model wait; at most `QUEUED` such pieces wait at once). A member's checksum is over its bytes in order, which is the order its
//! rows come in; it is filled in at the end, with the directory. Sizes and offsets are 64-bit where they need to be
//! (ZIP64, as numpy writes it): a matrix may be larger than 4 GB.

use std::fs::File;
use std::io::{Result, Seek, SeekFrom, Write};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::thread::JoinHandle;

/// One array of the archive: where it is, how much of it is written, its checksum so far.
struct Member {
    name: String,   // "scores.npy"
    header_at: u64, // its local file header
    data_at: u64,   // the .npy bytes
    size: u64,      // of the .npy bytes
    written: u64,   // of them, handed to the writer
    crc: u32,       // the CRC-32 of those and of `held` (crate::gzip::crc32_more)
    held: Vec<u8>,  // the bytes after them
}

/// As much of an array's rows as is held before it goes to the writer, and how many such pieces may wait for it
/// (when the disk is slower than the model for long, the model waits after all).
const HELD: usize = 4 << 20;
const QUEUED: usize = 16;

/// The .npy header (format 1.0) of an array of `descr` (as numpy names the type: `<f4`, `<i4`, `<U10`) and `shape`.
fn npy_header(descr: &str, shape: &[u64]) -> Vec<u8> {
    let dims = match shape {
        [n] => format!("({n},)"),
        s => format!("({})", s.iter().map(u64::to_string).collect::<Vec<_>>().join(", ")),
    };
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {dims}, }}");
    // padded with spaces to a multiple of 64 bytes, the newline that ends it included
    while (10 + dict.len() + 1) % 64 != 0 {
        dict.push(' ');
    }
    dict.push('\n');
    let mut h = b"\x93NUMPY\x01\x00".to_vec();
    h.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    h.extend_from_slice(dict.as_bytes());
    h
}

/// A string array as numpy stores it: every string in the width of the longest, four bytes a character (UTF-32).
fn strings(v: &[String]) -> (String, Vec<u8>) {
    let width = v.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1);
    let mut data = vec![0u8; v.len() * width * 4];
    for (s, cell) in v.iter().zip(data.chunks_exact_mut(width * 4)) {
        for (c, b) in s.chars().zip(cell.chunks_exact_mut(4)) {
            b.copy_from_slice(&(c as u32).to_le_bytes());
        }
    }
    (format!("<U{width}"), data)
}

const LOCAL_EXTRA: u64 = 20; // the ZIP64 field of a local header: both sizes in 64 bits
const DOS_DATE: u16 = 0x21; // 1980-01-01, the first date a ZIP can say: the file's own date is the file system's

/// The archive being written.
pub struct Matrix {
    /// The thread that writes the pieces (where in the file, the bytes); it gives the file back when `to_writer` is
    /// dropped, or the error that stopped it.
    writer: Option<JoinHandle<Result<File>>>,
    to_writer: Option<SyncSender<(u64, Vec<u8>)>>,
    members: Vec<Member>,
    terms: usize,
    lengths: Vec<usize>,
    rows: usize,     // proteins written
    bytes: Vec<u8>,  // a row's bytes
    streamed: [Option<usize>; 4], // the members that grow by a protein at a time: scores, raw_scores, attention, attention_heads
    heads: usize,    // the pooling heads whose own weights the archive has (0: none)
}

impl Matrix {
    /// Starts the archive in `file` (empty, open for writing) for the proteins `ids` of `lengths` residues and the
    /// terms (`go_ids`, `go_names`) of the model named `model`; `attention`: with the attention weights, for the
    /// residues of these sequences; `heads` (with them only): and the own weights of the model's so many pooling heads.
    #[allow(clippy::too_many_arguments)]
    pub fn create(file: File, ids: &[String], lengths: &[usize], model: &str, go_ids: &[String], go_names: &[String], attention: Option<&[String]>, heads: usize) -> Result<Matrix> {
        let heads = if attention.is_some() { heads } else { 0 };
        let (n, t) = (ids.len() as u64, go_ids.len() as u64);
        let residues: u64 = lengths.iter().map(|&l| l as u64).sum();
        let lens: Vec<u8> = lengths.iter().flat_map(|&l| (l as i32).to_le_bytes()).collect();
        let (ids_type, ids_data) = strings(ids);
        let (go_type, go_data) = strings(go_ids);
        let (names_type, names_data) = strings(go_names);
        let (model_type, model_data) = strings(&[model.to_string()]);
        let (version_type, version_data) = strings(&[env!("CARGO_PKG_VERSION").to_string()]);
        // name, header, the data's size, the data when it is written now
        let mut plan: Vec<(&str, Vec<u8>, u64, Option<Vec<u8>>)> = vec![
            ("protein_ids", npy_header(&ids_type, &[n]), ids_data.len() as u64, Some(ids_data)),
            ("lengths", npy_header("<i4", &[n]), lens.len() as u64, Some(lens)),
            ("go_ids", npy_header(&go_type, &[t]), go_data.len() as u64, Some(go_data)),
            ("go_names", npy_header(&names_type, &[t]), names_data.len() as u64, Some(names_data)),
            ("model", npy_header(&model_type, &[]), model_data.len() as u64, Some(model_data)),
            ("finch_version", npy_header(&version_type, &[]), version_data.len() as u64, Some(version_data)),
            ("scores", npy_header("<f4", &[n, t]), n * t * 4, None),
            ("raw_scores", npy_header("<f4", &[n, t]), n * t * 4, None),
        ];
        if let Some(seqs) = attention {
            // a byte per residue (the letters are ASCII; anything else reads as X)
            let letters: Vec<u8> = seqs.iter().flat_map(|s| s.chars().map(|c| if c.is_ascii() { c as u8 } else { b'X' })).collect();
            if letters.len() as u64 != residues {
                return Err(std::io::Error::other("npz: the sequences are not of the lengths given"));
            }
            plan.push(("residues", npy_header("|S1", &[residues]), residues, Some(letters)));
            plan.push(("attention", npy_header("<f4", &[residues]), residues * 4, None));
            if heads > 0 {
                plan.push(("attention_heads", npy_header("<f4", &[residues, heads as u64]), residues * heads as u64 * 4, None));
            }
        }
        let (to_writer, pieces) = sync_channel::<(u64, Vec<u8>)>(QUEUED);
        let writer = std::thread::spawn(move || {
            let mut file = file;
            for (at, bytes) in pieces {
                file.seek(SeekFrom::Start(at))?;
                file.write_all(&bytes)?;
            }
            Ok(file)
        });
        let mut m = Matrix { writer: Some(writer), to_writer: Some(to_writer), members: Vec::new(), terms: go_ids.len(), lengths: lengths.to_vec(), rows: 0, bytes: Vec::new(),
                             streamed: [None; 4], heads };
        let mut at = 0u64;
        for (name, header, data_len, data) in plan {
            let name = format!("{name}.npy");
            let size = header.len() as u64 + data_len;
            let data_at = at + 30 + name.len() as u64 + LOCAL_EXTRA;
            let k = m.members.len();
            match name.as_str() {
                "scores.npy" => m.streamed[0] = Some(k),
                "raw_scores.npy" => m.streamed[1] = Some(k),
                "attention.npy" => m.streamed[2] = Some(k),
                "attention_heads.npy" => m.streamed[3] = Some(k),
                _ => {}
            }
            m.members.push(Member { name, header_at: at, data_at, size, written: 0, crc: 0, held: Vec::new() });
            m.append(k, &header)?;
            if let Some(data) = data {
                m.append(k, &data)?;
            }
            at = data_at + size;
        }
        Ok(m)
    }

    /// Member `k`'s local file header, written to `file` (at the end: with its checksum).
    fn local_header(&self, k: usize, file: &mut File) -> Result<()> {
        let m = &self.members[k];
        let mut h = Vec::with_capacity(64);
        h.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        h.extend_from_slice(&45u16.to_le_bytes()); // version needed: ZIP64
        h.extend_from_slice(&[0, 0, 0, 0]); // flags; method: stored
        h.extend_from_slice(&0u16.to_le_bytes());
        h.extend_from_slice(&DOS_DATE.to_le_bytes());
        h.extend_from_slice(&m.crc.to_le_bytes());
        h.extend_from_slice(&[0xFF; 8]); // both sizes: in the ZIP64 field
        h.extend_from_slice(&(m.name.len() as u16).to_le_bytes());
        h.extend_from_slice(&(LOCAL_EXTRA as u16).to_le_bytes());
        h.extend_from_slice(m.name.as_bytes());
        h.extend_from_slice(&1u16.to_le_bytes());
        h.extend_from_slice(&16u16.to_le_bytes());
        h.extend_from_slice(&m.size.to_le_bytes());
        h.extend_from_slice(&m.size.to_le_bytes());
        file.seek(SeekFrom::Start(m.header_at))?;
        file.write_all(&h)
    }

    /// The next bytes of member `k`.
    fn append(&mut self, k: usize, data: &[u8]) -> Result<()> {
        let m = &mut self.members[k];
        if m.written + (m.held.len() + data.len()) as u64 > m.size {
            return Err(std::io::Error::other(format!("{}: more data than its shape", m.name)));
        }
        m.crc = crate::gzip::crc32_more(m.crc, data);
        m.held.extend_from_slice(data);
        if m.held.len() >= HELD {
            self.write_held(k)?;
        }
        Ok(())
    }

    /// Member `k`'s held bytes, to the writer, for where they belong.
    fn write_held(&mut self, k: usize) -> Result<()> {
        let m = &mut self.members[k];
        if !m.held.is_empty() {
            let piece = (m.data_at + m.written, std::mem::take(&mut m.held));
            m.written += piece.1.len() as u64;
            if self.to_writer.as_ref().is_some_and(|w| w.send(piece).is_ok()) {
                return Ok(());
            }
            // the writer has stopped: with its error
            return Err(self.file().err().unwrap_or_else(|| std::io::Error::other("npz: the writer stopped")));
        }
        Ok(())
    }

    /// No more pieces: the file back from the writer once it has written them all, or its error.
    fn file(&mut self) -> Result<File> {
        self.to_writer = None;
        match self.writer.take().map(JoinHandle::join) {
            Some(Ok(file)) => file,
            _ => Err(std::io::Error::other("npz: the writer stopped")),
        }
    }

    fn append_f32(&mut self, k: usize, v: impl Iterator<Item = f32>) -> Result<()> {
        let mut bytes = std::mem::take(&mut self.bytes);
        bytes.clear();
        v.for_each(|x| bytes.extend_from_slice(&x.to_le_bytes()));
        let r = self.append(k, &bytes);
        self.bytes = bytes;
        r
    }

    /// The next protein: its propagated and raw scores (a value per term), and its attention weights (a value per
    /// residue; not a number where the device gave none) and the heads' own (`heads`: head after head, a value per
    /// residue each) when the archive has them.
    pub fn row(&mut self, scores: &[f32], raw: &[f32], attention: &[f32], heads: &[f32]) -> Result<()> {
        if self.rows >= self.lengths.len() || scores.len() != self.terms || raw.len() != self.terms {
            return Err(std::io::Error::other("npz: a row that does not fit the matrix"));
        }
        let (Some(s), Some(r)) = (self.streamed[0], self.streamed[1]) else { unreachable!() };
        self.append_f32(s, scores.iter().copied())?;
        self.append_f32(r, raw.iter().copied())?;
        if let Some(a) = self.streamed[2] {
            let len = self.lengths[self.rows];
            let given = attention.len() == len;
            self.append_f32(a, (0..len).map(|i| if given { attention[i] } else { f32::NAN }))?;
        }
        if let Some(a) = self.streamed[3] {
            // a row per residue: its weight in each head
            let (len, h) = (self.lengths[self.rows], self.heads);
            let given = heads.len() == len * h;
            self.append_f32(a, (0..len * h).map(|i| if given { heads[(i % h) * len + i / h] } else { f32::NAN }))?;
        }
        self.rows += 1;
        Ok(())
    }

    /// The archive completed: the checksums, the directory. Every protein must have been written.
    pub fn finish(mut self) -> Result<()> {
        for k in 0..self.members.len() {
            self.write_held(k)?;
        }
        if let Some(m) = self.members.iter().find(|m| m.written != m.size) {
            return Err(std::io::Error::other(format!("npz: {} is incomplete ({} of {} bytes)", m.name, m.written, m.size)));
        }
        let mut file = self.file()?;
        for k in 0..self.members.len() {
            self.local_header(k, &mut file)?;
        }
        let dir_at = self.members.last().map_or(0, |m| m.data_at + m.size);
        const MAX32: u64 = 0xFFFF_FFFF;
        let mut dir = Vec::new();
        for m in &self.members {
            // a size or an offset that 32 bits cannot say: there 0xFFFFFFFF, and the value in the ZIP64 field
            let mut extra = Vec::new();
            if m.size >= MAX32 {
                extra.extend_from_slice(&m.size.to_le_bytes());
                extra.extend_from_slice(&m.size.to_le_bytes());
            }
            if m.header_at >= MAX32 {
                extra.extend_from_slice(&m.header_at.to_le_bytes());
            }
            let size32 = (m.size.min(MAX32) as u32).to_le_bytes();
            dir.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            dir.extend_from_slice(&45u16.to_le_bytes()); // made by
            dir.extend_from_slice(&45u16.to_le_bytes()); // version needed
            dir.extend_from_slice(&[0, 0, 0, 0]); // flags; method: stored
            dir.extend_from_slice(&0u16.to_le_bytes());
            dir.extend_from_slice(&DOS_DATE.to_le_bytes());
            dir.extend_from_slice(&m.crc.to_le_bytes());
            dir.extend_from_slice(&size32);
            dir.extend_from_slice(&size32);
            dir.extend_from_slice(&(m.name.len() as u16).to_le_bytes());
            dir.extend_from_slice(&(if extra.is_empty() { 0 } else { extra.len() as u16 + 4 }).to_le_bytes());
            dir.extend_from_slice(&[0; 2]); // comment
            dir.extend_from_slice(&[0; 2]); // disk
            dir.extend_from_slice(&[0; 2]); // internal attributes
            dir.extend_from_slice(&[0; 4]); // external attributes
            dir.extend_from_slice(&(m.header_at.min(MAX32) as u32).to_le_bytes());
            dir.extend_from_slice(m.name.as_bytes());
            if !extra.is_empty() {
                dir.extend_from_slice(&1u16.to_le_bytes());
                dir.extend_from_slice(&(extra.len() as u16).to_le_bytes());
                dir.extend_from_slice(&extra);
            }
        }
        let (count, dir_len) = (self.members.len() as u64, dir.len() as u64);
        let mut end = Vec::new();
        if dir_at >= MAX32 {
            // the ZIP64 end of the directory, and where to find it
            end.extend_from_slice(&0x0606_4b50u32.to_le_bytes());
            end.extend_from_slice(&44u64.to_le_bytes());
            end.extend_from_slice(&45u16.to_le_bytes());
            end.extend_from_slice(&45u16.to_le_bytes());
            end.extend_from_slice(&[0; 8]); // this disk, the directory's disk
            end.extend_from_slice(&count.to_le_bytes());
            end.extend_from_slice(&count.to_le_bytes());
            end.extend_from_slice(&dir_len.to_le_bytes());
            end.extend_from_slice(&dir_at.to_le_bytes());
            end.extend_from_slice(&0x0706_4b50u32.to_le_bytes());
            end.extend_from_slice(&[0; 4]);
            end.extend_from_slice(&(dir_at + dir_len).to_le_bytes());
            end.extend_from_slice(&1u32.to_le_bytes());
        }
        end.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        end.extend_from_slice(&[0; 4]); // this disk, the directory's disk
        end.extend_from_slice(&(count as u16).to_le_bytes());
        end.extend_from_slice(&(count as u16).to_le_bytes());
        end.extend_from_slice(&(dir_len as u32).to_le_bytes());
        end.extend_from_slice(&(dir_at.min(MAX32) as u32).to_le_bytes());
        end.extend_from_slice(&[0; 2]); // comment
        file.seek(SeekFrom::Start(dir_at))?;
        file.write_all(&dir)?;
        file.write_all(&end)?;
        file.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_and_strings() {
        let h = npy_header("<f4", &[3, 8739]);
        assert_eq!(h.len() % 64, 0);
        assert_eq!(&h[..8], b"\x93NUMPY\x01\x00");
        assert_eq!(u16::from_le_bytes([h[8], h[9]]) as usize, h.len() - 10);
        let text = String::from_utf8(h[10..].to_vec()).unwrap();
        assert!(text.starts_with("{'descr': '<f4', 'fortran_order': False, 'shape': (3, 8739), }") && text.ends_with('\n'), "{text}");
        assert!(String::from_utf8(npy_header("<i4", &[7])[10..].to_vec()).unwrap().contains("'shape': (7,), "));
        assert!(String::from_utf8(npy_header("<U9", &[])[10..].to_vec()).unwrap().contains("'shape': (), "));
        let (t, d) = strings(&["ab".to_string(), "\u{3b1}".to_string(), String::new()]);
        assert_eq!(t, "<U2");
        assert_eq!(d, [0x61, 0, 0, 0, 0x62, 0, 0, 0, 0xb1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(strings(&[]).0, "<U1"); // numpy has no string of no width
    }

    #[test]
    fn an_archive_of_two_proteins() {
        let path = std::env::temp_dir().join(format!("finch_npz_{}.npz", std::process::id()));
        let file = File::create(&path).unwrap();
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert!(Matrix::create(File::create(&path).unwrap(), &s(&["a"]), &[2], "tiny", &s(&["GO:1"]), &s(&["x"]), Some(&s(&["MKT"])), 0).is_err());
        let mut m = Matrix::create(file, &s(&["a", "bc"]), &[2, 1], "tiny", &s(&["GO:1", "GO:2", "GO:3"]), &s(&["x", "y", "z"]), Some(&s(&["MK", "\u{3b1}"])), 3).unwrap();
        // (the heads' weights come head after head, and are written a row per residue)
        m.row(&[0.5, 0.25, 1.0], &[0.5, 0.125, 1.0], &[1.5, 0.5], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert!(m.row(&[0.0; 2], &[0.0; 3], &[], &[]).is_err()); // not a value per term
        m.row(&[0.0; 3], &[0.0; 3], &[], &[7.0]).unwrap(); // no weights given, or not a value per residue and head: not a number
        m.finish().unwrap();
        let b = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        // the end record: eleven members, and the directory where it says
        let end = b.len() - 22;
        assert_eq!(&b[end..end + 4], b"PK\x05\x06");
        assert_eq!(u16::from_le_bytes([b[end + 10], b[end + 11]]), 11);
        let dir_at = u32::from_le_bytes(b[end + 16..end + 20].try_into().unwrap()) as usize;
        assert_eq!(&b[dir_at..dir_at + 4], b"PK\x01\x02");
        // every member: the directory's checksum and size are those of its bytes, where its local header puts them
        let mut at = dir_at;
        let mut names = Vec::new();
        while &b[at..at + 4] == b"PK\x01\x02" {
            let u16_at = |o: usize| u16::from_le_bytes([b[at + o], b[at + o + 1]]) as usize;
            let u32_at = |o: usize| u32::from_le_bytes(b[at + o..at + o + 4].try_into().unwrap());
            let (crc, size, name_len, local) = (u32_at(16), u32_at(24) as usize, u16_at(28), u32_at(42) as usize);
            let name = String::from_utf8(b[at + 46..at + 46 + name_len].to_vec()).unwrap();
            assert_eq!(&b[local..local + 4], b"PK\x03\x04");
            assert_eq!(u32::from_le_bytes(b[local + 14..local + 18].try_into().unwrap()), crc, "{name}");
            let data = local + 30 + name_len + 20;
            assert_eq!(crate::gzip::crc32_more(0, &b[data..data + size]), crc, "{name}");
            assert_eq!(&b[data..data + 6], b"\x93NUMPY", "{name}");
            if name == "residues.npy" {
                assert_eq!(&b[data + size - 3..data + size], b"MKX");
            }
            if name == "attention_heads.npy" {
                assert!(String::from_utf8_lossy(&b[data..data + size - 36]).contains("'shape': (3, 3), "));
                let v: Vec<f32> = b[data + size - 36..data + size].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                assert!(v[..6] == [1.0, 3.0, 5.0, 2.0, 4.0, 6.0] && v[6..].iter().all(|x| x.is_nan()), "{v:?}");
            }
            if name == "attention.npy" {
                let v: Vec<f32> = b[data + size - 12..data + size].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                assert!(v[0] == 1.5 && v[1] == 0.5 && v[2].is_nan(), "{v:?}");
            }
            names.push(name);
            at += 46 + name_len + u16_at(30) + u16_at(32);
        }
        assert_eq!(names, ["protein_ids.npy", "lengths.npy", "go_ids.npy", "go_names.npy", "model.npy", "finch_version.npy", "scores.npy", "raw_scores.npy", "residues.npy", "attention.npy", "attention_heads.npy"]);
    }
}
