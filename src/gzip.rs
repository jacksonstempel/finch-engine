//! Zero-dependency gzip (RFC 1952) and DEFLATE (RFC 1951) decompression for `.fasta.gz` inputs,
//! including concatenated multi-member streams (common in NCBI and BGZF `.faa.gz` files).
use std::borrow::Cow;

const FAST_BITS: usize = 9;
const FAST_MASK: usize = (1 << FAST_BITS) - 1;
const MAX_BITS: usize = 15;

const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

const CRC_TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            j += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

fn crc32(data: &[u8]) -> u32 {
    crc32_more(0, data)
}

/// The CRC-32 of some bytes followed by `data`, from the CRC-32 of those bytes (0 for none): a checksum made a piece
/// at a time (npz.rs).
pub fn crc32_more(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    for &b in data {
        c = CRC_TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

/// True if `bytes` starts with the two-byte gzip magic (`1f 8b`).
pub fn is_gzip(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b
}

/// Decompresses `bytes` if it begins with the gzip magic, otherwise borrows it with zero copy.
/// When `limit` is set, stops immediately if decompressed output would exceed `limit` bytes.
pub fn maybe_gunzip<'a>(bytes: &'a [u8], limit: Option<usize>) -> Result<Cow<'a, [u8]>, String> {
    if !is_gzip(bytes) {
        return Ok(Cow::Borrowed(bytes));
    }
    gunzip(bytes, limit).map(Cow::Owned)
}

/// Decompresses one or more concatenated gzip members, verifying header flags, CRC-32, and ISIZE.
pub fn gunzip(bytes: &[u8], limit: Option<usize>) -> Result<Vec<u8>, String> {
    if !is_gzip(bytes) {
        return Err("gzip: invalid header magic".into());
    }
    let cap = bytes.len().saturating_mul(2).min(limit.unwrap_or(usize::MAX)).min(64 << 20);
    let mut out = Vec::with_capacity(cap);
    let mut pos = 0;
    while pos < bytes.len() {
        // zero bytes after the last member (padding some tools add) end the data, as for gzip and Python's gzip
        if pos > 0 && bytes[pos..].iter().all(|&b| b == 0) {
            break;
        }
        let body_start = parse_header(bytes, pos)?;
        let member_out = out.len();
        let trailer_pos = inflate_member(bytes, body_start, &mut out, limit)?;
        if bytes.len() - trailer_pos < 8 {
            return Err("gzip: truncated trailer".into());
        }
        let want_crc = u32::from_le_bytes(bytes[trailer_pos..trailer_pos + 4].try_into().unwrap());
        let want_isize = u32::from_le_bytes(bytes[trailer_pos + 4..trailer_pos + 8].try_into().unwrap());
        let member = &out[member_out..];
        if crc32(member) != want_crc {
            return Err("gzip: CRC-32 mismatch (corrupted file)".into());
        }
        if (member.len() as u32) != want_isize {
            return Err("gzip: uncompressed size mismatch (corrupted file)".into());
        }
        pos = trailer_pos + 8;
    }
    Ok(out)
}

fn check_limit(cur: usize, add: usize, limit: Option<usize>) -> Result<(), String> {
    if let Some(max) = limit {
        if cur.checked_add(add).map_or(true, |n| n > max) {
            return if max >= (1 << 20) {
                Err(format!("gzip: decompressed input exceeds {} MB limit", max >> 20))
            } else {
                Err(format!("gzip: decompressed input exceeds {max} byte limit"))
            };
        }
    }
    Ok(())
}

fn parse_header(data: &[u8], pos: usize) -> Result<usize, String> {
    if data.len() - pos < 10 {
        return Err("gzip: truncated header".into());
    }
    if data[pos] != 0x1f || data[pos + 1] != 0x8b {
        return Err("gzip: invalid header magic".into());
    }
    if data[pos + 2] != 8 {
        return Err(format!("gzip: unsupported compression method {}", data[pos + 2]));
    }
    let flg = data[pos + 3];
    if flg & 0xE0 != 0 {
        return Err("gzip: reserved header flags set".into());
    }
    let mut p = pos + 10;
    if flg & 0x04 != 0 {
        if data.len() - p < 2 {
            return Err("gzip: truncated FEXTRA length".into());
        }
        let xlen = u16::from_le_bytes([data[p], data[p + 1]]) as usize;
        p += 2;
        if data.len() - p < xlen {
            return Err("gzip: truncated FEXTRA field".into());
        }
        p += xlen;
    }
    if flg & 0x08 != 0 {
        let end = data[p..].iter().position(|&b| b == 0).ok_or("gzip: unterminated FNAME")?;
        p += end + 1;
    }
    if flg & 0x10 != 0 {
        let end = data[p..].iter().position(|&b| b == 0).ok_or("gzip: unterminated FCOMMENT")?;
        p += end + 1;
    }
    if flg & 0x02 != 0 {
        if data.len() - p < 2 {
            return Err("gzip: truncated FHCRC".into());
        }
        let want = u16::from_le_bytes([data[p], data[p + 1]]);
        let got = (crc32(&data[pos..p]) & 0xFFFF) as u16;
        if got != want {
            return Err("gzip: header CRC mismatch".into());
        }
        p += 2;
    }
    Ok(p)
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    nbits: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos, buf: 0, nbits: 0 }
    }
    #[inline]
    fn refill(&mut self) {
        while self.nbits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
    }
    #[inline]
    fn take(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if self.nbits < n {
            self.refill();
            if self.nbits < n {
                return Err("gzip: unexpected end of compressed stream".into());
            }
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.nbits -= n;
        Ok(v)
    }
    fn align_to_byte(&mut self) {
        let drop = self.nbits & 7;
        self.buf >>= drop;
        self.nbits -= drop;
        self.pos -= (self.nbits / 8) as usize;
        self.buf = 0;
        self.nbits = 0;
    }
}

/// Canonical Huffman table: single-lookup 9-bit primary table with canonical fallback for 10..=15-bit codes.
struct Huff {
    fast: [u16; 1 << FAST_BITS], // (len << 12) | sym; 0 means slow path or invalid
    counts: [u16; MAX_BITS + 1],
    first_code: [u32; MAX_BITS + 1],
    first_sym: [u16; MAX_BITS + 1],
    syms: Vec<u16>,
}

impl Huff {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &l in lengths {
            if l as usize > MAX_BITS {
                return Err("gzip: Huffman code length exceeds 15".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut left = 1i32;
        for &c in &counts[1..] {
            left = (left << 1) - c as i32;
            if left < 0 {
                return Err("gzip: oversubscribed Huffman tree".into());
            }
        }
        let mut first_code = [0u32; MAX_BITS + 1];
        let mut next_code = [0u32; MAX_BITS + 1];
        let mut first_sym = [0u16; MAX_BITS + 1];
        let mut next_sym = [0u16; MAX_BITS + 1];
        let (mut code, mut off) = (0u32, 0u16);
        for len in 1..=MAX_BITS {
            code = (code + counts[len - 1] as u32) << 1;
            first_code[len] = code;
            next_code[len] = code;
            first_sym[len] = off;
            next_sym[len] = off;
            off += counts[len];
        }
        let mut fast = [0u16; 1 << FAST_BITS];
        let mut syms = vec![0u16; off as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let len = l as usize;
            let c = next_code[len];
            next_code[len] += 1;
            syms[next_sym[len] as usize] = sym as u16;
            next_sym[len] += 1;
            if len <= FAST_BITS {
                let rev = ((c as u16).reverse_bits() >> (16 - len)) as usize;
                let entry = ((len as u16) << 12) | (sym as u16);
                let mut i = rev;
                while i < (1 << FAST_BITS) {
                    fast[i] = entry;
                    i += 1 << len;
                }
            }
        }
        Ok(Self { fast, counts, first_code, first_sym, syms })
    }

    #[inline]
    fn decode(&self, bits: &mut Bits<'_>) -> Result<u16, String> {
        if bits.nbits < MAX_BITS as u32 {
            bits.refill();
        }
        let entry = self.fast[(bits.buf as usize) & FAST_MASK];
        if entry != 0 {
            let len = (entry >> 12) as u32;
            if bits.nbits < len {
                return Err("gzip: unexpected end of compressed stream".into());
            }
            bits.buf >>= len;
            bits.nbits -= len;
            return Ok(entry & 0x0FFF);
        }
        let rev15 = ((bits.buf & 0x7FFF) as u16).reverse_bits() >> 1;
        for len in (FAST_BITS + 1)..=MAX_BITS {
            let count = self.counts[len] as u32;
            if count == 0 {
                continue;
            }
            let code = (rev15 >> (MAX_BITS - len)) as u32;
            if code >= self.first_code[len] && code < self.first_code[len] + count {
                if bits.nbits < len as u32 {
                    return Err("gzip: unexpected end of compressed stream".into());
                }
                bits.buf >>= len;
                bits.nbits -= len as u32;
                let idx = self.first_sym[len] as usize + (code - self.first_code[len]) as usize;
                return Ok(self.syms[idx]);
            }
        }
        Err("gzip: invalid Huffman code".into())
    }
}

fn fixed_trees() -> (Huff, Huff) {
    let mut ll = [0u8; 288];
    ll[0..=143].fill(8);
    ll[144..=255].fill(9);
    ll[256..=279].fill(7);
    ll[280..=287].fill(8);
    (Huff::build(&ll).unwrap(), Huff::build(&[5u8; 32]).unwrap())
}

fn read_dynamic_trees(bits: &mut Bits<'_>) -> Result<(Huff, Huff), String> {
    let hlit = bits.take(5)? as usize + 257;
    let hdist = bits.take(5)? as usize + 1;
    let hclen = bits.take(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err("gzip: invalid dynamic Huffman header".into());
    }
    let mut cl_lens = [0u8; 19];
    for &i in &CL_ORDER[..hclen] {
        cl_lens[i] = bits.take(3)? as u8;
    }
    let cl = Huff::build(&cl_lens)?;
    let total = hlit + hdist;
    let mut lens = Vec::with_capacity(total);
    while lens.len() < total {
        match cl.decode(bits)? {
            sym @ 0..=15 => lens.push(sym as u8),
            sym @ 16..=18 => {
                let (val, extra, base) = match sym {
                    16 => (*lens.last().ok_or("gzip: repeat code with no previous length")?, 2, 3),
                    17 => (0u8, 3, 3),
                    _ => (0u8, 7, 11),
                };
                let n = bits.take(extra)? as usize + base;
                if lens.len() + n > total {
                    return Err("gzip: code-length repeat exceeds header count".into());
                }
                lens.resize(lens.len() + n, val);
            }
            _ => return Err("gzip: invalid code-length symbol".into()),
        }
    }
    if lens[256] == 0 {
        return Err("gzip: missing end-of-block symbol".into());
    }
    Ok((Huff::build(&lens[..hlit])?, Huff::build(&lens[hlit..])?))
}

fn inflate_huff(
    bits: &mut Bits<'_>,
    ll: &Huff,
    dd: &Huff,
    member_start: usize,
    out: &mut Vec<u8>,
    limit: Option<usize>,
) -> Result<(), String> {
    loop {
        match ll.decode(bits)? {
            lit @ 0..=255 => {
                check_limit(out.len(), 1, limit)?;
                out.push(lit as u8);
            }
            256 => return Ok(()),
            sym @ 257..=285 => {
                let li = (sym - 257) as usize;
                let length = LEN_BASE[li] as usize + bits.take(LEN_EXTRA[li] as u32)? as usize;
                let di = dd.decode(bits)? as usize;
                if di >= DIST_BASE.len() {
                    return Err("gzip: invalid distance code".into());
                }
                let dist = DIST_BASE[di] as usize + bits.take(DIST_EXTRA[di] as u32)? as usize;
                if dist == 0 || dist > out.len() - member_start {
                    return Err("gzip: invalid back-reference distance".into());
                }
                check_limit(out.len(), length, limit)?;
                let start = out.len() - dist;
                if dist == 1 {
                    let b = out[start];
                    out.resize(out.len() + length, b);
                } else {
                    let mut rem = length;
                    while rem > 0 {
                        let chunk = rem.min(out.len() - start);
                        out.extend_from_within(start..start + chunk);
                        rem -= chunk;
                    }
                }
            }
            _ => return Err("gzip: invalid literal/length symbol".into()),
        }
    }
}

fn inflate_member(data: &[u8], start_pos: usize, out: &mut Vec<u8>, limit: Option<usize>) -> Result<usize, String> {
    let member_start = out.len();
    let mut bits = Bits::new(data, start_pos);
    loop {
        let bfinal = bits.take(1)?;
        match bits.take(2)? {
            0 => {
                bits.align_to_byte();
                if bits.data.len() - bits.pos < 4 {
                    return Err("gzip: truncated stored block header".into());
                }
                let len = u16::from_le_bytes([bits.data[bits.pos], bits.data[bits.pos + 1]]);
                let nlen = u16::from_le_bytes([bits.data[bits.pos + 2], bits.data[bits.pos + 3]]);
                bits.pos += 4;
                if len != !nlen {
                    return Err("gzip: stored block length mismatch".into());
                }
                let len = len as usize;
                if bits.data.len() - bits.pos < len {
                    return Err("gzip: truncated stored block".into());
                }
                check_limit(out.len(), len, limit)?;
                out.extend_from_slice(&bits.data[bits.pos..bits.pos + len]);
                bits.pos += len;
            }
            1 => {
                let (ll, dd) = fixed_trees();
                inflate_huff(&mut bits, &ll, &dd, member_start, out, limit)?;
            }
            2 => {
                let (ll, dd) = read_dynamic_trees(&mut bits)?;
                inflate_huff(&mut bits, &ll, &dd, member_start, out, limit)?;
            }
            _ => return Err("gzip: invalid DEFLATE block type".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    bits.align_to_byte();
    Ok(bits.pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    // Real Python zlib/gzip test vectors covering stored (btype=0), fixed (btype=1),
    // dynamic Huffman with FEXTRA+FNAME+FCOMMENT+FHCRC (btype=2), >9-bit Huffman codes, and a gzip bomb.
    const FASTA_SHORT: &[u8] = b">sp|P69905|HBA_HUMAN\nMVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH\n";
    const VEC_STORED: &str = "1f8b08000000000000ff014900b6ff3e73707c5036393930357c4842415f48554d414e0a4d564c535041444b544e564b414157474b5647414841474559474145414c45524d464c53465054544b545946504846444c53480aa234bc3c49000000";
    const VEC_FIXED: &str = "1f8b08000000000000ffb32b2ea80930b3b43430adf170728cf708f575f4e3f20df3090e7074f10ef10bf376740c77f70e7377f47074778d74777475f4710df275f309760b0809f10e89740bf07073f109f6e0b21bbe060100450d54d724010000";
    const VEC_DYNAMIC: &str = "1f8b081e0000000000ff0600424302001b0070726f7465696e732e66617374610066696e636820746573740023abd5cfcf6ac3300c06f07b9ea2afb0ed5ef8882d7948314e2c547c6c21ac836e0da3efcf9c9d76dc754627a33fbfefb83d1daeebc7fded76bfbc7f1eceb7ed7a1e26d75a10c4b20b7062714602c7c688d0b84ca4958a9958a39228684d5c31bb70621147805a8623790853c9d0da2b6842125d3c14cf24da8746553705921644b2024fa81a8414d5abb95a95b60cc7edf9b7f1b23e7662522b314a851b7437660fd199bb9097bed85b39d9bc10c54adc8956027ce25ca487fa712a836a60edf74356612398d6a8690ca2dd5e62a6be89b3ab8fdedb12b1eccee233d06671073b7abe1eaca5ee7c397caddb7a7e0c1843244eafa2532ef3d2b39cda7ffc1ba63fbee11b0f74d4ab49020000";
    const VEC_LONG_CODES: &str = "1f8b08000000000000ff05c18101c3300cc3b0dbb6b5892d91ffbf33e0f3fdfd9ee779dff77dcf39e79c73eebdf7de7befbdf7cecccccccccccccccccccceeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee6e922449922449922449922449922449922449922469dbb66ddbb66ddbb66ddbb66ddbb66ddbb66ddbb66ddbb66ddbb66ddbb66ddbb62d000000000000000000000000000000000000000000000000000000000000000000000080aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa7fa3cd881461020000";

    #[test]
    fn decompresses_deflate_modes_multi_member_and_passthrough() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert!(!is_gzip(b">p1\nMKTAY\n") && is_gzip(&[0x1f, 0x8b, 0x08]));
        let plain = b">p1\nMKTAY\n";
        let got = maybe_gunzip(plain, Some(1024)).unwrap();
        assert!(matches!(got, Cow::Borrowed(_)) && &*got == plain);

        // Stored (btype=0) & Fixed Huffman (btype=1)
        assert_eq!(&*maybe_gunzip(&hex(VEC_STORED), None).unwrap(), FASTA_SHORT);
        assert_eq!(&*maybe_gunzip(&hex(VEC_FIXED), None).unwrap(), FASTA_SHORT.repeat(4).as_slice());

        // Concatenated multi-member gzip (BGZF / NCBI .faa.gz)
        let mut multi = hex(VEC_STORED);
        multi.extend_from_slice(&hex(VEC_FIXED));
        assert_eq!(&*maybe_gunzip(&multi, None).unwrap(), FASTA_SHORT.repeat(5).as_slice());
        // zero padding after the last member ends the data; anything else there is still an error
        multi.extend_from_slice(&[0; 512]);
        assert_eq!(&*maybe_gunzip(&multi, None).unwrap(), FASTA_SHORT.repeat(5).as_slice());
        multi.push(1);
        assert!(maybe_gunzip(&multi, None).is_err());

        // Dynamic Huffman (btype=2) with FEXTRA, FNAME, FCOMMENT, FHCRC
        let mut want_dyn = Vec::new();
        want_dyn.extend_from_slice(b">p1 hemoglobin alpha\nMVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR\n");
        want_dyn.extend_from_slice(b">p2 hemoglobin beta\nMVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH\n");
        want_dyn.extend_from_slice(b">p3 repeat\n");
        want_dyn.extend_from_slice(&b"ACDEFGHIKLMNPQRSTVWY".repeat(10));
        want_dyn.push(b'\n');
        want_dyn.extend_from_slice(&[b'M'; 40]);
        want_dyn.push(b'\n');
        assert_eq!(&*maybe_gunzip(&hex(VEC_DYNAMIC), None).unwrap(), want_dyn.as_slice());

        // Dynamic Huffman with >9-bit codes (slow lookup path)
        let fib = [1usize, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233];
        let mut want_long = Vec::new();
        for (i, &cnt) in fib.iter().enumerate() {
            want_long.resize(want_long.len() + cnt, b'A' + i as u8);
        }
        assert_eq!(&*maybe_gunzip(&hex(VEC_LONG_CODES), None).unwrap(), want_long.as_slice());
    }

    #[test]
    fn rejects_corrupted_crc_isize_header_and_gzip_bomb() {
        // Corrupted CRC-32
        let mut bad_crc = hex(VEC_STORED);
        let n = bad_crc.len();
        bad_crc[n - 8] ^= 0xFF;
        assert!(maybe_gunzip(&bad_crc, None).unwrap_err().contains("CRC-32"));

        // Corrupted ISIZE
        let mut bad_isize = hex(VEC_STORED);
        bad_isize[n - 1] ^= 0x01;
        assert!(maybe_gunzip(&bad_isize, None).unwrap_err().contains("size mismatch"));

        // Corrupted FHCRC in header
        let mut bad_hcrc = hex(VEC_DYNAMIC);
        bad_hcrc[12] ^= 0x01; // flip byte in FEXTRA covered by FHCRC
        assert!(maybe_gunzip(&bad_hcrc, None).unwrap_err().contains("header CRC"));

        // Truncated stream
        assert!(maybe_gunzip(&hex(VEC_FIXED)[..20], None).is_err());

        // High-expansion stream: 230 bytes expanding to 200,000 bytes stopped at limit
        let mut large = hex("1f8b08000000000000ffedc13101000000c2a06ceb5fca0cfe4001");
        large.resize(large.len() + 193, 0);
        large.extend_from_slice(&hex("af01d16aebac400d0300"));
        assert_eq!(maybe_gunzip(&large, Some(200_000)).unwrap().len(), 200_000);
        let err = maybe_gunzip(&large, Some(10_000)).unwrap_err();
        assert!(err.contains("exceeds"), "{err}");
    }
}
