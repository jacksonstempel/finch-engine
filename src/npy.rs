//! Minimal .npy writer (little-endian, C order) for --dump; read by tools/compare.py with numpy.
#![allow(dead_code)]
use std::io::Write;
use std::path::Path;

pub trait Elem: Copy {
    const DESCR: &'static str;
    fn put(self, out: &mut Vec<u8>);
}
impl Elem for f32 {
    const DESCR: &'static str = "<f4";
    fn put(self, out: &mut Vec<u8>) { out.extend_from_slice(&self.to_le_bytes()) }
}
impl Elem for i32 {
    const DESCR: &'static str = "<i4";
    fn put(self, out: &mut Vec<u8>) { out.extend_from_slice(&self.to_le_bytes()) }
}

pub fn encode<T: Elem>(data: &[T], shape: &[usize]) -> Vec<u8> {
    assert_eq!(data.len(), shape.iter().product::<usize>(), "npy: data length does not match shape");
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let shape = match dims.len() { 1 => format!("({},)", dims[0]), _ => format!("({})", dims.join(", ")) };
    let mut header = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {shape}, }}", T::DESCR);
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &x in data {
        x.put(&mut out);
    }
    out
}

pub fn write<T: Elem>(path: &Path, data: &[T], shape: &[usize]) -> std::io::Result<()> {
    std::fs::File::create(path)?.write_all(&encode(data, shape))
}

#[cfg(test)]
mod tests {
    #[test]
    fn header_is_aligned_and_data_follows() {
        let b = super::encode(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
        assert_eq!((10 + hlen) % 64, 0);
        assert!(std::str::from_utf8(&b[10..10 + hlen]).unwrap().contains("'shape': (2, 3)"));
        assert_eq!(b.len(), 10 + hlen + 24);
        assert_eq!(&b[10 + hlen..10 + hlen + 4], &1.0f32.to_le_bytes());
    }
}
