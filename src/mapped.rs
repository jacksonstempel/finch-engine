//! The weights file mapped into memory (read-only), so that the int8 matrices are read where the file is: by the CPU
//! kernels in place, and by the GPU backends straight from here into card memory, with no copy in between. A thread
//! touches every page once, in file order, so that a file not yet in the disk cache is read while the GPU driver
//! starts. Where the file cannot be mapped it is read once into one buffer.
//!
//! The file must not change while finch runs (a truncated mapped file is a crash, as with any mapped file).
use std::fs::File;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Read weights files whole into memory instead of mapping them (`finch serve`): on a cluster a mapped file on
/// network storage is read page by page while the first proteins run, which stalls them; one sequential read
/// before any work is quick, and the copy then stays in memory (it is not a cache the system may drop).
static READ_WHOLE: AtomicBool = AtomicBool::new(false);

/// Weights files opened from now on are read whole into memory (see `READ_WHOLE`).
pub fn read_whole() {
    READ_WHOLE.store(true, Ordering::SeqCst);
}

pub struct Map {
    ptr: *const u8,
    len: usize,
    owned: Option<Vec<u64>>, // the fallback: the file read into memory (u64: aligned for every element type)
}

// SAFETY: the bytes are never written after the map is made; shared reads from any thread are fine.
unsafe impl Send for Map {}
unsafe impl Sync for Map {}

impl Map {
    /// Maps `file` read-only (falling back to reading it into memory).
    ///
    /// # Safety
    /// The file must not be modified or truncated by another process while the returned `Map` is alive.
    pub unsafe fn open(file: &File) -> Result<Arc<Map>, String> {
        let raw_len = file.metadata().map_err(|e| e.to_string())?.len();
        let len = usize::try_from(raw_len)
            .ok()
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| "file is too large to map".to_string())?;
        let mapped = if READ_WHOLE.load(Ordering::SeqCst) { None } else { os::map(file, len) };
        let map = match mapped {
            Some(ptr) => Arc::new(Map { ptr, len, owned: None }),
            None => {
                let mut buf = vec![0u64; len.div_ceil(8)];
                // SAFETY: the u64s viewed as their bytes
                let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, len) };
                use std::io::{Read, Seek, SeekFrom};
                let mut f = file;
                f.seek(SeekFrom::Start(0)).and_then(|_| f.read_exact(bytes)).map_err(|e| format!("read: {e}"))?;
                return Ok(Arc::new(Map { ptr: buf.as_ptr() as *const u8, len, owned: Some(buf) }));
            }
        };
        // read ahead on a thread of its own: one byte per page, in order (the kernel's read-ahead does the rest).
        // Stop early if the caller has already dropped the mapping.
        let ahead = map.clone();
        let _ = std::thread::Builder::new().name("finch-readahead".into()).spawn(move || {
            let mut sum = 0u8;
            for (step, at) in (0..ahead.len).step_by(4096).enumerate() {
                if step & 255 == 0 && Arc::strong_count(&ahead) == 1 {
                    break;
                }
                // SAFETY: inside the mapping; a volatile read so that it is not optimized away
                sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(ahead.ptr.add(at)) });
            }
            std::hint::black_box(sum);
        });
        Ok(map)
    }
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: ptr..ptr+len is mapped (or owned) for the life of self
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        if self.owned.is_none() {
            os::unmap(self.ptr, self.len);
        }
    }
}

/// int8 values: a part of a mapped file, or values of their own (built in memory, or changed: changing a mapped part
/// copies it first).
pub struct I8s(I8sInner);

enum I8sInner {
    Mapped(Arc<Map>, usize, usize), // the map, offset, length
    Owned(Vec<i8>),
}

impl I8s {
    /// `len` values at byte `at` of the map; None if outside it.
    pub fn mapped(map: &Arc<Map>, at: usize, len: usize) -> Option<I8s> {
        (at.checked_add(len)? <= map.len).then(|| I8s(I8sInner::Mapped(map.clone(), at, len)))
    }
}

impl Deref for I8s {
    type Target = [i8];
    fn deref(&self) -> &[i8] {
        match &self.0 {
            // SAFETY: inside the map (checked in `mapped`); i8 and u8 have the same layout
            I8sInner::Mapped(m, at, len) => unsafe { std::slice::from_raw_parts(m.ptr.add(*at) as *const i8, *len) },
            I8sInner::Owned(v) => v,
        }
    }
}

impl DerefMut for I8s {
    fn deref_mut(&mut self) -> &mut [i8] {
        if let I8sInner::Mapped(..) = self.0 {
            self.0 = I8sInner::Owned(self.to_vec());
        }
        match &mut self.0 {
            I8sInner::Owned(v) => v,
            I8sInner::Mapped(..) => unreachable!(),
        }
    }
}

impl From<Vec<i8>> for I8s {
    fn from(v: Vec<i8>) -> I8s {
        I8s(I8sInner::Owned(v))
    }
}

impl FromIterator<i8> for I8s {
    fn from_iter<I: IntoIterator<Item = i8>>(it: I) -> I8s {
        I8s(I8sInner::Owned(it.into_iter().collect()))
    }
}

#[cfg(unix)]
mod os {
    use std::ffi::c_void;
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
    pub fn map(file: &std::fs::File, len: usize) -> Option<*const u8> {
        if len == 0 || std::env::var_os("FINCH_NO_MMAP").is_some() {
            return None;
        }
        // SAFETY: a new private read-only mapping of the whole file; MAP_FAILED is -1
        let p = unsafe { mmap(std::ptr::null_mut(), len, 1 /* PROT_READ */, 2 /* MAP_PRIVATE */, file.as_raw_fd(), 0) };
        (p as isize != -1 && !p.is_null()).then_some(p as *const u8)
    }
    pub fn unmap(p: *const u8, len: usize) {
        // SAFETY: a mapping made by `map`, no longer referenced
        unsafe { munmap(p as *mut c_void, len) };
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(file: *mut c_void, attrs: *mut c_void, protect: u32, hi: u32, lo: u32, name: *const u16) -> *mut c_void;
        fn MapViewOfFile(mapping: *mut c_void, access: u32, hi: u32, lo: u32, bytes: usize) -> *mut c_void;
        fn UnmapViewOfFile(base: *const c_void) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
    }
    pub fn map(file: &std::fs::File, len: usize) -> Option<*const u8> {
        if len == 0 || std::env::var_os("FINCH_NO_MMAP").is_some() {
            return None;
        }
        // SAFETY: a read-only view of the whole file; the view keeps the mapping object alive after its handle closes
        unsafe {
            let h = CreateFileMappingW(file.as_raw_handle() as *mut c_void, std::ptr::null_mut(), 2 /* PAGE_READONLY */, 0, 0, std::ptr::null());
            if h.is_null() {
                return None;
            }
            let p = MapViewOfFile(h, 4 /* FILE_MAP_READ */, 0, 0, len);
            CloseHandle(h);
            (!p.is_null()).then_some(p as *const u8)
        }
    }
    pub fn unmap(p: *const u8, _len: usize) {
        // SAFETY: a view made by `map`, no longer referenced
        unsafe { UnmapViewOfFile(p as *const c_void) };
    }
}
