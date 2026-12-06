//! Minimal cross-platform dynamic library loader (`dlopen`/`dlsym` on Unix, `LoadLibraryA`/`GetProcAddress` on Windows).
#![allow(dead_code)]
use std::ffi::{c_char, c_void};

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))] // dlopen lives in libdl before glibc 2.34
extern "C" {
    fn dlopen(name: *const c_char, flags: std::ffi::c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}

#[cfg(windows)]
extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// Opens a shared library by NUL-terminated ASCII/UTF-8 name; returns null on failure.
pub unsafe fn open(name: &[u8]) -> *mut c_void {
    #[cfg(unix)]
    { dlopen(name.as_ptr() as _, 2 /* RTLD_NOW */) }
    #[cfg(windows)]
    { LoadLibraryA(name.as_ptr() as _) }
}

/// Opens the first library from `names` that loads, or returns null.
pub unsafe fn open_any(names: &[&[u8]]) -> *mut c_void {
    names.iter().find_map(|&n| {
        let p = open(n);
        (!p.is_null()).then_some(p)
    }).unwrap_or(std::ptr::null_mut())
}

/// Looks up a NUL-terminated symbol name in an opened library; returns null if absent.
pub unsafe fn sym(lib: *mut c_void, name: &[u8]) -> *mut c_void {
    #[cfg(unix)]
    { dlsym(lib, name.as_ptr() as _) }
    #[cfg(windows)]
    { GetProcAddress(lib, name.as_ptr() as _) }
}
