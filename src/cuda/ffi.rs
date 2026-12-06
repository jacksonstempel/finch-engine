//! The part of the CUDA driver API the backend uses, declared by hand (no crates, nothing linked): the library the
//! NVIDIA driver installs is opened at run time (libcuda.so.1 / nvcuda.dll), so a computer without it simply has no
//! CUDA device. Signatures and constants are those of cuda.h (CUDA 13.0); where the header renames a function
//! (`#define cuMemAlloc cuMemAlloc_v2`), the library's name is used: those are the ones every driver exports.
#![allow(non_snake_case)]
use std::ffi::{c_char, c_void, CStr};

pub type CuResult = i32;
pub type Ptr = *mut c_void; // CUcontext, CUmodule, CUfunction, CUstream, CUevent
pub type DevPtr = u64; // CUdeviceptr

/// CUtensorMap: 128 opaque bytes that describe a matrix on the card to the H100's bulk copies.
#[derive(Clone, Copy)]
#[repr(C, align(128))]
pub struct TMap(pub [u64; 16]);

#[cfg(unix)]
mod dl {
    use std::ffi::{c_char, c_int, c_void};
    #[cfg_attr(target_os = "linux", link(name = "dl"))] // dlopen lives in libdl before glibc 2.34
    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    #[cfg(target_os = "macos")]
    pub const NAMES: &[&[u8]] = &[];
    #[cfg(not(target_os = "macos"))]
    pub const NAMES: &[&[u8]] = &[b"libcuda.so.1\0", b"libcuda.so\0"];
    pub unsafe fn open(name: &[u8]) -> *mut c_void {
        dlopen(name.as_ptr() as _, 2 /* RTLD_NOW */)
    }
    pub unsafe fn sym(lib: *mut c_void, name: &[u8]) -> *mut c_void {
        dlsym(lib, name.as_ptr() as _)
    }
}

#[cfg(windows)]
mod dl {
    use std::ffi::{c_char, c_void};
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub const NAMES: &[&[u8]] = &[b"nvcuda.dll\0"];
    pub unsafe fn open(name: &[u8]) -> *mut c_void {
        LoadLibraryA(name.as_ptr() as _)
    }
    pub unsafe fn sym(lib: *mut c_void, name: &[u8]) -> *mut c_void {
        GetProcAddress(lib, name.as_ptr() as _)
    }
}

macro_rules! cu_fns {
    ($($name:ident: fn($($arg:ty),*) -> CuResult;)*) => {
        /// The driver's functions, looked up by name when the library is opened.
        pub struct Fns { $(pub $name: unsafe extern "system" fn($($arg),*) -> CuResult,)* }
        impl Fns {
            unsafe fn load(lib: *mut c_void) -> Result<Fns, String> {
                Ok(Fns { $($name: {
                    let p = dl::sym(lib, concat!(stringify!($name), "\0").as_bytes());
                    if p.is_null() {
                        return Err(concat!("the CUDA library lacks ", stringify!($name)).to_string());
                    }
                    std::mem::transmute::<*mut c_void, unsafe extern "system" fn($($arg),*) -> CuResult>(p)
                },)* })
            }
        }
    };
}

// CUdevice is an int; size_t is usize; unsigned int is u32
cu_fns! {
    cuInit: fn(u32) -> CuResult;
    cuDriverGetVersion: fn(*mut i32) -> CuResult;
    cuDeviceGetCount: fn(*mut i32) -> CuResult;
    cuDeviceGet: fn(*mut i32, i32) -> CuResult;
    cuDeviceGetName: fn(*mut c_char, i32, i32) -> CuResult;
    cuDeviceTotalMem_v2: fn(*mut usize, i32) -> CuResult;
    cuDeviceGetAttribute: fn(*mut i32, i32, i32) -> CuResult;
    cuCtxCreate_v2: fn(*mut Ptr, u32, i32) -> CuResult;
    cuCtxSetCurrent: fn(Ptr) -> CuResult;
    cuCtxDestroy_v2: fn(Ptr) -> CuResult;
    cuMemGetInfo_v2: fn(*mut usize, *mut usize) -> CuResult;
    cuModuleLoadDataEx: fn(*mut Ptr, *const c_void, u32, *mut i32, *mut *mut c_void) -> CuResult;
    cuModuleUnload: fn(Ptr) -> CuResult;
    cuModuleGetFunction: fn(*mut Ptr, Ptr, *const c_char) -> CuResult;
    cuFuncSetAttribute: fn(Ptr, i32, i32) -> CuResult;
    // (map, data type, rank, address, dimensions, strides, box, element strides, interleave, swizzle, L2 promotion, fill)
    cuTensorMapEncodeTiled: fn(*mut TMap, i32, u32, *mut c_void, *const u64, *const u64, *const u32, *const u32, i32, i32, i32, i32) -> CuResult;
    cuMemAlloc_v2: fn(*mut DevPtr, usize) -> CuResult;
    cuMemFree_v2: fn(DevPtr) -> CuResult;
    cuMemHostAlloc: fn(*mut *mut c_void, usize, u32) -> CuResult;
    cuMemFreeHost: fn(*mut c_void) -> CuResult;
    cuMemsetD8_v2: fn(DevPtr, u8, usize) -> CuResult;
    cuMemcpyHtoD_v2: fn(DevPtr, *const c_void, usize) -> CuResult;
    cuMemcpyDtoH_v2: fn(*mut c_void, DevPtr, usize) -> CuResult;
    cuMemcpyHtoDAsync_v2: fn(DevPtr, *const c_void, usize, Ptr) -> CuResult;
    cuMemcpyDtoHAsync_v2: fn(*mut c_void, DevPtr, usize, Ptr) -> CuResult;
    cuStreamCreate: fn(*mut Ptr, u32) -> CuResult;
    cuStreamDestroy_v2: fn(Ptr) -> CuResult;
    cuStreamSynchronize: fn(Ptr) -> CuResult;
    cuStreamWaitEvent: fn(Ptr, Ptr, u32) -> CuResult;
    cuEventCreate: fn(*mut Ptr, u32) -> CuResult;
    cuEventDestroy_v2: fn(Ptr) -> CuResult;
    cuEventRecord: fn(Ptr, Ptr) -> CuResult;
    cuEventSynchronize: fn(Ptr) -> CuResult;
    cuLaunchKernel: fn(Ptr, u32, u32, u32, u32, u32, u32, u32, Ptr, *mut *mut c_void, *mut *mut c_void) -> CuResult;
    cuGetErrorString: fn(CuResult, *mut *const c_char) -> CuResult;
}

pub const ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub const ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub const ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
pub const FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
pub const TENSOR_MAP_DATA_TYPE_FLOAT16: i32 = 6;
pub const TENSOR_MAP_SWIZZLE_128B: i32 = 3;
pub const CTX_SCHED_SPIN: u32 = 1; // wait for the card by spinning: exact times
pub const CTX_SCHED_BLOCKING_SYNC: u32 = 4; // wait for the card asleep: no processor core burnt
pub const STREAM_NON_BLOCKING: u32 = 1; // CU_STREAM_NON_BLOCKING
pub const EVENT_DISABLE_TIMING: u32 = 2; // CU_EVENT_DISABLE_TIMING
pub const MEMHOSTALLOC_PORTABLE: u32 = 1; // CU_MEMHOSTALLOC_PORTABLE
const JIT_ERROR_LOG_BUFFER: i32 = 5;
const JIT_ERROR_LOG_BUFFER_SIZE_BYTES: i32 = 6;

impl Fns {
    /// Opens the driver's library and initializes it.
    pub fn open() -> Result<Fns, String> {
        // SAFETY: the symbols are looked up by their documented names and called with their documented signatures
        unsafe {
            let lib = dl::NAMES.iter().map(|name| dl::open(name)).find(|p| !p.is_null()).ok_or("no CUDA library (NVIDIA driver) on this computer")?;
            let f = Fns::load(lib)?;
            f.check((f.cuInit)(0), "cuInit")?;
            Ok(f)
        }
    }

    /// A CUresult as an error message.
    pub fn check(&self, r: CuResult, what: &str) -> Result<(), String> {
        match r {
            0 => Ok(()),
            2 => Err(format!("{what}: out of GPU memory")),
            100 => Err("no CUDA device on this computer".to_string()),
            222 => Err(format!("{what}: the NVIDIA driver is older than finch's kernels need; update the driver")),
            _ => {
                let mut text: *const c_char = std::ptr::null();
                // SAFETY: cuGetErrorString stores a pointer to a static string, or leaves null for an unknown code
                let name = unsafe {
                    (self.cuGetErrorString)(r, &mut text);
                    if text.is_null() { "unknown error".into() } else { CStr::from_ptr(text).to_string_lossy() }
                };
                Err(format!("{what}: {name} (CUDA error {r})"))
            }
        }
    }

    /// Loads a module for the current context's card: machine code (a cubin) as it is, or a PTX text (it must end with
    /// a NUL) compiled first; an error carries the compiler's own message.
    pub unsafe fn module(&self, image: &[u8], what: &str) -> Result<Ptr, String> {
        assert!(image.starts_with(b"\x7fELF") || image.ends_with(b"\0"));
        let mut log = vec![0u8; 4096];
        let mut options = [JIT_ERROR_LOG_BUFFER, JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        // option values are passed in the pointer itself: the buffer's address, and its size as a number
        let mut values = [log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
        let mut module = std::ptr::null_mut();
        let r = (self.cuModuleLoadDataEx)(&mut module, image.as_ptr() as _, 2, options.as_mut_ptr(), values.as_mut_ptr());
        self.check(r, what).map_err(|e| {
            let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
            let text = String::from_utf8_lossy(&log[..end]);
            if text.trim().is_empty() { e } else { format!("{e}: {}", text.trim()) }
        })?;
        Ok(module)
    }
}
