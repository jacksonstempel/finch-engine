//! Minimal zero-dependency bindings to Apple Metal via Objective-C runtime (`libobjc.A.dylib` and
//! `Metal.framework`), opened dynamically at run time so building or running finch needs no crates
//! and no Xcode installation. Only active on macOS; other targets use a no-op stub in `src/metal.rs`.
#![cfg(target_os = "macos")]
#![allow(non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};

pub type Id = *mut c_void;
pub type Sel = *mut c_void;

/// `MTLSize`: `{ width, height, depth }` as three `NSUInteger` (`usize`) values.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MTLSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl MTLSize {
    pub const fn new(width: usize, height: usize, depth: usize) -> MTLSize {
        MTLSize { width, height, depth }
    }
}

/// `MTLResourceStorageModeShared = 0` (CPU + GPU unified memory, zero-copy on Apple Silicon).
pub const STORAGE_SHARED: usize = 0;
/// `MTLCommandBufferStatusError = 5`.
pub const CMD_STATUS_ERROR: usize = 5;
/// Apple GPU families (`MTLGPUFamily`): Apple7 = M1 (1007), Apple8 = M2 (1008), Apple9 = M3/M4 (1009).
pub const GPU_FAMILY_APPLE7: isize = 1007;
pub const GPU_FAMILY_APPLE8: isize = 1008;
pub const GPU_FAMILY_APPLE9: isize = 1009;

extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// RAII Objective-C autorelease pool guard so temporary Foundation/Metal objects never leak.
pub struct AutoPool {
    pop: unsafe extern "C" fn(*mut c_void),
    token: *mut c_void,
}

impl Drop for AutoPool {
    fn drop(&mut self) {
        if !self.token.is_null() {
            unsafe { (self.pop)(self.token) };
        }
    }
}

/// Dynamically loaded Objective-C & Metal runtime entry points and interned selectors.
#[derive(Clone, Copy)]
pub struct Rt {
    objc_getClass: unsafe extern "C" fn(*const c_char) -> Id,
    sel_registerName: unsafe extern "C" fn(*const c_char) -> Sel,
    msg_send: *const c_void,
    pool_push: unsafe extern "C" fn() -> *mut c_void,
    pool_pop: unsafe extern "C" fn(*mut c_void),
    create_default: unsafe extern "C" fn() -> Id,
    copy_all: Option<unsafe extern "C" fn() -> Id>,

    // Interned selectors
    sel_retain: Sel,
    sel_release: Sel,
    sel_count: Sel,
    sel_objectAtIndex: Sel,
    sel_stringWithUTF8String: Sel,
    sel_UTF8String: Sel,
    sel_localizedDescription: Sel,
    sel_name: Sel,
    sel_recommendedMaxWorkingSetSize: Sel,
    sel_hasUnifiedMemory: Sel,
    sel_isLowPower: Sel,
    sel_maxBufferLength: Sel,
    sel_supportsFamily: Sel,
    sel_respondsToSelector: Sel,
    sel_newCommandQueue: Sel,
    sel_newBufferWithLength: Sel,
    sel_newLibraryWithSource: Sel,
    sel_newFunctionWithName: Sel,
    sel_newComputePipelineState: Sel,
    sel_maxTotalThreadsPerThreadgroup: Sel,
    sel_threadExecutionWidth: Sel,
    sel_contents: Sel,
    sel_length: Sel,
    sel_commandBuffer: Sel,
    sel_computeCommandEncoder: Sel,
    sel_setComputePipelineState: Sel,
    sel_setBuffer: Sel,
    sel_setBytes: Sel,
    sel_dispatchThreadgroups: Sel,
    sel_endEncoding: Sel,
    sel_commit: Sel,
    sel_waitUntilCompleted: Sel,
    sel_status: Sel,
    sel_error: Sel,
    sel_GPUStartTime: Sel,
    sel_GPUEndTime: Sel,
}

unsafe impl Send for Rt {}
unsafe impl Sync for Rt {}

/// Owned +1 retained Objective-C / Metal object released automatically on Drop.
pub struct Obj {
    pub ptr: Id,
    rt: Rt,
}

impl Obj {
    /// Wraps a +1 owned object (from `new*` / `copy*` / `MTLCreate*`). Returns None if null.
    pub unsafe fn own(ptr: Id, rt: Rt) -> Option<Obj> {
        if ptr.is_null() { None } else { Some(Obj { ptr, rt }) }
    }
    /// Retains a borrowed/autoreleased object and returns an owned wrapper.
    pub unsafe fn retain(ptr: Id, rt: Rt) -> Option<Obj> {
        if ptr.is_null() {
            return None;
        }
        let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(rt.msg_send);
        let p = f(ptr, rt.sel_retain);
        Some(Obj { ptr: p, rt })
    }
}

impl Drop for Obj {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(self.rt.msg_send);
                f(self.ptr, self.rt.sel_release);
            }
        }
    }
}

impl Rt {
    pub fn open() -> Result<Rt, String> {
        unsafe {
            let load_lib = |path: &[u8]| -> Result<*mut c_void, String> {
                let p = dlopen(path.as_ptr() as _, 2 /* RTLD_NOW */);
                if p.is_null() {
                    Err(format!("cannot open {}", String::from_utf8_lossy(&path[..path.len() - 1])))
                } else {
                    Ok(p)
                }
            };
            let load_sym = |lib: *mut c_void, name: &[u8]| -> Result<*mut c_void, String> {
                let p = dlsym(lib, name.as_ptr() as _);
                if p.is_null() {
                    Err(format!("missing symbol {}", String::from_utf8_lossy(&name[..name.len() - 1])))
                } else {
                    Ok(p)
                }
            };

            let objc = load_lib(b"/usr/lib/libobjc.A.dylib\0")?;
            let _foundation = load_lib(b"/System/Library/Frameworks/Foundation.framework/Foundation\0")?;
            let metal = load_lib(b"/System/Library/Frameworks/Metal.framework/Metal\0")?;

            let objc_getClass: unsafe extern "C" fn(*const c_char) -> Id =
                std::mem::transmute(load_sym(objc, b"objc_getClass\0")?);
            let sel_registerName: unsafe extern "C" fn(*const c_char) -> Sel =
                std::mem::transmute(load_sym(objc, b"sel_registerName\0")?);
            let msg_send = load_sym(objc, b"objc_msgSend\0")? as *const c_void;
            let pool_push: unsafe extern "C" fn() -> *mut c_void =
                std::mem::transmute(load_sym(objc, b"objc_autoreleasePoolPush\0")?);
            let pool_pop: unsafe extern "C" fn(*mut c_void) =
                std::mem::transmute(load_sym(objc, b"objc_autoreleasePoolPop\0")?);
            let create_default: unsafe extern "C" fn() -> Id =
                std::mem::transmute(load_sym(metal, b"MTLCreateSystemDefaultDevice\0")?);
            let copy_all_ptr = dlsym(metal, b"MTLCopyAllDevices\0".as_ptr() as _);
            let copy_all = if copy_all_ptr.is_null() {
                None
            } else {
                Some(std::mem::transmute(copy_all_ptr))
            };

            let sel = |s: &[u8]| sel_registerName(s.as_ptr() as _);
            Ok(Rt {
                objc_getClass,
                sel_registerName,
                msg_send,
                pool_push,
                pool_pop,
                create_default,
                copy_all,
                sel_retain: sel(b"retain\0"),
                sel_release: sel(b"release\0"),
                sel_count: sel(b"count\0"),
                sel_objectAtIndex: sel(b"objectAtIndex:\0"),
                sel_stringWithUTF8String: sel(b"stringWithUTF8String:\0"),
                sel_UTF8String: sel(b"UTF8String\0"),
                sel_localizedDescription: sel(b"localizedDescription\0"),
                sel_name: sel(b"name\0"),
                sel_recommendedMaxWorkingSetSize: sel(b"recommendedMaxWorkingSetSize\0"),
                sel_hasUnifiedMemory: sel(b"hasUnifiedMemory\0"),
                sel_isLowPower: sel(b"isLowPower\0"),
                sel_maxBufferLength: sel(b"maxBufferLength\0"),
                sel_supportsFamily: sel(b"supportsFamily:\0"),
                sel_respondsToSelector: sel(b"respondsToSelector:\0"),
                sel_newCommandQueue: sel(b"newCommandQueue\0"),
                sel_newBufferWithLength: sel(b"newBufferWithLength:options:\0"),
                sel_newLibraryWithSource: sel(b"newLibraryWithSource:options:error:\0"),
                sel_newFunctionWithName: sel(b"newFunctionWithName:\0"),
                sel_newComputePipelineState: sel(b"newComputePipelineStateWithFunction:error:\0"),
                sel_maxTotalThreadsPerThreadgroup: sel(b"maxTotalThreadsPerThreadgroup\0"),
                sel_threadExecutionWidth: sel(b"threadExecutionWidth\0"),
                sel_contents: sel(b"contents\0"),
                sel_length: sel(b"length\0"),
                sel_commandBuffer: sel(b"commandBuffer\0"),
                sel_computeCommandEncoder: sel(b"computeCommandEncoder\0"),
                sel_setComputePipelineState: sel(b"setComputePipelineState:\0"),
                sel_setBuffer: sel(b"setBuffer:offset:atIndex:\0"),
                sel_setBytes: sel(b"setBytes:length:atIndex:\0"),
                sel_dispatchThreadgroups: sel(b"dispatchThreadgroups:threadsPerThreadgroup:\0"),
                sel_endEncoding: sel(b"endEncoding\0"),
                sel_commit: sel(b"commit\0"),
                sel_waitUntilCompleted: sel(b"waitUntilCompleted\0"),
                sel_status: sel(b"status\0"),
                sel_error: sel(b"error\0"),
                sel_GPUStartTime: sel(b"GPUStartTime\0"),
                sel_GPUEndTime: sel(b"GPUEndTime\0"),
            })
        }
    }

    pub fn pool(&self) -> AutoPool {
        AutoPool { pop: self.pool_pop, token: unsafe { (self.pool_push)() } }
    }

    pub unsafe fn nsstring(&self, s: &str) -> Result<Id, String> {
        let c = CString::new(s).map_err(|_| "string contains NUL".to_string())?;
        let cls = (self.objc_getClass)(b"NSString\0".as_ptr() as _);
        if cls.is_null() {
            return Err("Foundation NSString class not found".into());
        }
        let f: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id = std::mem::transmute(self.msg_send);
        let id = f(cls, self.sel_stringWithUTF8String, c.as_ptr());
        if id.is_null() { Err("NSString allocation failed".into()) } else { Ok(id) }
    }

    pub unsafe fn read_nsstring(&self, obj: Id) -> String {
        if obj.is_null() {
            return String::new();
        }
        let f: unsafe extern "C" fn(Id, Sel) -> *const c_char = std::mem::transmute(self.msg_send);
        let p = f(obj, self.sel_UTF8String);
        if p.is_null() { String::new() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
    }

    pub unsafe fn error_text(&self, err: Id) -> String {
        if err.is_null() {
            return "unknown Metal error".into();
        }
        let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(self.msg_send);
        let desc = f(err, self.sel_localizedDescription);
        let s = self.read_nsstring(desc);
        if s.is_empty() { "unknown Metal error".into() } else { s }
    }

    pub unsafe fn all_devices(&self) -> Vec<Obj> {
        let _pool = self.pool();
        if let Some(copy_all) = self.copy_all {
            if let Some(arr) = Obj::own(copy_all(), *self) {
                let count_fn: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(self.msg_send);
                let get_fn: unsafe extern "C" fn(Id, Sel, usize) -> Id = std::mem::transmute(self.msg_send);
                let n = count_fn(arr.ptr, self.sel_count);
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    if let Some(d) = Obj::retain(get_fn(arr.ptr, self.sel_objectAtIndex, i), *self) {
                        out.push(d);
                    }
                }
                if !out.is_empty() {
                    return out;
                }
            }
        }
        Obj::own((self.create_default)(), *self).into_iter().collect()
    }

    pub unsafe fn device_name(&self, dev: Id) -> String {
        let _pool = self.pool();
        let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(self.msg_send);
        self.read_nsstring(f(dev, self.sel_name))
    }

    pub unsafe fn device_working_set(&self, dev: Id) -> u64 {
        let f: unsafe extern "C" fn(Id, Sel) -> u64 = std::mem::transmute(self.msg_send);
        f(dev, self.sel_recommendedMaxWorkingSetSize)
    }

    pub unsafe fn device_unified(&self, dev: Id) -> bool {
        let f: unsafe extern "C" fn(Id, Sel) -> u8 = std::mem::transmute(self.msg_send);
        f(dev, self.sel_hasUnifiedMemory) != 0
    }

    pub unsafe fn device_low_power(&self, dev: Id) -> bool {
        let f: unsafe extern "C" fn(Id, Sel) -> u8 = std::mem::transmute(self.msg_send);
        f(dev, self.sel_isLowPower) != 0
    }

    pub unsafe fn device_max_buffer(&self, dev: Id) -> usize {
        let f: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(self.msg_send);
        f(dev, self.sel_maxBufferLength)
    }

    pub unsafe fn device_supports_family(&self, dev: Id, family: isize) -> bool {
        let resp: unsafe extern "C" fn(Id, Sel, Sel) -> u8 = std::mem::transmute(self.msg_send);
        if resp(dev, self.sel_respondsToSelector, self.sel_supportsFamily) == 0 {
            return false;
        }
        let f: unsafe extern "C" fn(Id, Sel, isize) -> u8 = std::mem::transmute(self.msg_send);
        f(dev, self.sel_supportsFamily, family) != 0
    }

    pub unsafe fn new_command_queue(&self, dev: Id) -> Result<Obj, String> {
        let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(self.msg_send);
        Obj::own(f(dev, self.sel_newCommandQueue), *self).ok_or_else(|| "newCommandQueue failed".into())
    }

    pub unsafe fn new_buffer(&self, dev: Id, bytes: usize) -> Result<Obj, String> {
        let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id = std::mem::transmute(self.msg_send);
        Obj::own(f(dev, self.sel_newBufferWithLength, bytes.max(16), STORAGE_SHARED), *self)
            .ok_or_else(|| format!("out of GPU memory (buffer of {bytes} bytes)"))
    }

    pub unsafe fn buffer_contents(&self, buf: Id) -> *mut c_void {
        let f: unsafe extern "C" fn(Id, Sel) -> *mut c_void = std::mem::transmute(self.msg_send);
        f(buf, self.sel_contents)
    }

    pub unsafe fn new_library(&self, dev: Id, source: &str) -> Result<Obj, String> {
        let _pool = self.pool();
        let src = self.nsstring(source)?;
        let mut err: Id = std::ptr::null_mut();
        let f: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id = std::mem::transmute(self.msg_send);
        let lib = f(dev, self.sel_newLibraryWithSource, src, std::ptr::null_mut(), &mut err);
        Obj::own(lib, *self).ok_or_else(|| format!("Metal shader compile failed: {}", self.error_text(err)))
    }

    pub unsafe fn new_pipeline(&self, dev: Id, lib: Id, fn_name: &str) -> Result<Obj, String> {
        let _pool = self.pool();
        let name = self.nsstring(fn_name)?;
        let get_fn: unsafe extern "C" fn(Id, Sel, Id) -> Id = std::mem::transmute(self.msg_send);
        let func = Obj::own(get_fn(lib, self.sel_newFunctionWithName, name), *self)
            .ok_or_else(|| format!("Metal kernel {fn_name} not found"))?;
        let mut err: Id = std::ptr::null_mut();
        let make: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id = std::mem::transmute(self.msg_send);
        let pipe = make(dev, self.sel_newComputePipelineState, func.ptr, &mut err);
        Obj::own(pipe, *self).ok_or_else(|| format!("Metal pipeline {fn_name}: {}", self.error_text(err)))
    }

    pub unsafe fn pipe_max_threads(&self, pipe: Id) -> usize {
        let f: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(self.msg_send);
        f(pipe, self.sel_maxTotalThreadsPerThreadgroup)
    }

    pub unsafe fn command_buffer(&self, queue: Id) -> Result<Id, String> {
        let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(self.msg_send);
        let cb = f(queue, self.sel_commandBuffer);
        if cb.is_null() { Err("Metal commandBuffer failed".into()) } else { Ok(cb) }
    }

    pub unsafe fn compute_encoder(&self, cb: Id) -> Result<Id, String> {
        let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(self.msg_send);
        let enc = f(cb, self.sel_computeCommandEncoder);
        if enc.is_null() { Err("Metal computeCommandEncoder failed".into()) } else { Ok(enc) }
    }

    pub unsafe fn set_pipeline(&self, enc: Id, pipe: Id) {
        let f: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(self.msg_send);
        f(enc, self.sel_setComputePipelineState, pipe);
    }

    pub unsafe fn set_buffer(&self, enc: Id, buf: Id, offset: usize, index: usize) {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) = std::mem::transmute(self.msg_send);
        f(enc, self.sel_setBuffer, buf, offset, index);
    }

    pub unsafe fn set_bytes<T>(&self, enc: Id, val: &T, index: usize) {
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) = std::mem::transmute(self.msg_send);
        f(enc, self.sel_setBytes, val as *const T as *const c_void, std::mem::size_of::<T>(), index);
    }

    pub unsafe fn dispatch(&self, enc: Id, groups: MTLSize, threads: MTLSize) {
        let f: unsafe extern "C" fn(Id, Sel, MTLSize, MTLSize) = std::mem::transmute(self.msg_send);
        f(enc, self.sel_dispatchThreadgroups, groups, threads);
    }

    pub unsafe fn end_encoding(&self, enc: Id) {
        let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(self.msg_send);
        f(enc, self.sel_endEncoding);
    }

    pub unsafe fn commit_and_wait(&self, cb: Id) -> Result<f64, String> {
        let commit: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(self.msg_send);
        let wait: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(self.msg_send);
        let status: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(self.msg_send);
        let error: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(self.msg_send);
        let t0: unsafe extern "C" fn(Id, Sel) -> f64 = std::mem::transmute(self.msg_send);
        let t1: unsafe extern "C" fn(Id, Sel) -> f64 = std::mem::transmute(self.msg_send);
        commit(cb, self.sel_commit);
        wait(cb, self.sel_waitUntilCompleted);
        if status(cb, self.sel_status) == CMD_STATUS_ERROR {
            return Err(format!("Metal command failed: {}", self.error_text(error(cb, self.sel_error))));
        }
        let start = t0(cb, self.sel_GPUStartTime);
        let end = t1(cb, self.sel_GPUEndTime);
        Ok(if end > start { end - start } else { 0.0 })
    }
}
