//! The Vulkan shaders as SPIR-V in OUT_DIR (embed with `include_bytes!(concat!(env!("OUT_DIR"), "/NAME.spv"))`):
//! every shaders/*.comp compiled with `glslc` (on PATH or in $GLSLC) when there is one, else the compiled copies
//! checked in under shaders/spv/ (so building finch needs no Vulkan SDK; the Python wheels are built that way).
//! When glslc is there and a checked-in copy differs from what it makes, the copy is refreshed and a warning says
//! so (commit it).
use std::{env, fs, path::Path, process::Command};

fn main() {
    let out = env::var("OUT_DIR").unwrap();
    let glslc = env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let have_glslc = Command::new(&glslc).arg("--version").output().is_ok_and(|o| o.status.success());
    let mut shaders: Vec<_> = fs::read_dir("shaders").unwrap().map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "comp")).collect();
    shaders.sort();
    for path in shaders {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let spv = Path::new(&out).join(&stem).with_extension("spv");
        let kept = Path::new("shaders/spv").join(&stem).with_extension("spv");
        if !have_glslc {
            fs::copy(&kept, &spv).unwrap_or_else(|e| panic!("no glslc (source tools/env.sh or set GLSLC) and no {}: {e}", kept.display()));
            continue;
        }
        let status = Command::new(&glslc).args(["--target-env=vulkan1.1", "-O", "-o"]).arg(&spv).arg(&path).status()
            .unwrap_or_else(|e| panic!("cannot run {glslc}: {e}"));
        assert!(status.success(), "glslc failed on {}", path.display());
        let made = fs::read(&spv).unwrap();
        if fs::read(&kept).ok().as_deref() != Some(&made[..]) {
            if env::var_os("FINCH_UPDATE_SPV").is_some() {
                fs::create_dir_all("shaders/spv").unwrap();
                fs::write(&kept, &made).unwrap();
                println!("cargo:warning={} refreshed from {}: commit it", kept.display(), path.display());
            } else {
                println!("cargo:warning={} differs from {} (run with FINCH_UPDATE_SPV=1 to refresh checked-in SPIR-V)", kept.display(), path.display());
            }
        }
    }
}
