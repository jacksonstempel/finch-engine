//! Vulkan check, for a computer finch has not seen: lists the Vulkan devices and, on each, compares every shader of
//! the GPU backend with the reference arithmetic on small random models (src/vk/check.rs).
//!
//!     vkcheck [DEVICE] [bench]      DEVICE: an index or a part of a name; bench: also the speed of the linear shader
//!
//! Exit code 1 if a device gives wrong results or there is no device.
#![allow(dead_code)]
#[path = "../dl.rs"]
mod dl;
#[path = "../download.rs"]
mod download;
#[path = "../json.rs"]
mod json;
#[path = "../mapped.rs"]
mod mapped;
#[path = "../math.rs"]
mod math;
#[path = "../ops.rs"]
mod ops;
#[path = "../vk.rs"]
mod vk;
#[path = "../weights.rs"]
mod weights;

fn fail(msg: &str) -> ! {
    eprintln!("vkcheck: {msg}");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bench = args.iter().any(|a| a == "bench");
    let pick = args.iter().find(|a| *a != "bench").map(|a| a.to_lowercase());
    let devices = vk::devices();
    if devices.is_empty() {
        println!("no Vulkan devices (no Vulkan library, or no driver)");
        std::process::exit(1);
    }
    let mut good = true;
    for (i, name) in devices.iter().enumerate() {
        if pick.as_ref().map_or(false, |p| p.parse().map_or(!name.to_lowercase().contains(p), |n: usize| n != i)) {
            continue;
        }
        println!("device {name}\n  {}", vk::check::limits(i));
        good &= vk::check::check(&i.to_string());
        if bench {
            if let Err(e) = vk::check::bench_linear(&i.to_string(), &[402, 8192]) {
                println!("  bench: {e}");
            }
        }
    }
    println!("{}", if good { "all devices agree with the reference" } else { "FAILED" });
    std::process::exit(if good { 0 } else { 1 });
}

#[cfg(test)]
mod tests {
    /// Every Vulkan device here against the reference (nothing to check on a computer without Vulkan).
    #[test]
    fn gpu_operations_match_the_reference() {
        for (i, name) in super::vk::devices().iter().enumerate() {
            println!("device {name}");
            assert!(super::vk::check::check(&i.to_string()), "{name} disagrees with the reference");
        }
    }
}
