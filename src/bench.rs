//! `finch bench`: speed on a fixed, built-in set of proteins whose lengths look like Swiss-Prot's.
//!
//! The set: 60 lengths drawn (stratified) from a log-normal-like distribution with median 350 residues (5% under
//! 154, 5% over 797, none over 1,020), plus two long proteins (1,400 and 2,300 residues: 2 and 3 windows), shuffled;
//! residues uniform over the 20 amino acids. Everything comes from one seed through integer arithmetic only, so the
//! Linux and Windows programs run the same proteins. 62 proteins, 27,355 residues, 28,895 tokens with the windows: one CUDA
//! batch (32,768 tokens, 512 proteins), a few seconds per pass on a processor.
//!
//! Timing: one untimed pass (warm-up: kernels loaded, buffers grown, caches filled), then timed passes until at
//! least `seconds` have passed and at least 3 passes have run; when the warm-up alone took longer than `seconds`,
//! one timed pass. Start-up (weights file, device) is reported apart, by main.
use crate::{run, Backend, Device, Model};
use std::time::Instant;

const SEED: u64 = 0x5eed_f1c4;
const DRAWN: usize = 60;
const LONG: [usize; 2] = [1400, 2300];
/// Quantiles of the drawn lengths: (per mille, residues), interpolated linearly. A log-normal with median 350 and
/// sigma 0.5 (about Swiss-Prot's shape), cut at 1,020 so that only the two LONG proteins need several windows.
const QUANTILES: [(u64, u64); 11] =
    [(0, 50), (20, 125), (50, 154), (100, 184), (250, 249), (500, 350), (750, 491), (900, 666), (950, 797), (980, 978), (1000, 1020)];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33 // the high bits: 31 good ones
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// The lengths of the bench proteins, in the order they run.
pub fn lengths() -> Vec<usize> {
    let mut r = Lcg(SEED);
    // stratified: one length from each 1/DRAWN of the distribution (in millionths), so the set always has its shape
    let mut out: Vec<usize> = (0..DRAWN as u64).map(|i| {
        let p = (i * 1_000_000 + r.below(1_000_000)) / DRAWN as u64; // millionths
        let k = QUANTILES.iter().rposition(|&(q, _)| q * 1000 <= p).unwrap().min(QUANTILES.len() - 2);
        let ((p0, l0), (p1, l1)) = (QUANTILES[k], QUANTILES[k + 1]);
        (l0 + (l1 - l0) * (p - p0 * 1000) / ((p1 - p0) * 1000)) as usize
    }).collect();
    out.extend(LONG);
    for i in (1..out.len()).rev() {
        out.swap(i, r.below(i as u64 + 1) as usize); // Fisher-Yates
    }
    out
}

/// The bench proteins.
pub fn proteins() -> Vec<String> {
    let mut r = Lcg(SEED ^ 0xa11ce);
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    lengths().into_iter().map(|n| (0..n).map(|_| alphabet[r.below(20) as usize] as char).collect()).collect()
}

/// The bench's progress, for a bar: the fraction done (0..1, never going back), where the piece now running takes it
/// and in how long, and a line saying where it is.
pub struct Progress {
    pub fraction: f64, // done so far (0..1)
    pub next: f64,     // done when the piece now starting ends
    pub eta: f64,      // seconds that piece is expected to take (the bar moves towards `next` in that time)
    pub line: String,
}

/// Runs the bench: `progress` is told how far it is (after each piece of work, and on a processor after each layer);
/// returns the result as rows (label, value), the same on the command line and in the GUI. `startup`: seconds the
/// device took to open (shown apart; not in the speed).
///
/// A fixed amount of work, so the bar is simply the work done: with CUDA the whole set 10 times (with several cards 8
/// times per card, 3 times; a GPU after a warm-up
/// of once through: kernels loaded, buffers grown, clocks up); on a processor or through Vulkan (an integrated GPU),
/// where once through takes seconds to minutes, six proteins of lengths spread over the set's (every tenth by length),
/// in one batch (twice through Vulkan, after a warm-up of once). The time it takes follows the device.
pub(crate) fn bench(m: &Model, dev: &mut Device, budget: usize, startup: f64, progress: &mut dyn FnMut(Progress)) -> Result<Vec<(String, String)>, String> {
    // several cards: the set 8 times per card, so every card has several batches to work on
    let cards = dev.cards_alive();
    let set = proteins();
    let mean = set.iter().map(String::len).sum::<usize>() as f64 / set.len() as f64;
    let path = dev.path();
    let metal_simd = matches!(&dev.backend, Backend::Metal(g) if g.uses_simdgroup());
    let (piece, times): (Vec<String>, usize) = match path {
        "cuda" => (set.iter().cycle().take(set.len() * if cards > 1 { 8 * cards } else { 1 }).cloned().collect(), if cards > 1 { 3 } else { 10 }),
        "metal" if metal_simd => (set.clone(), 3),
        _ => {
            let mut order: Vec<&String> = set.iter().filter(|s| s.len() <= 1022).collect();
            order.sort_by_key(|s| s.len());
            (order.iter().skip(order.len() / 12).step_by(order.len() / 6).take(6).map(|s| (*s).clone()).collect(), if path == "vulkan" || path == "metal" { 2 } else { 1 })
        }
    };
    let size = piece.iter().map(String::len).sum::<usize>();
    let run_piece = |dev: &mut Device| -> Result<(), String> {
        run(m, dev, &piece, budget, false, &mut |_, _| {});
        if dev.path() != path {
            return Err(format!("bench: the {path} device failed during the bench (see above); no speed to report"));
        }
        Ok(())
    };
    // a GPU's warm-up, whose time gives the bar its pace (the page moves it between finch's lines)
    let gpu = path == "cuda" || path == "vulkan" || path == "metal";
    let mut each = 0.0; // seconds a piece takes (0: not known)
    if gpu {
        progress(Progress { fraction: 0.0, next: 0.0, eta: 0.0, line: "warming up".to_string() });
        let t = Instant::now();
        run_piece(dev)?;
        each = t.elapsed().as_secs_f64();
    }
    let start = Instant::now();
    let mut rates = Vec::new();
    for i in 0..times {
        let at = i as f64 / times as f64;
        let line = if i == 0 { "measuring".to_string() } else { format!("{} residues/s so far", thousands((i * size) as f64 / start.elapsed().as_secs_f64())) };
        progress(Progress { fraction: at, next: (i + 1) as f64 / times as f64, eta: each, line: line.clone() });
        let t = Instant::now();
        if gpu {
            run_piece(dev)?;
        } else {
            // on a processor a piece takes seconds: the bar follows its layers
            // SAFETY: the hook calls `progress` only during run_piece below, on this thread, and the guard removes it
            // (on a STOP's unwinding too) before `progress` is used again; `progress` outlives both
            let tell: *mut (dyn FnMut(Progress) + '_) = &mut *progress;
            let tell: *mut (dyn FnMut(Progress) + 'static) = unsafe { std::mem::transmute(tell) };
            struct Unhook;
            impl Drop for Unhook {
                fn drop(&mut self) {
                    crate::ops::ON_LAYER.with(|h| *h.borrow_mut() = None);
                }
            }
            let _unhook = Unhook;
            let (line, share) = (line.clone(), 1.0 / times as f64);
            crate::ops::ON_LAYER.with(|h| *h.borrow_mut() = Some(Box::new(move |layer: usize, layers: usize| {
                if layer > 0 {
                    let per = t.elapsed().as_secs_f64() / layer as f64; // seconds a layer takes
                    let f = |l: usize| at + share * l as f64 / layers as f64;
                    unsafe { (*tell)(Progress { fraction: f(layer), next: f(layer + 1), eta: per, line: line.clone() }) };
                }
            })));
            run_piece(dev)?;
        }
        rates.push(size as f64 / t.elapsed().as_secs_f64().max(1e-9));
    }
    progress(Progress { fraction: 1.0, next: 1.0, eta: 0.0, line: String::new() });
    let total = start.elapsed().as_secs_f64().max(1e-9);
    let cards = dev.cards_alive();
    let rps = (size * times) as f64 / total;
    let pps = rps / mean; // proteins of the set's mean length per second, for the time of 20,000
    let mut lengths = lengths();
    lengths.sort();
    let mid = (lengths[(lengths.len() - 1) / 2] + lengths[lengths.len() / 2]) / 2;
    rates.sort_by(f64::total_cmp);
    let mut rows = vec![
        ("speed".to_string(), if rates.len() >= 3 {
            format!("{} residues/s ({} to {})", thousands(rps), thousands(rates[0]), thousands(rates[rates.len() - 1]))
        } else {
            format!("{} residues/s", thousands(rps))
        }),
        ("start-up".to_string(), format!("{startup:.2} s (not in the speed)")),
        ("per protein".to_string(), format!("{} at the median length ({mid} residues)", duration(mid as f64 / rps))),
        ("20,000 proteins".to_string(), format!("about {}", duration(20_000.0 / pps + startup))),
        ("test set".to_string(), format!("{} built-in proteins of typical lengths; {} run in {total:.1} s", set.len(), piece.len() * times)),
    ];
    if cards > 1 {
        rows.push(("per card".to_string(), format!("{} residues/s on average, {cards} cards", thousands(rps / cards as f64))));
    }
    let arithmetic = match path {
        "cuda" => format!("CUDA tensor cores (16-bit), {cards} card{}", if cards == 1 { "" } else { "s" }),
        "metal" if metal_simd => "Metal simdgroup_matrix (16-bit input, 32-bit accumulate)".to_string(),
        "metal" => "Metal (32-bit floating point)".to_string(),
        "vulkan" => match &dev.backend {
            Backend::Vulkan { gpu, .. } => match gpu.tier() {
                crate::vk::Tier::CoopMat => "Vulkan cooperative matrix (16-bit input, 32-bit accumulate)".to_string(),
                crate::vk::Tier::F16 => "Vulkan tiled (16-bit input, 32-bit accumulate)".to_string(),
                crate::vk::Tier::Fp32 => "Vulkan (32-bit floating point)".to_string(),
            },
            _ => "Vulkan (32-bit floating point)".to_string(),
        },
        "cpu-int16" => "16-bit integer multiplies".to_string(),
        _ => "reference arithmetic".to_string(),
    };
    rows.push(("arithmetic".to_string(), arithmetic));
    rows.push(("finch".to_string(), env!("CARGO_PKG_VERSION").to_string()));
    Ok(rows)
}

/// 262144.7 -> "262,145".
fn thousands(x: f64) -> String {
    let neg = x < 0.0;
    let digits = format!("{:.0}", x.abs());
    let mut out = String::new();
    if neg && digits != "0" {
        out.push('-');
    }
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Seconds for people: 1.4 ms, 2.3 s, 28 s, 4.6 min, 2.1 h.
fn duration(s: f64) -> String {
    if s < 1.0 {
        format!("{:.1} ms", s * 1e3)
    } else if s < 10.0 {
        format!("{s:.1} s")
    } else if s < 90.0 {
        format!("{s:.0} s")
    } else if s < 5400.0 {
        format!("{:.1} min", s / 60.0)
    } else {
        format!("{:.1} h", s / 3600.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_set() {
        let l = lengths();
        let mut sorted = l.clone();
        sorted.sort();
        let tokens: usize = l.iter().map(|&n| crate::seq::windows(n, 1022).iter().map(|w| w.1 + 2).sum::<usize>()).sum();
        let total: usize = l.iter().sum();
        let mid = (sorted[(l.len() - 1) / 2] + sorted[l.len() / 2]) / 2;
        let typical = l.iter().filter(|&&n| (100..=600).contains(&n)).count();
        eprintln!("bench set: {} proteins, {total} residues, {tokens} tokens, median {mid}, {typical} of 100-600, lengths {l:?}", l.len());
        assert!(l.len() <= crate::cuda::BATCH_PROTEINS && tokens <= 32768, "one CUDA batch");
        assert!(l.iter().filter(|&&n| n > 1022).count() >= 2);
        assert!((300..=400).contains(&mid));
        assert!(typical * 4 >= l.len() * 3);
        assert_eq!(total, 27355); // the set must not change unnoticed: speeds are compared across versions
        let p = proteins();
        assert_eq!(p.iter().map(String::len).collect::<Vec<_>>(), l);
        assert!(p == proteins());
    }

    #[test]
    fn formats_for_people() {
        assert_eq!((thousands(262144.7), thousands(999.0), thousands(1000.0), thousands(7.0)), ("262,145".into(), "999".into(), "1,000".into(), "7".into()));
        assert_eq!([duration(0.00138), duration(2.34), duration(28.4), duration(276.0), duration(7600.0)],
                   ["1.4 ms", "2.3 s", "28 s", "4.6 min", "2.1 h"].map(String::from));
    }
}
