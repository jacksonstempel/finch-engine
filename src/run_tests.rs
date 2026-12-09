//! Tests of `run` on the tiny model (testdata/tiny): a protein's scores, bit for bit, do not depend on its
//! neighbours, its place in the input, the batch limit, the number of threads, or on being run alone (CPU, both
//! multiplies). tools/independence.py checks the same on the real models and on CUDA.
use crate::*;

fn tiny() -> Model {
    Model::load(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/tiny/finch-tiny.safetensors"))).unwrap()
}

/// Raw scores of each protein, as bits.
fn scores(m: &Model, dev: &mut Device, seqs: &[String], budget: usize) -> Vec<Vec<u32>> {
    let mut out = vec![Vec::new(); seqs.len()];
    run(m, dev, seqs, budget, false, &mut |p, s| {
        assert!(out[p].is_empty(), "protein {p} emitted twice");
        out[p] = s.raw.iter().map(|x| x.to_bits()).collect();
    });
    assert!(out.iter().all(|s| s.len() == m.terms.len()), "a protein without scores");
    out
}

fn cpu_device(threads: usize, isa: cpu::Isa) -> Device {
    Device::cpu(threads, isa)
}

/// The weights' own formatter writes what `{:.4}` writes: ties, the ends of its range, and a few million values.
#[test]
fn four_decimals_is_the_formatter() {
    let same = |v: f32| {
        let mut t = String::new();
        four_decimals(&mut t, v);
        assert_eq!(t, format!("{v:.4}"), "{v:e} ({:#x})", v.to_bits());
    };
    for v in [0.0, -0.0, 1.0, 0.03125, 0.09375, 0.15625, 0.00005, 0.00015, 0.99995, 0.999949, 9.99995, 1038.4, 2412.6, 7096.0, 16777216.0, 9.9999e8, 1e9, 3e9, 1e20,
              f32::MAX, f32::MIN_POSITIVE, 1e-45, 4.9999e-5, 5.0001e-5, -1.5, -0.00004] {
        same(v);
    }
    for k in 0..20000u32 {
        same((2 * k + 1) as f32 / 32.0);                   // ties in the fourth decimal: n/32 = x.xxxx5 exactly
        same((2 * k + 1) as f32 / 32.0 * (1.0 + f32::EPSILON)); // and their neighbours
        same((2 * k + 1) as f32 / 32.0 * (1.0 - f32::EPSILON));
        same(k as f32 / 20000.0);
    }
    let mut x = 0x2545F491u32;
    for _ in 0..3_000_000 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        // every sign and size (finite ones), and the weights' range more densely
        let v = f32::from_bits(x);
        if v.is_finite() {
            same(v);
        }
        same((x >> 8) as f32 / 16777216.0 * 40.0);
    }
}

#[test]
fn scores_do_not_depend_on_neighbours_order_batches_or_threads() {
    let m = tiny();
    // lengths from 1 to several windows (1022 and 1023 on both sides of the first split), deterministic residues
    let lengths = [1usize, 2, 5, 50, 400, 1021, 1022, 1023, 1500, 1789, 2045, 3000, 7, 333];
    let seqs: Vec<String> = lengths.iter().enumerate()
        .map(|(i, &n)| (0..n).map(|j| b"ACDEFGHIKLMNPQRSTVWYXBZUO"[(i * 7 + j * 13 + j * j / 3) % 25] as char).collect())
        .collect();
    let isa = cpu::Isa::select("auto").unwrap();
    {
        let base = scores(&m, &mut cpu_device(4, isa), &seqs, 4096);
        for budget in [1, 1025, 2000, 3000, 8192, 1 << 20] {
            assert!(scores(&m, &mut cpu_device(4, isa), &seqs, budget) == base, "batch limit {budget} changes scores");
        }
        for threads in [1, 3, 16] {
            assert!(scores(&m, &mut cpu_device(threads, isa), &seqs, 4096) == base, "{threads} threads change scores");
        }
        let mut reversed: Vec<String> = seqs.clone();
        reversed.reverse();
        let mut got = scores(&m, &mut cpu_device(4, isa), &reversed, 4096);
        got.reverse();
        assert!(got == base, "the order of the proteins changes scores");
        for (i, s) in seqs.iter().enumerate() {
            let alone = scores(&m, &mut cpu_device(2, isa), std::slice::from_ref(s), 4096);
            assert!(alone[0] == base[i], "protein {i} ({} residues) alone scores differently", s.len());
        }
        let twice: Vec<String> = seqs.iter().chain(&seqs).cloned().collect();
        let got = scores(&m, &mut cpu_device(4, isa), &twice, 3000);
        assert!(got[..seqs.len()] == base[..] && got[seqs.len()..] == base[..], "a repeated protein scores differently");

        // Chunked longest-first bucketing still emits in exact original input order and computes valid focus + progress.
        let mut emitted_order = Vec::new();
        let mut progress_seen = vec![false; seqs.len()];
        let mut dev = cpu_device(2, isa);
        run_opts(&m, &mut dev, &seqs, 2000, true, Some(&mut |orig_i, _| {
            progress_seen[orig_i] = true;
        }), &mut |p, s| {
            emitted_order.push(p);
            assert_eq!(s.raw.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), base[p]);
            assert_eq!(s.focus.len(), lengths[p], "focus length mismatch for protein {p}");
            let mean: f32 = s.focus.iter().sum::<f32>() / lengths[p] as f32;
            assert!((mean - 1.0).abs() < 1e-4, "protein {p} mean focus {mean}");
        });
        assert_eq!(emitted_order, (0..seqs.len()).collect::<Vec<_>>());
        assert!(progress_seen.iter().all(|&x| x));
    }
}

/// On an NVIDIA card (passes without one): the pipelined path, which starts a batch before the scores of the one
/// before are read, gives the scores of the path that runs one batch at a time, bit for bit, also when each batch
/// holds more proteins than the one before (the card's buffers then grow while scores wait to be read). With focus
/// asked for, the scores stay the same, both paths give the same focus, and it is the CPU's to FP16 accuracy.
#[test]
fn cuda_pipelined_scores_are_those_of_one_batch_at_a_time() {
    let m = tiny();
    let Ok(g) = cuda::Gpu::open(&m, None) else { return };
    let mut dev = Device { name: g.name.clone(), backend: Backend::Cuda(g), threads: 1, isa: cpu::Isa::Scalar, fallback_cpu: None };
    // longest first, as run_opts orders a chunk; with 2000 tokens to a batch: batches of 40, 80 and 200 proteins
    // (a card's buffers hold 64 proteins when it is opened, so they grow twice, each time with a batch pending)
    let lengths: Vec<usize> = [(48usize, 40usize), (23, 80), (8, 200)].iter().flat_map(|&(n, count)| vec![n; count]).collect();
    let seqs: Vec<String> = lengths.iter().enumerate()
        .map(|(i, &n)| (0..n).map(|j| b"ACDEFGHIKLMNPQRSTVWY"[(i * 7 + j * 13) % 20] as char).collect())
        .collect();
    let run_on = |dev: &mut Device, pipelined: bool, focus: bool| -> (Vec<Vec<u32>>, Vec<Vec<f32>>) {
        let (mut out, mut foc) = (vec![Vec::new(); seqs.len()], vec![Vec::new(); seqs.len()]);
        let done = {
            let mut emit = |p: usize, s: Scores| {
                out[p] = s.raw.iter().map(|x| x.to_bits()).collect();
                foc[p] = s.focus;
            };
            run_full_gpu(&m, dev, &seqs, 2000, focus, pipelined, &mut emit)
        };
        assert_eq!(done, seqs.len(), "the card failed during the test");
        (out, foc)
    };
    let (pipelined, _) = run_on(&mut dev, true, false); // first, on a card whose buffers have not grown yet
    let (one_at_a_time, _) = run_on(&mut dev, false, false);
    for (p, (a, b)) in pipelined.iter().zip(&one_at_a_time).enumerate() {
        assert!(a == b, "protein {p} ({} residues): the pipelined path scores it differently", lengths[p]);
    }
    let (scores_focus, focus_pipelined) = run_on(&mut dev, true, true);
    let (_, focus_one) = run_on(&mut dev, false, true);
    assert!(scores_focus == pipelined, "asking for focus changes the scores");
    let mut cpu = cpu_device(2, cpu::Isa::select("auto").unwrap());
    for p in 0..seqs.len() {
        assert_eq!(focus_pipelined[p], focus_one[p], "protein {p}: the pipelined path's focus differs");
        assert_eq!(focus_pipelined[p].len(), lengths[p], "protein {p}: focus length");
        let mut on_cpu = Vec::new();
        run_opts(&m, &mut cpu, std::slice::from_ref(&seqs[p]), 4096, true, None, &mut |_, s| on_cpu = s.focus);
        let worst = on_cpu.iter().zip(&focus_pipelined[p]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 0.05, "protein {p}: GPU focus differs from the CPU's by {worst}");
    }
}

/// On an NVIDIA card (passes without one): the several-cards path (gpus.rs, here two workers on card 0) gives the
/// one-card path's scores and focus, bit for bit.
#[test]
fn cuda_several_cards_focus_is_that_of_one_card() {
    let m = Arc::new(tiny());
    let Ok(g) = cuda::Gpu::open_index(&m, 0) else { return };
    let mut one = Device { name: g.name.clone(), backend: Backend::Cuda(g), threads: 1, isa: cpu::Isa::Scalar, fallback_cpu: None };
    let lengths: Vec<usize> = (0..300).map(|i| 5 + (i * 37) % 90).collect();
    let seqs: Vec<String> = lengths.iter().enumerate()
        .map(|(i, &n)| (0..n).map(|j| b"ACDEFGHIKLMNPQRSTVWY"[(i * 11 + j * 7) % 20] as char).collect())
        .collect();
    let mut want = vec![(Vec::new(), Vec::new()); seqs.len()];
    assert_eq!(run_full_gpu(&m, &mut one, &seqs, 2000, true, true, &mut |p, s| want[p] = (s.raw, s.focus)), seqs.len());
    let g = gpus::Gpus::open(&m, &[0, 0]).unwrap();
    let mut two = Device { name: g.name.clone(), backend: Backend::CudaMulti(g), threads: 1, isa: cpu::Isa::Scalar, fallback_cpu: None };
    let mut got = vec![(Vec::new(), Vec::new()); seqs.len()];
    assert_eq!(run_gpus(&m, &mut two, &seqs, 2000, true, &mut |p, s| got[p] = (s.raw, s.focus)), seqs.len());
    for p in 0..seqs.len() {
        assert!(got[p].1.len() == lengths[p] && got[p] == want[p], "protein {p}: the several-cards path differs");
    }
}
