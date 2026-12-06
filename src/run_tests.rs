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
    run(m, dev, seqs, budget, None, &mut |p, s| {
        assert!(out[p].is_empty(), "protein {p} emitted twice");
        out[p] = s.raw.iter().map(|x| x.to_bits()).collect();
    });
    assert!(out.iter().all(|s| s.len() == m.terms.len()), "a protein without scores");
    out
}

fn cpu_device(threads: usize, isa: cpu::Isa) -> Device {
    Device { name: "test".into(), int16: true, kernels: fast::kernels(threads, isa).1, metal: None, gpu: None, cuda: None, gpus: None }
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
    }
}
