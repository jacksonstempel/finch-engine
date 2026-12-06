//! The hot loop of the CPU engine: C += A . B, where B arrives as a "panel" that the caller has packed for the
//! micro-kernel (for a linear layer: int8 weights turned into f32 on the fly; for attention: keys or values).
//!
//! Plain Rust, no intrinsics: the micro-kernel is written over fixed-size arrays, and the compiler turns each
//! `[f32; V]` into one vector register when the function is compiled for an instruction set (`micro_*` below:
//! V = 16, MR = 12 for AVX-512; V = 8, MR = 6 for AVX2; V = 4, MR = 6 for the baseline). Each element of C is the
//! plain left-to-right sum over k, so results do not depend on blocking, batching or the number of threads.

/// Terms of the dot products taken per pass: the micro-kernel's MR x KC slice of A stays in the L1 cache, while
/// the panel of B (KC x the item's columns) streams through it from the L2 cache.
pub const KC: usize = 256;

#[inline(always)]
pub fn fma<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// c[i][0 .. 2V] += sum_p a[i][p] * b[p][0 .. 2V] for the MR rows i (rows of c are `stride` apart).
/// The 2 MR accumulators live in registers; per p: 2 loads of b, MR broadcasts of a, 2 MR multiply-adds.
#[inline(always)]
fn micro<const V: usize, const MR: usize, const FMA: bool>(a: &[[f32; KC]; MR], b: &[f32], c: &mut [f32], stride: usize) {
    let mut acc = [[[0f32; V]; 2]; MR];
    for i in 0..MR {
        for h in 0..2 {
            acc[i][h].copy_from_slice(&c[i * stride + h * V..i * stride + h * V + V]);
        }
    }
    for (p, b) in b.chunks_exact(2 * V).enumerate().take(KC) {
        let b0: &[f32; V] = b[..V].try_into().unwrap();
        let b1: &[f32; V] = b[V..].try_into().unwrap();
        for i in 0..MR {
            let x = a[i][p];
            for l in 0..V {
                acc[i][0][l] = fma::<FMA>(x, b0[l], acc[i][0][l]);
            }
            for l in 0..V {
                acc[i][1][l] = fma::<FMA>(x, b1[l], acc[i][1][l]);
            }
        }
    }
    for i in 0..MR {
        for h in 0..2 {
            c[i * stride + h * V..i * stride + h * V + V].copy_from_slice(&acc[i][h]);
        }
    }
}

/// The micro-kernel of one instruction set: (MR rows of A, kc x 2V of B, C, C's row stride).
pub type Micro<const MR: usize> = unsafe fn(&[[f32; KC]; MR], &[f32], &mut [f32], usize);

// Each is a function of its own (never inlined): the compiler then optimizes the kernel alone, which is what keeps
// its sums in registers, and a profiler shows it by name.
macro_rules! instantiate {
    ($name:ident: V = $v:literal, MR = $mr:literal, FMA = $fma:literal $(, $features:literal)?) => {
        $(#[target_feature(enable = $features)])?
        #[inline(never)]
        pub unsafe fn $name(a: &[[f32; KC]; $mr], b: &[f32], c: &mut [f32], stride: usize) {
            micro::<$v, $mr, $fma>(a, b, c, stride)
        }
    };
}
instantiate!(micro_scalar: V = 4, MR = 6, FMA = false);
#[cfg(target_arch = "aarch64")]
instantiate!(micro_neon: V = 4, MR = 8, FMA = true, "neon");
#[cfg(target_arch = "x86_64")]
instantiate!(micro_avx2: V = 8, MR = 6, FMA = true, "avx2,fma");
#[cfg(target_arch = "x86_64")]
instantiate!(micro_avx512: V = 16, MR = 12, FMA = true, "avx512f,avx512bw,avx512vl");

/// c[r][j] += sum_{p < kc} a[r * a_stride + p] * B[p][j] for r < rows and j < slices * nr; nr = 2V of `micro`.
/// `panel` holds B as `slices` blocks of nr columns, each block kc rows of nr values (kc <= KC).
/// `c` has `rows` rounded up to a multiple of MR rows of slices * nr values (the extra rows are scratch).
/// # Safety
/// The caller must ensure the current CPU supports the target features required by `micro`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn mul_panel<const MR: usize>(
    micro: Micro<MR>, nr: usize, a: &[f32], a_stride: usize, rows: usize, kc: usize, panel: &[f32], slices: usize, c: &mut [f32],
) {
    let width = slices * nr;
    let mut rows_of_a = [[0f32; KC]; MR]; // this block's rows of A, copied next to each other
    for r0 in (0..rows).step_by(MR) {
        for (i, row) in rows_of_a.iter_mut().enumerate() {
            match r0 + i < rows {
                true => row[..kc].copy_from_slice(&a[(r0 + i) * a_stride..(r0 + i) * a_stride + kc]),
                false => row[..kc].fill(0.0),
            }
        }
        for (s, b) in panel[..slices * kc * nr].chunks_exact(kc * nr).enumerate() {
            // SAFETY: the caller runs on a CPU that has the kernel's instruction set.
            unsafe { micro(&rows_of_a, b, &mut c[r0 * width + s * nr..], width) };
        }
    }
}
