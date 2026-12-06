//! The integer hot loop: C += A . B with A the 16-bit integer inputs of a linear layer and B a panel of its int8
//! weights widened to 16 bits, both in pairs: one 32-bit lane holds two neighbouring terms (lo = term 2p, hi = term
//! 2p + 1), so one `vpmaddwd` (or `vpdpwssd` with VNNI) makes 2 products per lane and sums them.
//!
//! Overflow (any input, any bit pattern): |a| <= 2^15 (an i16) and |w| <= 2^7 (an i8 widened), so a product is at
//! most 2^22 in magnitude and a lane's pair at most 2^23 (vpmaddwd overflows only for two -2^15 x -2^15 products, and
//! no weight is -2^15). One call sums at most KC / 2 = 128 pairs: |sum| <= 2^7 * 2^23 = 2^30 < 2^31. The s32 sums
//! start from zero at every call and are then converted to f32 and added to C, so nothing longer is ever summed in
//! 32-bit integers, whatever the number of inputs.
//!
//! Each block's integer sum is exact, its conversion to f32 rounds once (to nearest even), and the blocks are added
//! to C in order of their first term: the layer's result does not depend on the instruction set, the threads or the
//! batch (the whole model's still depends on the instruction set a little, through the FP32 operations around the
//! layers: attention, layer norm, the FMA in the scale and bias; and rounding to 16 bits amplifies such differences,
//! so int16 scores differ between instruction sets by up to about 1e-4).
use super::gemm::KC;

/// Pairs of terms per call at most.
pub const PAIRS: usize = KC / 2;

/// The integer micro-kernel of one instruction set: (MR rows of A as pairs, `pairs` x nr lanes of B, C, C's row
/// stride, pairs). Adds the MR x nr block of A . B to C (f32).
pub type IMicro<const MR: usize> = unsafe fn(&[[u32; PAIRS]; MR], &[u32], &mut [f32], usize, usize);

/// Plain Rust (the baseline build, and the reference for the others): exactly what the vector versions compute.
#[inline(never)]
pub unsafe fn imicro_scalar(a: &[[u32; PAIRS]; 6], b: &[u32], c: &mut [f32], stride: usize, pairs: usize) {
    const NR: usize = 8; // the baseline's nr (2 x 4 lanes of SSE2)
    let mut acc = [[0i32; NR]; 6];
    for (p, b) in b.chunks_exact(NR).enumerate().take(pairs) {
        for i in 0..6 {
            let x = a[i][p];
            let (x0, x1) = (x as u16 as i16 as i32, (x >> 16) as u16 as i16 as i32);
            for l in 0..NR {
                let (w0, w1) = (b[l] as u16 as i16 as i32, (b[l] >> 16) as u16 as i16 as i32);
                acc[i][l] = acc[i][l].wrapping_add(x0 * w0 + x1 * w1);
            }
        }
    }
    for i in 0..6 {
        for l in 0..NR {
            c[i * stride + l] += acc[i][l] as f32;
        }
    }
}

/// The vector micro-kernels: MR rows x 2 registers of lanes (nr = 2V outputs), in registers for the whole call.
/// $dot(acc, a, b) is acc + the pairwise products of a and b; the rest are the instruction set's loads and stores.
#[cfg(target_arch = "x86_64")]
macro_rules! imicro {
    ($name:ident, $features:literal, MR = $mr:literal, V = $v:literal, $zero:ident, $load:ident, $set1:ident,
     $dot:expr, $cvt:ident, $loadps:ident, $addps:ident, $storeps:ident) => {
        #[target_feature(enable = $features)]
        #[inline(never)]
        pub unsafe fn $name(a: &[[u32; PAIRS]; $mr], b: &[u32], c: &mut [f32], stride: usize, pairs: usize) {
            use std::arch::x86_64::*;
            let b_need = pairs.checked_mul(2 * $v).expect("imicro b size overflow");
            let c_need = ($mr - 1usize).checked_mul(stride).and_then(|x| x.checked_add(2 * $v)).expect("imicro c size overflow");
            assert!(pairs <= PAIRS && b.len() >= b_need && c.len() >= c_need);
            let mut acc = [[$zero(); 2]; $mr];
            let bp = b.as_ptr();
            for p in 0..pairs {
                let b0 = $load(bp.add(p * 2 * $v) as *const _);
                let b1 = $load(bp.add(p * 2 * $v + $v) as *const _);
                for i in 0..$mr {
                    let x = $set1(*a.get_unchecked(i).get_unchecked(p) as i32);
                    acc[i][0] = $dot(acc[i][0], x, b0);
                    acc[i][1] = $dot(acc[i][1], x, b1);
                }
            }
            let cp = c.as_mut_ptr();
            for i in 0..$mr {
                for h in 0..2 {
                    let at = cp.add(i * stride + h * $v);
                    $storeps(at, $addps($loadps(at), $cvt(acc[i][h])));
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
imicro!(imicro_avx2, "avx2,fma", MR = 6, V = 8, _mm256_setzero_si256, _mm256_loadu_si256, _mm256_set1_epi32,
        |acc, x, b| _mm256_add_epi32(acc, _mm256_madd_epi16(x, b)), _mm256_cvtepi32_ps, _mm256_loadu_ps, _mm256_add_ps,
        _mm256_storeu_ps);
#[cfg(target_arch = "x86_64")]
imicro!(imicro_avx2vnni, "avx2,fma,avxvnni", MR = 6, V = 8, _mm256_setzero_si256, _mm256_loadu_si256,
        _mm256_set1_epi32, |acc, x, b| _mm256_dpwssd_avx_epi32(acc, x, b), _mm256_cvtepi32_ps, _mm256_loadu_ps,
        _mm256_add_ps, _mm256_storeu_ps);
#[cfg(target_arch = "x86_64")]
imicro!(imicro_avx512, "avx512f,avx512bw,avx512vl", MR = 12, V = 16, _mm512_setzero_si512, _mm512_loadu_si512,
        _mm512_set1_epi32, |acc, x, b| _mm512_add_epi32(acc, _mm512_madd_epi16(x, b)), _mm512_cvtepi32_ps,
        _mm512_loadu_ps, _mm512_add_ps, _mm512_storeu_ps);
#[cfg(target_arch = "x86_64")]
imicro!(imicro_avx512vnni, "avx512f,avx512bw,avx512vl,avx512vnni", MR = 12, V = 16, _mm512_setzero_si512,
        _mm512_loadu_si512, _mm512_set1_epi32, |acc, x, b| _mm512_dpwssd_epi32(acc, x, b), _mm512_cvtepi32_ps,
        _mm512_loadu_ps, _mm512_add_ps, _mm512_storeu_ps);

/// c[r][j] += sum_{p < pairs} A[r][p] . B[p][j] (pairs of terms) for r < rows and j < slices * nr.
/// `a`: rows of pairs, `a_stride` pairs apart. `panel`: `slices` blocks of nr lanes, each `pairs` rows of nr.
/// `c` has `rows` rounded up to a multiple of MR rows of slices * nr values (the extra rows are scratch).
/// # Safety
/// The caller must ensure the current CPU supports the target features required by `micro`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn imul_panel<const MR: usize>(
    micro: IMicro<MR>, nr: usize, a: &[u32], a_stride: usize, rows: usize, pairs: usize, panel: &[u32], slices: usize, c: &mut [f32],
) {
    let width = slices * nr;
    let mut rows_of_a = [[0u32; PAIRS]; MR];
    for r0 in (0..rows).step_by(MR) {
        for (i, row) in rows_of_a.iter_mut().enumerate() {
            match r0 + i < rows {
                true => row[..pairs].copy_from_slice(&a[(r0 + i) * a_stride..(r0 + i) * a_stride + pairs]),
                false => row[..pairs].fill(0),
            }
        }
        for (s, b) in panel[..slices * pairs * nr].chunks_exact(pairs * nr).enumerate() {
            // SAFETY: the caller runs on a CPU that has the kernel's instruction set.
            unsafe { micro(&rows_of_a, b, &mut c[r0 * width + s * nr..], width, pairs) };
        }
    }
}
