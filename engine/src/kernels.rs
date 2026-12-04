// DRAFT - research code, results unreviewed.
//! Dot products, the only arithmetic kernel. Weights are row-major (out, in), so every output element is a dot
//! product of two contiguous rows.
//!
//! The AVX2 kernels keep two 8-lane accumulators and add them in a fixed order, and `dot4_avx2` repeats exactly the
//! steps of `dot_avx2` for each of its four rows. A token therefore gets bit-identical results whether it is decoded
//! alone or inside a prefill batch.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

pub fn simd_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
}

/// # Safety
/// The CPU must support AVX2 and FMA, and `a.len() == b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (n, pa, pb) = (a.len(), a.as_ptr(), b.as_ptr());
    let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0;
    unsafe {
        while i + 16 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), s1);
            i += 16;
        }
        if i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            i += 8;
        }
    }
    let mut s = hsum(_mm256_add_ps(s0, s1));
    for j in i..n {
        s += a[j] * b[j];
    }
    s
}

/// One weight row against four activation rows: the row is loaded once instead of four times.
///
/// # Safety
/// The CPU must support AVX2 and FMA, and every row of `x` must have the length of `w`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot4_avx2(w: &[f32], x: [&[f32]; 4]) -> [f32; 4] {
    let (n, pw) = (w.len(), w.as_ptr());
    let px = x.map(|r| {
        debug_assert_eq!(r.len(), n);
        r.as_ptr()
    });
    let mut s0 = [_mm256_setzero_ps(); 4];
    let mut s1 = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    unsafe {
        while i + 16 <= n {
            let (w0, w1) = (_mm256_loadu_ps(pw.add(i)), _mm256_loadu_ps(pw.add(i + 8)));
            for j in 0..4 {
                s0[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(px[j].add(i)), s0[j]);
                s1[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(px[j].add(i + 8)), s1[j]);
            }
            i += 16;
        }
        if i + 8 <= n {
            let w0 = _mm256_loadu_ps(pw.add(i));
            for j in 0..4 {
                s0[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(px[j].add(i)), s0[j]);
            }
            i += 8;
        }
    }
    let mut out = [0.0; 4];
    for j in 0..4 {
        let mut s = hsum(_mm256_add_ps(s0[j], s1[j]));
        for k in i..n {
            s += w[k] * x[j][k];
        }
        out[j] = s;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as f32 / u32::MAX as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn avx2_matches_float64_and_dot4_matches_dot_bitwise() {
        if !simd_available() {
            return;
        }
        for n in [1, 7, 8, 15, 16, 17, 64, 100, 960] {
            let w = data(n, 1);
            let x: Vec<Vec<f32>> = (0..4).map(|j| data(n, j + 2)).collect();
            let rows = [&x[0][..], &x[1][..], &x[2][..], &x[3][..]];
            let four = unsafe { dot4_avx2(&w, rows) };
            for j in 0..4 {
                let exact: f64 = w.iter().zip(&x[j]).map(|(a, b)| *a as f64 * *b as f64).sum();
                let one = unsafe { dot_avx2(&w, &x[j]) };
                assert_eq!(one.to_bits(), four[j].to_bits(), "n={n}");
                assert!((one as f64 - exact).abs() < 1e-5 * (n as f64).sqrt(), "n={n}");
                assert!((dot_scalar(&w, &x[j]) as f64 - exact).abs() < 1e-5 * (n as f64).sqrt());
            }
        }
    }
}
