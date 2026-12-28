//! AVX2-accelerated 256-point Ooura `fft4g` real DFT (0-ULP bit-exact with scalar).
//!
//! Used by `sonora-ns` (`Fft4g::new(256)`), which accounts for over a third of
//! single-channel noise suppression runtime. All twiddle tables are derived
//! directly from `Fft4g`'s own `w[0..128]` array at construction time so the
//! AVX2 path matches the scalar path bit-for-bit across all libm implementations
//! and for both `FMA = false` (plain IEEE-754) and `FMA = true` (`mul_add`).

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[repr(align(32))]
#[derive(Debug, Clone)]
struct Aligned32<const N: usize>([f32; N]);

const SWAP_SIGN_8: Aligned32<8> = Aligned32([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]);
const CONJ_SIGN_8: Aligned32<8> = Aligned32([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]);

/// Precomputed SIMD twiddle tables for one rounding mode (`FMA = false` or `true`).
#[derive(Debug, Clone)]
struct ModeTables {
    perm_wk1r: Aligned32<64>,
    perm_wk1i: Aligned32<64>,
    perm_wk2r: Aligned32<64>,
    perm_wk2i: Aligned32<64>,
    perm_wk3r: Aligned32<64>,
    perm_wk3i: Aligned32<64>,
    /// Stage 2 (`l = 8`) blocks 2..8: `[wk1r, wk1i, wk2r, wk2i, wk3r, wk3i]`.
    cftmdl_l8: [[f32; 6]; 6],
}

/// Precomputed AVX2 twiddle tables derived from `Fft4g`'s `w[0..128]` for `n = 256`.
#[derive(Debug, Clone)]
pub(crate) struct Fft4g256Avx2Tables {
    wk1r_c: f32,
    plain: ModeTables,
    fma: ModeTables,
    rft_wkr: Aligned32<120>,
    rft_wki: Aligned32<120>,
    rft_tail_wkr: [f32; 3],
    rft_tail_wki: [f32; 3],
}

#[inline]
fn bitrev5(x: usize) -> usize {
    let mut r = 0;
    for i in 0..5 {
        r = (r << 1) | ((x >> i) & 1);
    }
    r
}

fn build_mode_tables<const FMA: bool>(w: &[f32]) -> ModeTables {
    let mut g_wk1r = [0.0f32; 32];
    let mut g_wk1i = [0.0f32; 32];
    let mut g_wk2r = [0.0f32; 32];
    let mut g_wk2i = [0.0f32; 32];
    let mut g_wk3r = [0.0f32; 32];
    let mut g_wk3i = [0.0f32; 32];

    g_wk1r[0] = 1.0;
    g_wk2r[0] = 1.0;
    g_wk3r[0] = 1.0;
    g_wk1r[1] = 1.0;
    g_wk2r[1] = 1.0;
    g_wk3r[1] = 1.0;

    let mut k1 = 0_usize;
    for pair in 0..15_usize {
        k1 += 2;
        let k2 = 2 * k1;
        let wk2r = w[k1];
        let wk2i = w[k1 + 1];

        // Even group g = 2 + 2 * pair.
        let ge = 2 + 2 * pair;
        let wk1r = w[k2];
        let wk1i = w[k2 + 1];
        let (wk3r, wk3i) = if FMA {
            (
                (-2.0 * wk2i).mul_add(wk1i, wk1r),
                (2.0 * wk2i).mul_add(wk1r, -wk1i),
            )
        } else {
            (wk1r - 2.0 * wk2i * wk1i, 2.0 * wk2i * wk1r - wk1i)
        };
        g_wk1r[ge] = wk1r;
        g_wk1i[ge] = wk1i;
        g_wk2r[ge] = wk2r;
        g_wk2i[ge] = wk2i;
        g_wk3r[ge] = wk3r;
        g_wk3i[ge] = wk3i;

        // Odd group g = 3 + 2 * pair uses (-wk2i, wk2r) as its second twiddle.
        let go = 3 + 2 * pair;
        let wk1r = w[k2 + 2];
        let wk1i = w[k2 + 3];
        let (wk3r, wk3i) = if FMA {
            (
                (-2.0 * wk2r).mul_add(wk1i, wk1r),
                (2.0 * wk2r).mul_add(wk1r, -wk1i),
            )
        } else {
            (wk1r - 2.0 * wk2r * wk1i, 2.0 * wk2r * wk1r - wk1i)
        };
        g_wk1r[go] = wk1r;
        g_wk1i[go] = wk1i;
        g_wk2r[go] = -wk2i;
        g_wk2i[go] = wk2r;
        g_wk3r[go] = wk3r;
        g_wk3i[go] = wk3i;
    }

    let mut perm_wk1r = [0.0f32; 64];
    let mut perm_wk1i = [0.0f32; 64];
    let mut perm_wk2r = [0.0f32; 64];
    let mut perm_wk2i = [0.0f32; 64];
    let mut perm_wk3r = [0.0f32; 64];
    let mut perm_wk3i = [0.0f32; 64];
    for b in 0..32_usize {
        let g = bitrev5(b);
        perm_wk1r[2 * b] = g_wk1r[g];
        perm_wk1r[2 * b + 1] = g_wk1r[g];
        perm_wk1i[2 * b] = -g_wk1i[g];
        perm_wk1i[2 * b + 1] = g_wk1i[g];

        perm_wk2r[2 * b] = g_wk2r[g];
        perm_wk2r[2 * b + 1] = g_wk2r[g];
        perm_wk2i[2 * b] = -g_wk2i[g];
        perm_wk2i[2 * b + 1] = g_wk2i[g];

        perm_wk3r[2 * b] = g_wk3r[g];
        perm_wk3r[2 * b + 1] = g_wk3r[g];
        perm_wk3i[2 * b] = -g_wk3i[g];
        perm_wk3i[2 * b + 1] = g_wk3i[g];
    }

    let mut cftmdl_l8 = [[0.0f32; 6]; 6];
    for (idx, row) in cftmdl_l8.iter_mut().enumerate() {
        let g = idx + 2;
        *row = [
            g_wk1r[g], g_wk1i[g], g_wk2r[g], g_wk2i[g], g_wk3r[g], g_wk3i[g],
        ];
    }

    ModeTables {
        perm_wk1r: Aligned32(perm_wk1r),
        perm_wk1i: Aligned32(perm_wk1i),
        perm_wk2r: Aligned32(perm_wk2r),
        perm_wk2i: Aligned32(perm_wk2i),
        perm_wk3r: Aligned32(perm_wk3r),
        perm_wk3i: Aligned32(perm_wk3i),
        cftmdl_l8,
    }
}

impl Fft4g256Avx2Tables {
    /// Build AVX2 tables directly from `Fft4g::new(256)`'s `w[0..128]`.
    pub(crate) fn from_w(w: &[f32]) -> Self {
        debug_assert_eq!(w.len(), 128);
        let c = &w[64..128];
        let mut rft_wkr = [0.0f32; 120];
        let mut rft_wki = [0.0f32; 120];
        for p in 0..60_usize {
            let kk = p + 1;
            let wkr = 0.5 - c[64 - kk];
            let wki = c[kk];
            rft_wkr[2 * p] = wkr;
            rft_wkr[2 * p + 1] = wkr;
            rft_wki[2 * p] = wki;
            rft_wki[2 * p + 1] = wki;
        }
        let rft_tail_wkr = [0.5 - c[3], 0.5 - c[2], 0.5 - c[1]];
        let rft_tail_wki = [c[61], c[62], c[63]];

        Self {
            wk1r_c: w[2],
            plain: build_mode_tables::<false>(w),
            fma: build_mode_tables::<true>(w),
            rft_wkr: Aligned32(rft_wkr),
            rft_wki: Aligned32(rft_wki),
            rft_tail_wkr,
            rft_tail_wki,
        }
    }
}

#[inline(always)]
unsafe fn swap_pairs_256(v: __m256) -> __m256 {
    // SAFETY: caller guarantees AVX2 is enabled.
    unsafe { _mm256_permute_ps::<0xB1>(v) }
}

#[inline(always)]
unsafe fn reverse_4_pairs_256(v: __m256) -> __m256 {
    // SAFETY: caller guarantees AVX2 is enabled.
    unsafe {
        let swapped = _mm256_permute2f128_ps::<0x01>(v, v);
        _mm256_permute_ps::<0x4E>(swapped)
    }
}

#[inline(always)]
unsafe fn transpose_4x4_pairs_256(
    y0: __m256,
    y1: __m256,
    y2: __m256,
    y3: __m256,
) -> (__m256, __m256, __m256, __m256) {
    // SAFETY: caller guarantees AVX2 is enabled.
    unsafe {
        let y0d = _mm256_castps_pd(y0);
        let y1d = _mm256_castps_pd(y1);
        let y2d = _mm256_castps_pd(y2);
        let y3d = _mm256_castps_pd(y3);

        let t01_lo = _mm256_castpd_ps(_mm256_unpacklo_pd(y0d, y1d));
        let t01_hi = _mm256_castpd_ps(_mm256_unpackhi_pd(y0d, y1d));
        let t23_lo = _mm256_castpd_ps(_mm256_unpacklo_pd(y2d, y3d));
        let t23_hi = _mm256_castpd_ps(_mm256_unpackhi_pd(y2d, y3d));

        let out0 = _mm256_permute2f128_ps::<0x20>(t01_lo, t23_lo);
        let out1 = _mm256_permute2f128_ps::<0x20>(t01_hi, t23_hi);
        let out2 = _mm256_permute2f128_ps::<0x31>(t01_lo, t23_lo);
        let out3 = _mm256_permute2f128_ps::<0x31>(t01_hi, t23_hi);
        (out0, out1, out2, out3)
    }
}

#[inline(always)]
unsafe fn twiddle_mul_plain_256(x: __m256, x_swap: __m256, wkr: __m256, wki: __m256) -> __m256 {
    // SAFETY: caller guarantees AVX2 is enabled.
    unsafe { _mm256_add_ps(_mm256_mul_ps(wkr, x), _mm256_mul_ps(wki, x_swap)) }
}

#[inline(always)]
unsafe fn twiddle_mul_fma_256(x: __m256, x_swap: __m256, wkr: __m256, wki: __m256) -> __m256 {
    // SAFETY: caller guarantees AVX2 and FMA are enabled.
    unsafe { _mm256_fmadd_ps(wkr, x, _mm256_mul_ps(wki, x_swap)) }
}

/// Core 256-point forward/inverse implementation parameterized by `FMA`.
///
/// The helper macro generates identical AVX2 bodies under `#[target_feature(enable = "avx2")]`
/// (plain IEEE-754) and `#[target_feature(enable = "avx2,fma")]` (`mul_add`) so LLVM keeps
/// the entire transform inlined inside one target-feature boundary with zero dispatch overhead.
macro_rules! define_fft4g_256_impl {
    ($mod_name:ident, $features:literal, $fma_flag:expr, $twiddle_fn:ident, $table_field:ident) => {
        mod $mod_name {
            use super::*;

            #[target_feature(enable = $features)]
            unsafe fn bitrv_cft1st(
                src: &[f32; 256],
                dst: &mut [f32; 256],
                mt: &ModeTables,
                wk1r_c: f32,
            ) {
                // SAFETY: target features enabled; all indices are within 0..256 / 0..64.
                unsafe {
                    let swap_sign = _mm256_load_ps(SWAP_SIGN_8.0.as_ptr());
                    let src_ptr = src.as_ptr();
                    let dst_ptr = dst.as_mut_ptr();

                    const DST_OFFSETS: [[usize; 4]; 8] = [
                        [0, 128, 64, 192],
                        [32, 160, 96, 224],
                        [16, 144, 80, 208],
                        [48, 176, 112, 240],
                        [8, 136, 72, 200],
                        [40, 168, 104, 232],
                        [24, 152, 88, 216],
                        [56, 184, 120, 248],
                    ];

                    for (chunk, offs) in DST_OFFSETS.iter().enumerate() {
                        let b_off = chunk * 8;
                        let a0 = _mm256_loadu_ps(src_ptr.add(b_off));
                        let a1 = _mm256_loadu_ps(src_ptr.add(b_off + 128));
                        let a2 = _mm256_loadu_ps(src_ptr.add(b_off + 64));
                        let a3 = _mm256_loadu_ps(src_ptr.add(b_off + 192));

                        let x0 = _mm256_add_ps(a0, a1);
                        let x1 = _mm256_sub_ps(a0, a1);
                        let x2 = _mm256_add_ps(a2, a3);
                        let x3 = _mm256_sub_ps(a2, a3);
                        let x3s = _mm256_mul_ps(swap_pairs_256(x3), swap_sign);

                        let y0 = _mm256_add_ps(x0, x2);
                        let d02 = _mm256_sub_ps(x0, x2);
                        let y2 = $twiddle_fn(
                            d02,
                            swap_pairs_256(d02),
                            _mm256_load_ps(mt.perm_wk2r.0.as_ptr().add(b_off)),
                            _mm256_load_ps(mt.perm_wk2i.0.as_ptr().add(b_off)),
                        );
                        let u1 = _mm256_add_ps(x1, x3s);
                        let y1 = $twiddle_fn(
                            u1,
                            swap_pairs_256(u1),
                            _mm256_load_ps(mt.perm_wk1r.0.as_ptr().add(b_off)),
                            _mm256_load_ps(mt.perm_wk1i.0.as_ptr().add(b_off)),
                        );
                        let u3 = _mm256_sub_ps(x1, x3s);
                        let y3 = $twiddle_fn(
                            u3,
                            swap_pairs_256(u3),
                            _mm256_load_ps(mt.perm_wk3r.0.as_ptr().add(b_off)),
                            _mm256_load_ps(mt.perm_wk3i.0.as_ptr().add(b_off)),
                        );

                        let (out0, out1, out2, out3) = transpose_4x4_pairs_256(y0, y1, y2, y3);
                        _mm256_storeu_ps(dst_ptr.add(offs[0]), out0);
                        _mm256_storeu_ps(dst_ptr.add(offs[1]), out1);
                        _mm256_storeu_ps(dst_ptr.add(offs[2]), out2);
                        _mm256_storeu_ps(dst_ptr.add(offs[3]), out3);
                    }
                }

                // Exact g = 0 (preserves signed zero without multiplying by 1.0/0.0).
                {
                    let x0r = src[0] + src[128];
                    let x0i = src[1] + src[129];
                    let x1r = src[0] - src[128];
                    let x1i = src[1] - src[129];
                    let x2r = src[64] + src[192];
                    let x2i = src[65] + src[193];
                    let x3r = src[64] - src[192];
                    let x3i = src[65] - src[193];
                    dst[0] = x0r + x2r;
                    dst[1] = x0i + x2i;
                    dst[4] = x0r - x2r;
                    dst[5] = x0i - x2i;
                    dst[2] = x1r - x3i;
                    dst[3] = x1i + x3r;
                    dst[6] = x1r + x3i;
                    dst[7] = x1i - x3r;
                }

                // Exact g = 1 (`wk1r * (x0r - x0i)` rounding).
                {
                    let x0r = src[32] + src[160];
                    let x0i = src[33] + src[161];
                    let x1r = src[32] - src[160];
                    let x1i = src[33] - src[161];
                    let x2r = src[96] + src[224];
                    let x2i = src[97] + src[225];
                    let x3r = src[96] - src[224];
                    let x3i = src[97] - src[225];
                    dst[8] = x0r + x2r;
                    dst[9] = x0i + x2i;
                    dst[12] = x2i - x0i;
                    dst[13] = x0r - x2r;
                    let u0r = x1r - x3i;
                    let u0i = x1i + x3r;
                    dst[10] = wk1r_c * (u0r - u0i);
                    dst[11] = wk1r_c * (u0r + u0i);
                    let v0r = x3i + x1r;
                    let v0i = x3r - x1i;
                    dst[14] = wk1r_c * (v0i - v0r);
                    dst[15] = wk1r_c * (v0i + v0r);
                }
            }

            #[target_feature(enable = $features)]
            unsafe fn cftmdl_l8(
                src: &[f32; 256],
                dst: &mut [f32; 256],
                mt: &ModeTables,
                wk1r_c: f32,
            ) {
                // SAFETY: target features enabled; all offsets are within 0..256.
                unsafe {
                    let swap_sign = _mm256_load_ps(SWAP_SIGN_8.0.as_ptr());
                    let conj_sign = _mm256_load_ps(CONJ_SIGN_8.0.as_ptr());
                    let wk1r_v = _mm256_set1_ps(wk1r_c);
                    let src_ptr = src.as_ptr();
                    let dst_ptr = dst.as_mut_ptr();

                    // Block 0 (0..32): no twiddle.
                    {
                        let a0 = _mm256_loadu_ps(src_ptr);
                        let a1 = _mm256_loadu_ps(src_ptr.add(8));
                        let a2 = _mm256_loadu_ps(src_ptr.add(16));
                        let a3 = _mm256_loadu_ps(src_ptr.add(24));
                        let x0 = _mm256_add_ps(a0, a1);
                        let x1 = _mm256_sub_ps(a0, a1);
                        let x2 = _mm256_add_ps(a2, a3);
                        let x3 = _mm256_sub_ps(a2, a3);
                        let x3s = _mm256_mul_ps(swap_pairs_256(x3), swap_sign);
                        _mm256_storeu_ps(dst_ptr, _mm256_add_ps(x0, x2));
                        _mm256_storeu_ps(dst_ptr.add(16), _mm256_sub_ps(x0, x2));
                        _mm256_storeu_ps(dst_ptr.add(8), _mm256_add_ps(x1, x3s));
                        _mm256_storeu_ps(dst_ptr.add(24), _mm256_sub_ps(x1, x3s));
                    }

                    // Block 1 (32..64): wk1r = cos(pi/4).
                    {
                        let a0 = _mm256_loadu_ps(src_ptr.add(32));
                        let a1 = _mm256_loadu_ps(src_ptr.add(40));
                        let a2 = _mm256_loadu_ps(src_ptr.add(48));
                        let a3 = _mm256_loadu_ps(src_ptr.add(56));
                        let x0 = _mm256_add_ps(a0, a1);
                        let x1 = _mm256_sub_ps(a0, a1);
                        let x2 = _mm256_add_ps(a2, a3);
                        let x3 = _mm256_sub_ps(a2, a3);
                        let x3s = _mm256_mul_ps(swap_pairs_256(x3), swap_sign);
                        _mm256_storeu_ps(dst_ptr.add(32), _mm256_add_ps(x0, x2));
                        let d02 = _mm256_sub_ps(x0, x2);
                        _mm256_storeu_ps(
                            dst_ptr.add(48),
                            _mm256_mul_ps(swap_pairs_256(d02), swap_sign),
                        );
                        let u1 = _mm256_add_ps(x1, x3s);
                        let y1 = _mm256_mul_ps(
                            wk1r_v,
                            _mm256_add_ps(u1, _mm256_mul_ps(swap_pairs_256(u1), swap_sign)),
                        );
                        _mm256_storeu_ps(dst_ptr.add(40), y1);
                        let u3 = _mm256_mul_ps(_mm256_sub_ps(x1, x3s), conj_sign);
                        let y3 = _mm256_mul_ps(
                            wk1r_v,
                            _mm256_add_ps(swap_pairs_256(u3), _mm256_mul_ps(u3, swap_sign)),
                        );
                        _mm256_storeu_ps(dst_ptr.add(56), y3);
                    }

                    // Blocks 2..8 (64..256).
                    for (idx, tw) in mt.cftmdl_l8.iter().enumerate() {
                        let base = 64 + idx * 32;
                        let a0 = _mm256_loadu_ps(src_ptr.add(base));
                        let a1 = _mm256_loadu_ps(src_ptr.add(base + 8));
                        let a2 = _mm256_loadu_ps(src_ptr.add(base + 16));
                        let a3 = _mm256_loadu_ps(src_ptr.add(base + 24));

                        let x0 = _mm256_add_ps(a0, a1);
                        let x1 = _mm256_sub_ps(a0, a1);
                        let x2 = _mm256_add_ps(a2, a3);
                        let x3 = _mm256_sub_ps(a2, a3);
                        let x3s = _mm256_mul_ps(swap_pairs_256(x3), swap_sign);

                        _mm256_storeu_ps(dst_ptr.add(base), _mm256_add_ps(x0, x2));

                        let d02 = _mm256_sub_ps(x0, x2);
                        let w2r = _mm256_set1_ps(tw[2]);
                        let w2i = _mm256_mul_ps(_mm256_set1_ps(tw[3]), swap_sign);
                        _mm256_storeu_ps(
                            dst_ptr.add(base + 16),
                            $twiddle_fn(d02, swap_pairs_256(d02), w2r, w2i),
                        );

                        let u1 = _mm256_add_ps(x1, x3s);
                        let w1r = _mm256_set1_ps(tw[0]);
                        let w1i = _mm256_mul_ps(_mm256_set1_ps(tw[1]), swap_sign);
                        _mm256_storeu_ps(
                            dst_ptr.add(base + 8),
                            $twiddle_fn(u1, swap_pairs_256(u1), w1r, w1i),
                        );

                        let u3 = _mm256_sub_ps(x1, x3s);
                        let w3r = _mm256_set1_ps(tw[4]);
                        let w3i = _mm256_mul_ps(_mm256_set1_ps(tw[5]), swap_sign);
                        _mm256_storeu_ps(
                            dst_ptr.add(base + 24),
                            $twiddle_fn(u3, swap_pairs_256(u3), w3r, w3i),
                        );
                    }
                }
            }

            #[target_feature(enable = $features)]
            unsafe fn cftmdl_l32(a: &mut [f32; 256], wk1r_c: f32) {
                // SAFETY: target features enabled; all offsets are within 0..256.
                unsafe {
                    let swap_sign = _mm256_load_ps(SWAP_SIGN_8.0.as_ptr());
                    let conj_sign = _mm256_load_ps(CONJ_SIGN_8.0.as_ptr());
                    let wk1r_v = _mm256_set1_ps(wk1r_c);
                    let ptr = a.as_mut_ptr();

                    for blk in 0..4_usize {
                        let j = blk * 8;
                        let a0 = _mm256_loadu_ps(ptr.add(j));
                        let a1 = _mm256_loadu_ps(ptr.add(j + 32));
                        let a2 = _mm256_loadu_ps(ptr.add(j + 64));
                        let a3 = _mm256_loadu_ps(ptr.add(j + 96));
                        let x0 = _mm256_add_ps(a0, a1);
                        let x1 = _mm256_sub_ps(a0, a1);
                        let x2 = _mm256_add_ps(a2, a3);
                        let x3 = _mm256_sub_ps(a2, a3);
                        let x3s = _mm256_mul_ps(swap_pairs_256(x3), swap_sign);
                        _mm256_storeu_ps(ptr.add(j), _mm256_add_ps(x0, x2));
                        _mm256_storeu_ps(ptr.add(j + 64), _mm256_sub_ps(x0, x2));
                        _mm256_storeu_ps(ptr.add(j + 32), _mm256_add_ps(x1, x3s));
                        _mm256_storeu_ps(ptr.add(j + 96), _mm256_sub_ps(x1, x3s));
                    }

                    for blk in 0..4_usize {
                        let j = 128 + blk * 8;
                        let a0 = _mm256_loadu_ps(ptr.add(j));
                        let a1 = _mm256_loadu_ps(ptr.add(j + 32));
                        let a2 = _mm256_loadu_ps(ptr.add(j + 64));
                        let a3 = _mm256_loadu_ps(ptr.add(j + 96));
                        let x0 = _mm256_add_ps(a0, a1);
                        let x1 = _mm256_sub_ps(a0, a1);
                        let x2 = _mm256_add_ps(a2, a3);
                        let x3 = _mm256_sub_ps(a2, a3);
                        let x3s = _mm256_mul_ps(swap_pairs_256(x3), swap_sign);
                        _mm256_storeu_ps(ptr.add(j), _mm256_add_ps(x0, x2));
                        let d02 = _mm256_sub_ps(x0, x2);
                        _mm256_storeu_ps(
                            ptr.add(j + 64),
                            _mm256_mul_ps(swap_pairs_256(d02), swap_sign),
                        );
                        let u1 = _mm256_add_ps(x1, x3s);
                        let y1 = _mm256_mul_ps(
                            wk1r_v,
                            _mm256_add_ps(u1, _mm256_mul_ps(swap_pairs_256(u1), swap_sign)),
                        );
                        _mm256_storeu_ps(ptr.add(j + 32), y1);
                        let u3 = _mm256_mul_ps(_mm256_sub_ps(x1, x3s), conj_sign);
                        let y3 = _mm256_mul_ps(
                            wk1r_v,
                            _mm256_add_ps(swap_pairs_256(u3), _mm256_mul_ps(u3, swap_sign)),
                        );
                        _mm256_storeu_ps(ptr.add(j + 96), y3);
                    }
                }
            }

            #[target_feature(enable = $features)]
            unsafe fn cftfsub_final(a: &mut [f32; 256]) {
                // SAFETY: target features enabled; j in 0..128 step 8, j+128 < 256.
                unsafe {
                    let ptr = a.as_mut_ptr();
                    for blk in 0..16_usize {
                        let j = blk * 8;
                        let v0 = _mm256_loadu_ps(ptr.add(j));
                        let v1 = _mm256_loadu_ps(ptr.add(j + 128));
                        _mm256_storeu_ps(ptr.add(j), _mm256_add_ps(v0, v1));
                        _mm256_storeu_ps(ptr.add(j + 128), _mm256_sub_ps(v0, v1));
                    }
                }
            }

            #[target_feature(enable = $features)]
            unsafe fn cftbsub_final(a: &mut [f32; 256]) {
                // SAFETY: target features enabled; j in 0..128 step 8, j+128 < 256.
                unsafe {
                    let conj = _mm256_load_ps(CONJ_SIGN_8.0.as_ptr());
                    let ptr = a.as_mut_ptr();
                    for blk in 0..16_usize {
                        let j = blk * 8;
                        let v0 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(j)), conj);
                        let v1 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(j + 128)), conj);
                        _mm256_storeu_ps(ptr.add(j), _mm256_add_ps(v0, v1));
                        _mm256_storeu_ps(ptr.add(j + 128), _mm256_sub_ps(v0, v1));
                    }
                }
            }

            #[target_feature(enable = $features)]
            unsafe fn rftfsub(a: &mut [f32; 256], tables: &Fft4g256Avx2Tables) {
                // SAFETY: target features enabled; all offsets lie within 0..256 / 0..120.
                unsafe {
                    let swap_sign = _mm256_load_ps(SWAP_SIGN_8.0.as_ptr());
                    let conj_sign = _mm256_load_ps(CONJ_SIGN_8.0.as_ptr());
                    let ptr = a.as_mut_ptr();
                    let wkr_ptr = tables.rft_wkr.0.as_ptr();
                    let wki_ptr = tables.rft_wki.0.as_ptr();

                    for blk in 0..15_usize {
                        let j = 2 + blk * 8;
                        let k_base = 248 - blk * 8;
                        let w_off = blk * 8;

                        let aj = _mm256_loadu_ps(ptr.add(j));
                        let ak = reverse_4_pairs_256(_mm256_loadu_ps(ptr.add(k_base)));

                        let x = _mm256_add_ps(aj, _mm256_mul_ps(ak, swap_sign));
                        let wkr = _mm256_loadu_ps(wkr_ptr.add(w_off));
                        let wki = _mm256_mul_ps(_mm256_loadu_ps(wki_ptr.add(w_off)), swap_sign);
                        let y = $twiddle_fn(x, swap_pairs_256(x), wkr, wki);

                        _mm256_storeu_ps(ptr.add(j), _mm256_sub_ps(aj, y));
                        let ak_new = _mm256_add_ps(ak, _mm256_mul_ps(y, conj_sign));
                        _mm256_storeu_ps(ptr.add(k_base), reverse_4_pairs_256(ak_new));
                    }
                }

                for idx in 0..3_usize {
                    let j = 122 + 2 * idx;
                    let k = 256 - j;
                    let wkr = tables.rft_tail_wkr[idx];
                    let wki = tables.rft_tail_wki[idx];
                    let xr = a[j] - a[k];
                    let xi = a[j + 1] + a[k + 1];
                    let (yr, yi) = if $fma_flag {
                        (wkr.mul_add(xr, -wki * xi), wkr.mul_add(xi, wki * xr))
                    } else {
                        (wkr * xr - wki * xi, wkr * xi + wki * xr)
                    };
                    a[j] -= yr;
                    a[j + 1] -= yi;
                    a[k] += yr;
                    a[k + 1] -= yi;
                }
            }

            #[target_feature(enable = $features)]
            unsafe fn rftbsub(a: &mut [f32; 256], tables: &Fft4g256Avx2Tables) {
                a[1] = -a[1];
                // SAFETY: target features enabled; all offsets lie within 0..256 / 0..120.
                unsafe {
                    let swap_sign = _mm256_load_ps(SWAP_SIGN_8.0.as_ptr());
                    let conj_sign = _mm256_load_ps(CONJ_SIGN_8.0.as_ptr());
                    let ptr = a.as_mut_ptr();
                    let wkr_ptr = tables.rft_wkr.0.as_ptr();
                    let wki_ptr = tables.rft_wki.0.as_ptr();

                    for blk in 0..15_usize {
                        let j = 2 + blk * 8;
                        let k_base = 248 - blk * 8;
                        let w_off = blk * 8;

                        let aj = _mm256_loadu_ps(ptr.add(j));
                        let ak = reverse_4_pairs_256(_mm256_loadu_ps(ptr.add(k_base)));

                        let x = _mm256_add_ps(aj, _mm256_mul_ps(ak, swap_sign));
                        let wkr = _mm256_loadu_ps(wkr_ptr.add(w_off));
                        let wki = _mm256_mul_ps(_mm256_loadu_ps(wki_ptr.add(w_off)), conj_sign);
                        let y = $twiddle_fn(x, swap_pairs_256(x), wkr, wki);

                        let aj_new = _mm256_mul_ps(_mm256_sub_ps(aj, y), conj_sign);
                        let ak_new = _mm256_add_ps(_mm256_mul_ps(ak, conj_sign), y);
                        _mm256_storeu_ps(ptr.add(j), aj_new);
                        _mm256_storeu_ps(ptr.add(k_base), reverse_4_pairs_256(ak_new));
                    }
                }

                for idx in 0..3_usize {
                    let j = 122 + 2 * idx;
                    let k = 256 - j;
                    let wkr = tables.rft_tail_wkr[idx];
                    let wki = tables.rft_tail_wki[idx];
                    let xr = a[j] - a[k];
                    let xi = a[j + 1] + a[k + 1];
                    let (yr, yi) = if $fma_flag {
                        (wkr.mul_add(xr, wki * xi), wkr.mul_add(xi, -wki * xr))
                    } else {
                        (wkr * xr + wki * xi, wkr * xi - wki * xr)
                    };
                    a[j] -= yr;
                    a[j + 1] = yi - a[j + 1];
                    a[k] += yr;
                    a[k + 1] = yi - a[k + 1];
                }
                a[129] = -a[129];
            }

            #[target_feature(enable = $features)]
            pub(super) unsafe fn rdft(a: &mut [f32; 256], tables: &Fft4g256Avx2Tables) {
                let mut tmp = [0.0f32; 256];
                let mt = &tables.$table_field;
                // SAFETY: target features enabled by attribute.
                unsafe {
                    bitrv_cft1st(a, &mut tmp, mt, tables.wk1r_c);
                    cftmdl_l8(&tmp, a, mt, tables.wk1r_c);
                    cftmdl_l32(a, tables.wk1r_c);
                    cftfsub_final(a);
                    rftfsub(a, tables);
                }
                let xi = a[0] - a[1];
                a[0] += a[1];
                a[1] = xi;
            }

            #[target_feature(enable = $features)]
            pub(super) unsafe fn irdft(a: &mut [f32; 256], tables: &Fft4g256Avx2Tables) {
                let mut tmp = [0.0f32; 256];
                let mt = &tables.$table_field;
                a[1] = 0.5 * (a[0] - a[1]);
                a[0] -= a[1];
                // SAFETY: target features enabled by attribute.
                unsafe {
                    rftbsub(a, tables);
                    bitrv_cft1st(a, &mut tmp, mt, tables.wk1r_c);
                    cftmdl_l8(&tmp, a, mt, tables.wk1r_c);
                    cftmdl_l32(a, tables.wk1r_c);
                    cftbsub_final(a);
                }
            }
        }
    };
}

define_fft4g_256_impl!(plain_impl, "avx2", false, twiddle_mul_plain_256, plain);
define_fft4g_256_impl!(fma_impl, "avx2,fma", true, twiddle_mul_fma_256, fma);

/// AVX2 256-point forward real DFT (`FMA = false`).
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn rdft_256_plain(a: &mut [f32; 256], tables: &Fft4g256Avx2Tables) {
    // SAFETY: AVX2 is guaranteed by `#[target_feature]`.
    unsafe { plain_impl::rdft(a, tables) }
}

/// AVX2+FMA 256-point forward real DFT (`FMA = true`).
///
/// # Safety
/// Caller must ensure AVX2 and FMA are supported on the current CPU.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn rdft_256_fma(a: &mut [f32; 256], tables: &Fft4g256Avx2Tables) {
    // SAFETY: AVX2 and FMA are guaranteed by `#[target_feature]`.
    unsafe { fma_impl::rdft(a, tables) }
}

/// AVX2 256-point inverse real DFT (`FMA = false`).
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn irdft_256_plain(a: &mut [f32; 256], tables: &Fft4g256Avx2Tables) {
    // SAFETY: AVX2 is guaranteed by `#[target_feature]`.
    unsafe { plain_impl::irdft(a, tables) }
}

/// AVX2+FMA 256-point inverse real DFT (`FMA = true`).
///
/// # Safety
/// Caller must ensure AVX2 and FMA are supported on the current CPU.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn irdft_256_fma(a: &mut [f32; 256], tables: &Fft4g256Avx2Tables) {
    // SAFETY: AVX2 and FMA are guaranteed by `#[target_feature]`.
    unsafe { fma_impl::irdft(a, tables) }
}
