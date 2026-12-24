//! AVX2-accelerated 128-point Ooura real FFT (bit-exact with SSE2).
//!
//! Uses 8-wide (`__m256`) non-FMA IEEE-754 operations throughout:
//! - Fused `bitrv2_128 + cft1st_128` via contiguous 8-wide loads and bit-reversed
//!   permuted twiddle tables (eliminating all 28 bit-reversal swaps and input
//!   transposes).
//! - 8-wide contiguous `cftmdl_128` (4 blocks of 32 floats).
//! - 8-wide vectorized `cftfsub_128_final` and `cftbsub_128_final`.
//! - 8-wide vectorized `rftfsub_128` and `rftbsub_128` with precomputed twiddle
//!   tables (`RFT_WKR` / `RFT_WKI`).
//!
//! Every operation preserves the exact rounding and operation order of
//! `ooura_fft_sse2` (0 ULP bit-exact on every input).

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::ooura_fft::{FFT_SIZE, RDFT_W};

#[repr(align(32))]
struct Aligned32<const N: usize>([f32; N]);

const SWAP_SIGN_8: Aligned32<8> = Aligned32([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]);
const CONJ_SIGN_8: Aligned32<8> = Aligned32([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]);
const WK1R_S2_8: Aligned32<8> = Aligned32([
    -0.707_106_769,
    0.707_106_769,
    -0.707_106_769,
    0.707_106_769,
    -0.707_106_769,
    0.707_106_769,
    -0.707_106_769,
    0.707_106_769,
]);

/// Bit-reversed permuted twiddle tables for fused `bitrv2_128 + cft1st_128`.
/// Group order: `[0,8,4,12], [2,10,6,14], [1,9,5,13], [3,11,7,15]`.
const PERM_WK1R: Aligned32<32> = Aligned32([
    1.0,
    1.0,
    0.995_184_72,
    0.995_184_72,
    0.980_785_251,
    0.980_785_251,
    0.956_940_353,
    0.956_940_353,
    0.923_879_564,
    0.923_879_564,
    0.881_921_291,
    0.881_921_291,
    0.831_469_595,
    0.831_469_595,
    0.773_010_433,
    0.773_010_433,
    0.707_106_769,
    0.707_106_769,
    0.634_393_334,
    0.634_393_334,
    0.555_570_245,
    0.555_570_245,
    0.471_396_744,
    0.471_396_744,
    0.382_683_456,
    0.382_683_456,
    0.290_284_663,
    0.290_284_663,
    0.195_090_324,
    0.195_090_324,
    0.098_017_141,
    0.098_017_141,
]);

const PERM_WK2R: Aligned32<32> = Aligned32([
    1.0,
    1.0,
    0.980_785_251,
    0.980_785_251,
    0.923_879_564,
    0.923_879_564,
    0.831_469_595,
    0.831_469_595,
    0.707_106_769,
    0.707_106_769,
    0.555_570_245,
    0.555_570_245,
    0.382_683_456,
    0.382_683_456,
    0.195_090_324,
    0.195_090_324,
    -0.0,
    -0.0,
    -0.195_090_324,
    -0.195_090_324,
    -0.382_683_456,
    -0.382_683_456,
    -0.555_570_245,
    -0.555_570_245,
    -0.707_106_769,
    -0.707_106_769,
    -0.831_469_595,
    -0.831_469_595,
    -0.923_879_564,
    -0.923_879_564,
    -0.980_785_251,
    -0.980_785_251,
]);

const PERM_WK3R: Aligned32<32> = Aligned32([
    1.0,
    1.0,
    0.956_940_353,
    0.956_940_353,
    0.831_469_536,
    0.831_469_536,
    0.634_393_334,
    0.634_393_334,
    0.382_683_456,
    0.382_683_456,
    0.098_017_156,
    0.098_017_156,
    -0.195_090_353,
    -0.195_090_353,
    -0.471_396_863,
    -0.471_396_863,
    -0.707_106_769,
    -0.707_106_769,
    -0.881_921_172,
    -0.881_921_172,
    -0.980_785_251,
    -0.980_785_251,
    -0.995_184_72,
    -0.995_184_72,
    -0.923_879_564,
    -0.923_879_564,
    -0.773_010_492,
    -0.773_010_492,
    -0.555_570_245,
    -0.555_570_245,
    -0.290_284_693,
    -0.290_284_693,
]);

const PERM_WK1I: Aligned32<32> = Aligned32([
    -0.0,
    0.0,
    -0.098_017_141,
    0.098_017_141,
    -0.195_090_324,
    0.195_090_324,
    -0.290_284_663,
    0.290_284_663,
    -0.382_683_456,
    0.382_683_456,
    -0.471_396_744,
    0.471_396_744,
    -0.555_570_245,
    0.555_570_245,
    -0.634_393_334,
    0.634_393_334,
    -0.707_106_769,
    0.707_106_769,
    -0.773_010_433,
    0.773_010_433,
    -0.831_469_595,
    0.831_469_595,
    -0.881_921_291,
    0.881_921_291,
    -0.923_879_564,
    0.923_879_564,
    -0.956_940_353,
    0.956_940_353,
    -0.980_785_251,
    0.980_785_251,
    -0.995_184_72,
    0.995_184_72,
]);

const PERM_WK2I: Aligned32<32> = Aligned32([
    -0.0,
    0.0,
    -0.195_090_324,
    0.195_090_324,
    -0.382_683_456,
    0.382_683_456,
    -0.555_570_245,
    0.555_570_245,
    -0.707_106_769,
    0.707_106_769,
    -0.831_469_595,
    0.831_469_595,
    -0.923_879_564,
    0.923_879_564,
    -0.980_785_251,
    0.980_785_251,
    -1.0,
    1.0,
    -0.980_785_251,
    0.980_785_251,
    -0.923_879_564,
    0.923_879_564,
    -0.831_469_595,
    0.831_469_595,
    -0.707_106_769,
    0.707_106_769,
    -0.555_570_245,
    0.555_570_245,
    -0.382_683_456,
    0.382_683_456,
    -0.195_090_324,
    0.195_090_324,
]);

const PERM_WK3I: Aligned32<32> = Aligned32([
    -0.0,
    0.0,
    -0.290_284_693,
    0.290_284_693,
    -0.555_570_245,
    0.555_570_245,
    -0.773_010_492,
    0.773_010_492,
    -0.923_879_564,
    0.923_879_564,
    -0.995_184_72,
    0.995_184_72,
    -0.980_785_251,
    0.980_785_251,
    -0.881_921_172,
    0.881_921_172,
    -0.707_106_769,
    0.707_106_769,
    -0.471_396_863,
    0.471_396_863,
    -0.195_090_353,
    0.195_090_353,
    0.098_017_156,
    -0.098_017_156,
    0.382_683_456,
    -0.382_683_456,
    0.634_393_334,
    -0.634_393_334,
    0.831_469_536,
    -0.831_469_536,
    0.956_940_353,
    -0.956_940_353,
]);

/// Precomputed `0.5 - RDFT_W[64 - k]` (k = 1..=28) duplicated per complex pair.
const RFT_WKR_56: Aligned32<56> = Aligned32([
    0.5 - RDFT_W[63],
    0.5 - RDFT_W[63],
    0.5 - RDFT_W[62],
    0.5 - RDFT_W[62],
    0.5 - RDFT_W[61],
    0.5 - RDFT_W[61],
    0.5 - RDFT_W[60],
    0.5 - RDFT_W[60],
    0.5 - RDFT_W[59],
    0.5 - RDFT_W[59],
    0.5 - RDFT_W[58],
    0.5 - RDFT_W[58],
    0.5 - RDFT_W[57],
    0.5 - RDFT_W[57],
    0.5 - RDFT_W[56],
    0.5 - RDFT_W[56],
    0.5 - RDFT_W[55],
    0.5 - RDFT_W[55],
    0.5 - RDFT_W[54],
    0.5 - RDFT_W[54],
    0.5 - RDFT_W[53],
    0.5 - RDFT_W[53],
    0.5 - RDFT_W[52],
    0.5 - RDFT_W[52],
    0.5 - RDFT_W[51],
    0.5 - RDFT_W[51],
    0.5 - RDFT_W[50],
    0.5 - RDFT_W[50],
    0.5 - RDFT_W[49],
    0.5 - RDFT_W[49],
    0.5 - RDFT_W[48],
    0.5 - RDFT_W[48],
    0.5 - RDFT_W[47],
    0.5 - RDFT_W[47],
    0.5 - RDFT_W[46],
    0.5 - RDFT_W[46],
    0.5 - RDFT_W[45],
    0.5 - RDFT_W[45],
    0.5 - RDFT_W[44],
    0.5 - RDFT_W[44],
    0.5 - RDFT_W[43],
    0.5 - RDFT_W[43],
    0.5 - RDFT_W[42],
    0.5 - RDFT_W[42],
    0.5 - RDFT_W[41],
    0.5 - RDFT_W[41],
    0.5 - RDFT_W[40],
    0.5 - RDFT_W[40],
    0.5 - RDFT_W[39],
    0.5 - RDFT_W[39],
    0.5 - RDFT_W[38],
    0.5 - RDFT_W[38],
    0.5 - RDFT_W[37],
    0.5 - RDFT_W[37],
    0.5 - RDFT_W[36],
    0.5 - RDFT_W[36],
]);

/// Precomputed `RDFT_W[32 + k]` (k = 1..=28) duplicated per complex pair.
const RFT_WKI_56: Aligned32<56> = Aligned32([
    RDFT_W[33], RDFT_W[33], RDFT_W[34], RDFT_W[34], RDFT_W[35], RDFT_W[35], RDFT_W[36], RDFT_W[36],
    RDFT_W[37], RDFT_W[37], RDFT_W[38], RDFT_W[38], RDFT_W[39], RDFT_W[39], RDFT_W[40], RDFT_W[40],
    RDFT_W[41], RDFT_W[41], RDFT_W[42], RDFT_W[42], RDFT_W[43], RDFT_W[43], RDFT_W[44], RDFT_W[44],
    RDFT_W[45], RDFT_W[45], RDFT_W[46], RDFT_W[46], RDFT_W[47], RDFT_W[47], RDFT_W[48], RDFT_W[48],
    RDFT_W[49], RDFT_W[49], RDFT_W[50], RDFT_W[50], RDFT_W[51], RDFT_W[51], RDFT_W[52], RDFT_W[52],
    RDFT_W[53], RDFT_W[53], RDFT_W[54], RDFT_W[54], RDFT_W[55], RDFT_W[55], RDFT_W[56], RDFT_W[56],
    RDFT_W[57], RDFT_W[57], RDFT_W[58], RDFT_W[58], RDFT_W[59], RDFT_W[59], RDFT_W[60], RDFT_W[60],
]);

#[inline(always)]
unsafe fn swap_pairs_256(v: __m256) -> __m256 {
    // SAFETY: caller ensures AVX2 is enabled.
    unsafe { _mm256_permute_ps::<0xB1>(v) }
}

/// Reverse the 4 complex pairs inside an 8-float register:
/// `[0, 1, 2, 3, 4, 5, 6, 7]` -> `[6, 7, 4, 5, 2, 3, 0, 1]`.
#[inline(always)]
unsafe fn reverse_4_pairs_256(v: __m256) -> __m256 {
    // SAFETY: caller ensures AVX2 is enabled.
    unsafe {
        let swapped_halves = _mm256_permute2f128_ps::<0x01>(v, v);
        _mm256_permute_ps::<0x4E>(swapped_halves)
    }
}

#[inline(always)]
unsafe fn twiddle_mul_256(x: __m256, x_swap: __m256, wkr: __m256, wki: __m256) -> __m256 {
    // SAFETY: caller ensures AVX2 is enabled. Non-FMA mul+add matches SSE2 at 0 ULP.
    unsafe { _mm256_add_ps(_mm256_mul_ps(wkr, x), _mm256_mul_ps(wki, x_swap)) }
}

/// Transpose 4 vectors of 4 complex pairs each into 4 contiguous 8-float groups:
/// - `out0 = [y0.p0, y1.p0, y2.p0, y3.p0]`
/// - `out1 = [y0.p1, y1.p1, y2.p1, y3.p1]`
/// - `out2 = [y0.p2, y1.p2, y2.p2, y3.p2]`
/// - `out3 = [y0.p3, y1.p3, y2.p3, y3.p3]`
#[inline(always)]
unsafe fn transpose_4x4_pairs_256(
    y0: __m256,
    y1: __m256,
    y2: __m256,
    y3: __m256,
) -> (__m256, __m256, __m256, __m256) {
    // SAFETY: caller ensures AVX2 is enabled.
    unsafe {
        let y0d = _mm256_castps_pd(y0);
        let y1d = _mm256_castps_pd(y1);
        let y2d = _mm256_castps_pd(y2);
        let y3d = _mm256_castps_pd(y3);

        // Interleave complex pairs (each pair = 1 f64) within each 128-bit lane:
        // t01_lo = [y0.p0, y1.p0 | y0.p2, y1.p2]
        // t01_hi = [y0.p1, y1.p1 | y0.p3, y1.p3]
        // t23_lo = [y2.p0, y3.p0 | y2.p2, y3.p2]
        // t23_hi = [y2.p1, y3.p1 | y2.p3, y3.p3]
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

/// Fused `bitrv2_128 + cft1st_128` using 4 iterations of 4 contiguous 8-wide loads.
///
/// Writes outputs directly into `tmp` so `cftmdl_128_avx2` can read `tmp` and
/// write back to `a` with zero extra copy.
#[target_feature(enable = "avx2")]
unsafe fn bitrv_cft1st_128_avx2(src: &[f32; FFT_SIZE], dst: &mut [f32; FFT_SIZE]) {
    // SAFETY: AVX2 is enabled by `#[target_feature]`; all pointers are within
    // the 128-element `src`/`dst` arrays and 32-element aligned twiddle tables.
    unsafe {
        let swap_sign = _mm256_load_ps(SWAP_SIGN_8.0.as_ptr());
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        const DST_OFFSETS: [[usize; 4]; 4] = [
            [0, 64, 32, 96],
            [16, 80, 48, 112],
            [8, 72, 40, 104],
            [24, 88, 56, 120],
        ];

        for (chunk, offs) in DST_OFFSETS.iter().enumerate() {
            let b_off = chunk * 8;
            let a0 = _mm256_loadu_ps(src_ptr.add(b_off));
            let a1 = _mm256_loadu_ps(src_ptr.add(b_off + 64));
            let a2 = _mm256_loadu_ps(src_ptr.add(b_off + 32));
            let a3 = _mm256_loadu_ps(src_ptr.add(b_off + 96));

            let x0 = _mm256_add_ps(a0, a1);
            let x1 = _mm256_sub_ps(a0, a1);
            let x2 = _mm256_add_ps(a2, a3);
            let x3 = _mm256_sub_ps(a2, a3);
            let x3_swap = swap_pairs_256(x3);
            let x3_signed = _mm256_mul_ps(x3_swap, swap_sign);

            let y0 = _mm256_add_ps(x0, x2);
            let d02 = _mm256_sub_ps(x0, x2);
            let y2 = twiddle_mul_256(
                d02,
                swap_pairs_256(d02),
                _mm256_load_ps(PERM_WK2R.0.as_ptr().add(b_off)),
                _mm256_load_ps(PERM_WK2I.0.as_ptr().add(b_off)),
            );
            let u1 = _mm256_add_ps(x1, x3_signed);
            let y1 = twiddle_mul_256(
                u1,
                swap_pairs_256(u1),
                _mm256_load_ps(PERM_WK1R.0.as_ptr().add(b_off)),
                _mm256_load_ps(PERM_WK1I.0.as_ptr().add(b_off)),
            );
            let u3 = _mm256_sub_ps(x1, x3_signed);
            let y3 = twiddle_mul_256(
                u3,
                swap_pairs_256(u3),
                _mm256_load_ps(PERM_WK3R.0.as_ptr().add(b_off)),
                _mm256_load_ps(PERM_WK3I.0.as_ptr().add(b_off)),
            );

            let (out0, out1, out2, out3) = transpose_4x4_pairs_256(y0, y1, y2, y3);
            _mm256_storeu_ps(dst_ptr.add(offs[0]), out0);
            _mm256_storeu_ps(dst_ptr.add(offs[1]), out1);
            _mm256_storeu_ps(dst_ptr.add(offs[2]), out2);
            _mm256_storeu_ps(dst_ptr.add(offs[3]), out3);
        }
    }
}

/// 8-wide contiguous `cftmdl_128`, reading `src` and writing `dst`.
#[target_feature(enable = "avx2")]
unsafe fn cftmdl_128_avx2(src: &[f32; FFT_SIZE], dst: &mut [f32; FFT_SIZE]) {
    // SAFETY: AVX2 is enabled by `#[target_feature]`; all offsets lie in 0..128.
    unsafe {
        let swap_sign = _mm256_load_ps(SWAP_SIGN_8.0.as_ptr());
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();

        // Block 0 (0..32): no twiddles.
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
            let wk1r_s2 = _mm256_load_ps(WK1R_S2_8.0.as_ptr());
            let wk1r_v = _mm256_set1_ps(0.707_106_769);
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
                _mm256_add_ps(
                    _mm256_moveldup_ps(u1),
                    _mm256_mul_ps(_mm256_movehdup_ps(u1), swap_sign),
                ),
            );
            _mm256_storeu_ps(dst_ptr.add(40), y1);
            let u3 = _mm256_sub_ps(x1, x3s);
            let u3_sum = _mm256_add_ps(
                _mm256_moveldup_ps(u3),
                _mm256_mul_ps(_mm256_movehdup_ps(u3), swap_sign),
            );
            let y3 = _mm256_mul_ps(wk1r_s2, swap_pairs_256(u3_sum));
            _mm256_storeu_ps(dst_ptr.add(56), y3);
        }

        // Block 2 (64..96): exact SSE2 twiddles (k1 = 2).
        {
            let wk2r = _mm256_set1_ps(0.707_106_769);
            let wk2i = _mm256_load_ps(WK1R_S2_8.0.as_ptr());
            let wk1r = _mm256_set1_ps(0.923_879_564);
            let wk1i = _mm256_mul_ps(_mm256_set1_ps(0.382_683_456), swap_sign);
            let wk3r = _mm256_set1_ps(0.382_683_456);
            let wk3i = _mm256_mul_ps(_mm256_set1_ps(0.923_879_564), swap_sign);

            let a0 = _mm256_loadu_ps(src_ptr.add(64));
            let a1 = _mm256_loadu_ps(src_ptr.add(72));
            let a2 = _mm256_loadu_ps(src_ptr.add(80));
            let a3 = _mm256_loadu_ps(src_ptr.add(88));
            let x0 = _mm256_add_ps(a0, a1);
            let x1 = _mm256_sub_ps(a0, a1);
            let x2 = _mm256_add_ps(a2, a3);
            let x3 = _mm256_sub_ps(a2, a3);
            let x3s = _mm256_mul_ps(swap_pairs_256(x3), swap_sign);

            _mm256_storeu_ps(dst_ptr.add(64), _mm256_add_ps(x0, x2));
            let d02 = _mm256_sub_ps(x0, x2);
            _mm256_storeu_ps(
                dst_ptr.add(80),
                twiddle_mul_256(d02, swap_pairs_256(d02), wk2r, wk2i),
            );
            let u1 = _mm256_add_ps(x1, x3s);
            _mm256_storeu_ps(
                dst_ptr.add(72),
                twiddle_mul_256(u1, swap_pairs_256(u1), wk1r, wk1i),
            );
            let u3 = _mm256_sub_ps(x1, x3s);
            _mm256_storeu_ps(
                dst_ptr.add(88),
                twiddle_mul_256(u3, swap_pairs_256(u3), wk3r, wk3i),
            );
        }

        // Block 3 (96..128): exact SSE2 twiddles (k1 = 2, second half).
        {
            let wk2r = _mm256_set1_ps(-0.707_106_769);
            let wk2i = _mm256_load_ps(WK1R_S2_8.0.as_ptr());
            let wk1r = _mm256_set1_ps(0.382_683_456);
            let wk1i = _mm256_mul_ps(_mm256_set1_ps(0.923_879_564), swap_sign);
            let wk3r = _mm256_set1_ps(-0.923_879_564);
            let wk3i = _mm256_mul_ps(_mm256_set1_ps(-0.382_683_456), swap_sign);

            let a0 = _mm256_loadu_ps(src_ptr.add(96));
            let a1 = _mm256_loadu_ps(src_ptr.add(104));
            let a2 = _mm256_loadu_ps(src_ptr.add(112));
            let a3 = _mm256_loadu_ps(src_ptr.add(120));
            let x0 = _mm256_add_ps(a0, a1);
            let x1 = _mm256_sub_ps(a0, a1);
            let x2 = _mm256_add_ps(a2, a3);
            let x3 = _mm256_sub_ps(a2, a3);
            let x3s = _mm256_mul_ps(swap_pairs_256(x3), swap_sign);

            _mm256_storeu_ps(dst_ptr.add(96), _mm256_add_ps(x0, x2));
            let d02 = _mm256_sub_ps(x0, x2);
            _mm256_storeu_ps(
                dst_ptr.add(112),
                twiddle_mul_256(d02, swap_pairs_256(d02), wk2r, wk2i),
            );
            let u1 = _mm256_add_ps(x1, x3s);
            _mm256_storeu_ps(
                dst_ptr.add(104),
                twiddle_mul_256(u1, swap_pairs_256(u1), wk1r, wk1i),
            );
            let u3 = _mm256_sub_ps(x1, x3s);
            _mm256_storeu_ps(
                dst_ptr.add(120),
                twiddle_mul_256(u3, swap_pairs_256(u3), wk3r, wk3i),
            );
        }
    }
}

/// 8-wide vectorized final radix-4 pass of forward `cftfsub_128`.
#[target_feature(enable = "avx2")]
unsafe fn cftfsub_128_final_avx2(a: &mut [f32; FFT_SIZE]) {
    // SAFETY: AVX2 is enabled; offsets j, j+32, j+64, j+96 for j in {0,8,16,24}
    // stay within 0..128.
    unsafe {
        let swap_sign = _mm256_load_ps(SWAP_SIGN_8.0.as_ptr());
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
    }
}

/// 8-wide vectorized final radix-4 pass of backward `cftbsub_128`.
#[target_feature(enable = "avx2")]
unsafe fn cftbsub_128_final_avx2(a: &mut [f32; FFT_SIZE]) {
    // SAFETY: AVX2 is enabled; offsets j, j+32, j+64, j+96 for j in {0,8,16,24}
    // stay within 0..128.
    unsafe {
        let conj_sign = _mm256_load_ps(CONJ_SIGN_8.0.as_ptr());
        let ptr = a.as_mut_ptr();
        for blk in 0..4_usize {
            let j = blk * 8;
            let a0 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(j)), conj_sign);
            let a1 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(j + 32)), conj_sign);
            let a2 = _mm256_loadu_ps(ptr.add(j + 64));
            let a3 = _mm256_loadu_ps(ptr.add(j + 96));

            // Notice: a0 = [r0, -i0], a1 = [r1, -i1]
            // x0 = a0 + a1 = [r0 + r1, -i0 - i1]
            // x1 = a0 - a1 = [r0 - r1, -i0 + i1]
            // x2 = a2 + a3 = [r2 + r3, i2 + i3]
            // x3 = a2 - a3 = [r2 - r3, i2 - i3]
            let x0 = _mm256_add_ps(a0, a1);
            let x1 = _mm256_sub_ps(a0, a1);
            let x2 = _mm256_add_ps(a2, a3);
            let x3 = _mm256_sub_ps(a2, a3);
            let x2c = _mm256_mul_ps(x2, conj_sign);
            let x3_swap = swap_pairs_256(x3);

            // a[j]  = [x0r + x2r, x0i - x2i] = x0 + x2c
            // a[j2] = [x0r - x2r, x0i + x2i] = x0 - x2c
            // a[j1] = [x1r - x3i, x1i - x3r] = x1 - x3_swap
            // a[j3] = [x1r + x3i, x1i + x3r] = x1 + x3_swap
            _mm256_storeu_ps(ptr.add(j), _mm256_add_ps(x0, x2c));
            _mm256_storeu_ps(ptr.add(j + 64), _mm256_sub_ps(x0, x2c));
            _mm256_storeu_ps(ptr.add(j + 32), _mm256_sub_ps(x1, x3_swap));
            _mm256_storeu_ps(ptr.add(j + 96), _mm256_add_ps(x1, x3_swap));
        }
    }
}

/// 8-wide vectorized `rftfsub_128` (7 x 8-wide = 28 complex pairs + 3 scalar tail pairs).
#[target_feature(enable = "avx2")]
unsafe fn rftfsub_128_avx2(a: &mut [f32; FFT_SIZE]) {
    // SAFETY: AVX2 is enabled; for blk in 0..7, j = 2 + blk*8 in 2..58 and
    // k_base = 120 - blk*8 in 72..120, all in 0..128.
    unsafe {
        let swap_sign = _mm256_load_ps(SWAP_SIGN_8.0.as_ptr());
        let conj_sign = _mm256_load_ps(CONJ_SIGN_8.0.as_ptr());
        let ptr = a.as_mut_ptr();
        let wkr_ptr = RFT_WKR_56.0.as_ptr();
        let wki_ptr = RFT_WKI_56.0.as_ptr();

        for blk in 0..7_usize {
            let j = 2 + blk * 8;
            let k_base = 120 - blk * 8;
            let w_off = blk * 8;

            let aj = _mm256_loadu_ps(ptr.add(j));
            let ak_raw = _mm256_loadu_ps(ptr.add(k_base));
            let ak = reverse_4_pairs_256(ak_raw);

            let x = _mm256_add_ps(aj, _mm256_mul_ps(ak, swap_sign));
            let wkr = _mm256_loadu_ps(wkr_ptr.add(w_off));
            let wki = _mm256_mul_ps(_mm256_loadu_ps(wki_ptr.add(w_off)), swap_sign);
            let y = twiddle_mul_256(x, swap_pairs_256(x), wkr, wki);

            _mm256_storeu_ps(ptr.add(j), _mm256_sub_ps(aj, y));
            let ak_new = _mm256_add_ps(ak, _mm256_mul_ps(y, conj_sign));
            _mm256_storeu_ps(ptr.add(k_base), reverse_4_pairs_256(ak_new));
        }
    }

    // Scalar tail: k = 29, 30, 31 (j = 58, 60, 62; pair = 70, 68, 66).
    for kk in 29..32_usize {
        let j = 2 * kk;
        let k = FFT_SIZE - j;
        let wkr = 0.5 - RDFT_W[64 - kk];
        let wki = RDFT_W[32 + kk];
        let xr = a[j] - a[k];
        let xi = a[j + 1] + a[k + 1];
        let yr = wkr * xr - wki * xi;
        let yi = wkr * xi + wki * xr;
        a[j] -= yr;
        a[j + 1] -= yi;
        a[k] += yr;
        a[k + 1] -= yi;
    }
}

/// 8-wide vectorized `rftbsub_128` (7 x 8-wide = 28 complex pairs + 3 scalar tail pairs).
#[target_feature(enable = "avx2")]
unsafe fn rftbsub_128_avx2(a: &mut [f32; FFT_SIZE]) {
    a[1] = -a[1];
    // SAFETY: AVX2 is enabled; all offsets lie in 0..128.
    unsafe {
        let swap_sign = _mm256_load_ps(SWAP_SIGN_8.0.as_ptr());
        let conj_sign = _mm256_load_ps(CONJ_SIGN_8.0.as_ptr());
        let ptr = a.as_mut_ptr();
        let wkr_ptr = RFT_WKR_56.0.as_ptr();
        let wki_ptr = RFT_WKI_56.0.as_ptr();

        for blk in 0..7_usize {
            let j = 2 + blk * 8;
            let k_base = 120 - blk * 8;
            let w_off = blk * 8;

            let aj = _mm256_loadu_ps(ptr.add(j));
            let ak_raw = _mm256_loadu_ps(ptr.add(k_base));
            let ak = reverse_4_pairs_256(ak_raw);

            let x = _mm256_add_ps(aj, _mm256_mul_ps(ak, swap_sign));
            let wkr = _mm256_loadu_ps(wkr_ptr.add(w_off));
            let wki = _mm256_mul_ps(_mm256_loadu_ps(wki_ptr.add(w_off)), conj_sign);
            let y = twiddle_mul_256(x, swap_pairs_256(x), wkr, wki);

            let aj_new = _mm256_mul_ps(_mm256_sub_ps(aj, y), conj_sign);
            let ak_new = _mm256_add_ps(_mm256_mul_ps(ak, conj_sign), y);
            _mm256_storeu_ps(ptr.add(j), aj_new);
            _mm256_storeu_ps(ptr.add(k_base), reverse_4_pairs_256(ak_new));
        }
    }

    for kk in 29..32_usize {
        let j = 2 * kk;
        let k = FFT_SIZE - j;
        let wkr = 0.5 - RDFT_W[64 - kk];
        let wki = RDFT_W[32 + kk];
        let xr = a[j] - a[k];
        let xi = a[j + 1] + a[k + 1];
        let yr = wkr * xr + wki * xi;
        let yi = wkr * xi - wki * xr;
        a[j] -= yr;
        a[j + 1] = yi - a[j + 1];
        a[k] += yr;
        a[k + 1] = yi - a[k + 1];
    }
    a[65] = -a[65];
}

/// Complete AVX2 128-point forward real FFT (0 ULP bit-exact with SSE2).
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn forward_avx2(a: &mut [f32; FFT_SIZE]) {
    let mut tmp = [0.0f32; FFT_SIZE];
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`.
    unsafe {
        bitrv_cft1st_128_avx2(a, &mut tmp);
        cftmdl_128_avx2(&tmp, a);
        cftfsub_128_final_avx2(a);
        rftfsub_128_avx2(a);
    }
    let xi = a[0] - a[1];
    a[0] += a[1];
    a[1] = xi;
}

/// Complete AVX2 128-point inverse real FFT (0 ULP bit-exact with SSE2).
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn inverse_avx2(a: &mut [f32; FFT_SIZE]) {
    let mut tmp = [0.0f32; FFT_SIZE];
    a[1] = 0.5 * (a[0] - a[1]);
    a[0] -= a[1];
    // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`.
    unsafe {
        rftbsub_128_avx2(a);
        bitrv_cft1st_128_avx2(a, &mut tmp);
        cftmdl_128_avx2(&tmp, a);
        cftbsub_128_final_avx2(a);
    }
}
