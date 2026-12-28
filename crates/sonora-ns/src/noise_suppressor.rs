//! Top-level noise suppressor pipeline.
//!
//! Combines FFT analysis, noise estimation, speech probability estimation,
//! Wiener filtering, and overlap-add synthesis into a complete noise
//! suppression pipeline.
//!
//! C++ source: `webrtc/modules/audio_processing/ns/noise_suppressor.cc`

use crate::config::{
    FFT_SIZE, FFT_SIZE_BY_2_PLUS_1, NS_FRAME_SIZE, NsConfig, OVERLAP_SIZE, SuppressionLevel,
};
use crate::fast_math::sqrt_fast_approximation;
use crate::noise_estimator::NoiseEstimator;
use crate::ns_fft::NsFft;
use crate::speech_probability_estimator::{SignalAnalysis, SpeechProbabilityEstimator};
use crate::suppression_params::SuppressionParams;
use crate::wiener_filter::WienerFilter;

/// Minimum 16-bit PCM sample value as float.
const MIN_S16: f32 = -32768.0;
/// Maximum 16-bit PCM sample value as float.
const MAX_S16: f32 = 32767.0;

/// Hybrid Hanning + flat window for the filterbank (first half, 96 samples).
///
/// Applied to both ends of the 256-sample extended frame. The middle 65
/// samples (indices 96..=160) are left unwindowed (gain = 1.0).
const BLOCKS_160W256_FIRST_HALF: [f32; 96] = [
    0.00000000, 0.01636173, 0.03271908, 0.04906767, 0.06540313, 0.08172107, 0.09801714, 0.11428696,
    0.13052619, 0.14673047, 0.16289547, 0.17901686, 0.19509032, 0.21111155, 0.22707626, 0.24298018,
    0.25881905, 0.27458862, 0.29028468, 0.30590302, 0.32143947, 0.33688985, 0.35225005, 0.36751594,
    0.38268343, 0.39774847, 0.41270703, 0.42755509, 0.44228869, 0.45690388, 0.47139674, 0.48576339,
    0.50000000, 0.51410274, 0.52806785, 0.54189158, 0.55557023, 0.56910015, 0.58247770, 0.59569930,
    0.60876143, 0.62166057, 0.63439328, 0.64695615, 0.65934582, 0.67155895, 0.68359230, 0.69544264,
    0.70710678, 0.71858162, 0.72986407, 0.74095113, 0.75183981, 0.76252720, 0.77301045, 0.78328675,
    0.79335334, 0.80320753, 0.81284668, 0.82226822, 0.83146961, 0.84044840, 0.84920218, 0.85772861,
    0.86602540, 0.87409034, 0.88192126, 0.88951608, 0.89687274, 0.90398929, 0.91086382, 0.91749450,
    0.92387953, 0.93001722, 0.93590593, 0.94154407, 0.94693013, 0.95206268, 0.95694034, 0.96156180,
    0.96592583, 0.97003125, 0.97387698, 0.97746197, 0.98078528, 0.98384601, 0.98664333, 0.98917651,
    0.99144486, 0.99344778, 0.99518473, 0.99665524, 0.99785892, 0.99879546, 0.99946459, 0.99986614,
];

/// Apply the analysis/synthesis window to an extended frame.
fn apply_filterbank_window(x: &mut [f32; FFT_SIZE]) {
    for i in 0..OVERLAP_SIZE {
        x[i] *= BLOCKS_160W256_FIRST_HALF[i];
    }
    // x[96..=160] are left as-is (window = 1.0).
    // x[161..256] = 95 elements, window indices 95 down to 1 (k != 0 in C++).
    for i in 0..(FFT_SIZE - NS_FRAME_SIZE - 1) {
        x[NS_FRAME_SIZE + 1 + i] *= BLOCKS_160W256_FIRST_HALF[OVERLAP_SIZE - 1 - i];
    }
}

/// Form an extended frame by prepending old data.
fn form_extended_frame(
    frame: &[f32; NS_FRAME_SIZE],
    old_data: &mut [f32; FFT_SIZE - NS_FRAME_SIZE],
    extended_frame: &mut [f32; FFT_SIZE],
) {
    extended_frame[..old_data.len()].copy_from_slice(old_data);
    extended_frame[old_data.len()..].copy_from_slice(frame);
    old_data.copy_from_slice(&extended_frame[NS_FRAME_SIZE..]);
}

/// Overlap-and-add to produce an output frame.
fn overlap_and_add(
    extended_frame: &[f32; FFT_SIZE],
    overlap_memory: &mut [f32; OVERLAP_SIZE],
    output_frame: &mut [f32; NS_FRAME_SIZE],
) {
    for i in 0..OVERLAP_SIZE {
        output_frame[i] = overlap_memory[i] + extended_frame[i];
    }
    output_frame[OVERLAP_SIZE..].copy_from_slice(&extended_frame[OVERLAP_SIZE..NS_FRAME_SIZE]);
    overlap_memory.copy_from_slice(&extended_frame[NS_FRAME_SIZE..]);
}

/// Compute magnitude spectrum from FFT output.
fn compute_magnitude_spectrum(
    real: &[f32; FFT_SIZE],
    imag: &[f32; FFT_SIZE],
    signal_spectrum: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
) {
    signal_spectrum[0] = real[0].abs() + 1.0;
    signal_spectrum[FFT_SIZE_BY_2_PLUS_1 - 1] = real[FFT_SIZE_BY_2_PLUS_1 - 1].abs() + 1.0;

    for i in 1..FFT_SIZE_BY_2_PLUS_1 - 1 {
        signal_spectrum[i] = sqrt_fast_approximation(real[i] * real[i] + imag[i] * imag[i]) + 1.0;
    }
}

/// Compute prior and post SNR.
fn compute_snr(
    filter: &[f32; FFT_SIZE_BY_2_PLUS_1],
    prev_signal_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
    signal_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
    prev_noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
    noise_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
    prior_snr: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
    post_snr: &mut [f32; FFT_SIZE_BY_2_PLUS_1],
) {
    for i in 0..FFT_SIZE_BY_2_PLUS_1 {
        // Previous estimate: based on previous frame with gain filter.
        let prev_estimate = prev_signal_spectrum[i] / (prev_noise_spectrum[i] + 0.0001) * filter[i];
        // Post SNR.
        if signal_spectrum[i] > noise_spectrum[i] {
            post_snr[i] = signal_spectrum[i] / (noise_spectrum[i] + 0.0001) - 1.0;
        } else {
            post_snr[i] = 0.0;
        }
        // Directed decision estimate of the prior SNR.
        prior_snr[i] = 0.98 * prev_estimate + (1.0 - 0.98) * post_snr[i];
    }
}

/// Compute energy of an extended frame.
fn compute_energy(x: &[f32; FFT_SIZE]) -> f32 {
    let mut energy = 0.0f32;
    for v in x {
        energy += v * v;
    }
    energy
}

/// Delay an upper-band frame to match the band-0 filter-bank delay.
///
/// The delay equals `kFftSize - kNsFrameSize` (96 samples = `OVERLAP_SIZE`).
/// C++ source: `DelaySignal` in `noise_suppressor.cc`.
fn delay_signal(
    frame: &[f32; NS_FRAME_SIZE],
    delay_buffer: &mut [f32; OVERLAP_SIZE],
    delayed_frame: &mut [f32; NS_FRAME_SIZE],
) {
    // Number of samples taken from the current frame (160 - 96 = 64).
    const SAMPLES_FROM_FRAME: usize = NS_FRAME_SIZE - OVERLAP_SIZE;

    // First part: old data from delay buffer.
    delayed_frame[..OVERLAP_SIZE].copy_from_slice(delay_buffer);
    // Second part: beginning of current frame.
    delayed_frame[OVERLAP_SIZE..].copy_from_slice(&frame[..SAMPLES_FROM_FRAME]);
    // Store the tail of the current frame as the new delay buffer.
    delay_buffer.copy_from_slice(&frame[SAMPLES_FROM_FRAME..]);
}

/// Compute the gain to apply to upper frequency bands.
///
/// Based on the Wiener filter at the top of band 0, the speech probability,
/// and any change in signal spectrum between analyze and process (e.g. from
/// AEC suppression). Matches C++ `ComputeUpperBandsGain`.
fn compute_upper_band_gain(
    minimum_attenuating_gain: f32,
    filter: &[f32; FFT_SIZE_BY_2_PLUS_1],
    speech_probability: &[f32; FFT_SIZE_BY_2_PLUS_1],
    prev_analysis_signal_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
    signal_spectrum: &[f32; FFT_SIZE_BY_2_PLUS_1],
) -> f32 {
    // Average speech prob and filter gain over the top 32 bins of band 0.
    const NUM_AVG_BINS: usize = 32;
    const ONE_BY_NUM_AVG_BINS: f32 = 1.0 / NUM_AVG_BINS as f32;

    let mut avg_prob_speech = 0.0f32;
    let mut avg_filter_gain = 0.0f32;
    for i in (FFT_SIZE_BY_2_PLUS_1 - NUM_AVG_BINS - 1)..(FFT_SIZE_BY_2_PLUS_1 - 1) {
        avg_prob_speech += speech_probability[i];
        avg_filter_gain += filter[i];
    }
    avg_prob_speech *= ONE_BY_NUM_AVG_BINS;
    avg_filter_gain *= ONE_BY_NUM_AVG_BINS;

    // Scale speech probability by the spectrum change ratio (accounts for
    // suppression applied between analyze and process, e.g. by AEC).
    let sum_analysis_spectrum: f32 = prev_analysis_signal_spectrum.iter().sum();
    let sum_processing_spectrum: f32 = signal_spectrum.iter().sum();
    // The magnitude spectrum computation enforces strictly positive values.
    debug_assert!(sum_analysis_spectrum > 0.0);
    avg_prob_speech *= sum_processing_spectrum / sum_analysis_spectrum;

    // Compute gain based on speech probability.
    let mut gain = 0.5 * (1.0 + (2.0 * avg_prob_speech - 1.0).tanh());

    // Combine with low band filter gain.
    if avg_prob_speech >= 0.5 {
        gain = 0.25 * gain + 0.75 * avg_filter_gain;
    } else {
        gain = 0.5 * gain + 0.5 * avg_filter_gain;
    }

    // Clamp to [minimum_attenuating_gain, 1.0].
    gain.clamp(minimum_attenuating_gain, 1.0)
}

/// Per-channel processing state.
#[derive(Debug)]
struct ChannelState {
    speech_probability_estimator: SpeechProbabilityEstimator,
    wiener_filter: WienerFilter,
    noise_estimator: NoiseEstimator,
    prev_analysis_signal_spectrum: [f32; FFT_SIZE_BY_2_PLUS_1],
    analyze_analysis_memory: [f32; FFT_SIZE - NS_FRAME_SIZE],
    process_analysis_memory: [f32; OVERLAP_SIZE],
    process_synthesis_memory: [f32; OVERLAP_SIZE],
    /// Delay buffers for upper bands (one per upper band).
    process_delay_memory: Vec<[f32; OVERLAP_SIZE]>,
}

impl ChannelState {
    fn new(suppression_params: &'static SuppressionParams, num_bands: usize) -> Self {
        let num_delay_buffers = num_bands.saturating_sub(1);
        Self {
            speech_probability_estimator: SpeechProbabilityEstimator::default(),
            wiener_filter: WienerFilter::new(suppression_params),
            noise_estimator: NoiseEstimator::new(suppression_params),
            prev_analysis_signal_spectrum: [1.0; FFT_SIZE_BY_2_PLUS_1],
            analyze_analysis_memory: [0.0; FFT_SIZE - NS_FRAME_SIZE],
            process_analysis_memory: [0.0; OVERLAP_SIZE],
            process_synthesis_memory: [0.0; OVERLAP_SIZE],
            process_delay_memory: vec![[0.0; OVERLAP_SIZE]; num_delay_buffers],
        }
    }
}

/// Pre-allocated scratch buffers for FFT and filterbank operations.
///
/// Matches C++ `NoiseSuppressor::FilterBankState`. By storing these in the
/// struct instead of as stack locals, we avoid touching fresh stack pages
/// on every call (macOS ARM stack probes show up as `_os_alloc_slow`).
#[derive(Debug)]
struct FilterBankState {
    real: [f32; FFT_SIZE],
    imag: [f32; FFT_SIZE],
    extended_frame: [f32; FFT_SIZE],
    signal_spectrum: [f32; FFT_SIZE_BY_2_PLUS_1],
}

impl FilterBankState {
    fn new() -> Self {
        Self {
            real: [0.0; FFT_SIZE],
            imag: [0.0; FFT_SIZE],
            extended_frame: [0.0; FFT_SIZE],
            signal_spectrum: [0.0; FFT_SIZE_BY_2_PLUS_1],
        }
    }
}

/// Single-channel noise suppressor.
///
/// Processes 10ms frames (160 samples at 16kHz) using overlap-add
/// with a 256-point FFT. Call [`analyze()`](Self::analyze) before [`process()`](Self::process) for each frame.
///
/// When operating in multi-band mode (`num_bands > 1`), upper bands must be
/// processed separately via [`process_upper_band()`](NoiseSuppressor::process_upper_band)
/// after calling [`process`](NoiseSuppressor::process) on band 0. The upper
/// band gain is computed during `process` and can be retrieved via
/// [`upper_band_gain`](NoiseSuppressor::upper_band_gain).
///
/// # Example
///
/// ```
/// use sonora_ns::config::NsConfig;
/// use sonora_ns::noise_suppressor::NoiseSuppressor;
///
/// let mut ns = NoiseSuppressor::new(NsConfig::default());
/// let mut frame = [0.0f32; 160];
/// // ... fill frame with audio ...
/// ns.analyze(&frame);
/// ns.process(&mut frame);
/// ```
#[derive(Debug)]
pub struct NoiseSuppressor {
    num_analyzed_frames: i32,
    num_bands: usize,
    suppression_params: &'static SuppressionParams,
    fft: NsFft,
    channel: ChannelState,
    filter_bank_state: FilterBankState,
    /// Upper band gain computed during the most recent `process()` call.
    /// Only meaningful when `num_bands > 1`.
    cached_upper_band_gain: f32,
    /// Whether the capture output is consumed downstream. When `false`,
    /// `process()` still updates estimators but skips filtering and synthesis.
    capture_output_used: bool,
}

impl NoiseSuppressor {
    /// Create a new single-band noise suppressor with the given configuration.
    pub fn new(config: NsConfig) -> Self {
        let suppression_params = SuppressionParams::for_level(config.target_level);
        Self {
            num_analyzed_frames: -1,
            num_bands: 1,
            suppression_params,
            fft: NsFft::default(),
            channel: ChannelState::new(suppression_params, 1),
            filter_bank_state: FilterBankState::new(),
            cached_upper_band_gain: 1.0,
            capture_output_used: true,
        }
    }

    /// Create a noise suppressor for multi-band processing.
    ///
    /// `num_bands` is the number of frequency bands (1 for ≤16 kHz, 2 for
    /// 32 kHz, 3 for 48 kHz). When `num_bands > 1`, upper band delay
    /// buffers are allocated and [`upper_band_gain()`](Self::upper_band_gain) becomes meaningful
    /// after each [`process()`](Self::process) call.
    pub fn new_with_bands(config: NsConfig, num_bands: usize) -> Self {
        let suppression_params = SuppressionParams::for_level(config.target_level);
        Self {
            num_analyzed_frames: -1,
            num_bands,
            suppression_params,
            fft: NsFft::default(),
            channel: ChannelState::new(suppression_params, num_bands),
            filter_bank_state: FilterBankState::new(),
            cached_upper_band_gain: 1.0,
            capture_output_used: true,
        }
    }

    /// Notify the noise suppressor whether the capture output is used.
    ///
    /// When `false` (muted), [`process()`](Self::process) still updates the
    /// noise and Wiener filter estimators so state stays current, but skips
    /// applying the filter, inverse FFT, and overlap-add synthesis.
    pub fn set_capture_output_usage(&mut self, capture_output_used: bool) {
        self.capture_output_used = capture_output_used;
    }

    /// Returns whether the capture output is used, as last set by
    /// [`set_capture_output_usage()`](Self::set_capture_output_usage).
    pub fn is_capture_output_used(&self) -> bool {
        self.capture_output_used
    }

    /// Create a noise suppressor with the given suppression level.
    pub fn with_level(level: SuppressionLevel) -> Self {
        Self::new(NsConfig {
            target_level: level,
        })
    }

    /// Analyze a frame for noise estimation.
    ///
    /// This should be called before any echo cancellation or other processing,
    /// so the noise estimator sees the raw signal (not comfort noise).
    /// `frame` must have exactly [`NS_FRAME_SIZE`] (160) samples.
    pub fn analyze(&mut self, frame: &[f32; NS_FRAME_SIZE]) {
        let ch = &mut self.channel;

        // Prepare the noise estimator.
        ch.noise_estimator.prepare_analysis();

        // Check for zero frame.
        let energy = {
            let mut e = 0.0f32;
            for &v in ch.analyze_analysis_memory.iter() {
                e += v * v;
            }
            for &v in frame.iter() {
                e += v * v;
            }
            e
        };
        if energy == 0.0 {
            return;
        }

        // Increment analysis counter.
        self.num_analyzed_frames += 1;
        if self.num_analyzed_frames < 0 {
            self.num_analyzed_frames = 0;
        }

        // Use pre-allocated scratch buffers (avoids stack probe overhead).
        let fbs = &mut self.filter_bank_state;

        // Form extended frame and apply analysis window.
        form_extended_frame(
            frame,
            &mut ch.analyze_analysis_memory,
            &mut fbs.extended_frame,
        );
        apply_filterbank_window(&mut fbs.extended_frame);

        // Compute FFT and magnitude spectrum.
        self.fft
            .fft(&mut fbs.extended_frame, &mut fbs.real, &mut fbs.imag);

        compute_magnitude_spectrum(&fbs.real, &fbs.imag, &mut fbs.signal_spectrum);

        // Compute energies.
        let mut signal_energy = 0.0f32;
        for i in 0..FFT_SIZE_BY_2_PLUS_1 {
            signal_energy += fbs.real[i] * fbs.real[i] + fbs.imag[i] * fbs.imag[i];
        }
        signal_energy /= FFT_SIZE_BY_2_PLUS_1 as f32;

        let signal_spectral_sum: f32 = fbs.signal_spectrum.iter().sum();

        // Estimate noise spectra.
        ch.noise_estimator.pre_update(
            self.num_analyzed_frames,
            &fbs.signal_spectrum,
            signal_spectral_sum,
        );

        // Compute SNR.
        let mut post_snr = [0.0f32; FFT_SIZE_BY_2_PLUS_1];
        let mut prior_snr = [0.0f32; FFT_SIZE_BY_2_PLUS_1];
        compute_snr(
            ch.wiener_filter.filter(),
            &ch.prev_analysis_signal_spectrum,
            &fbs.signal_spectrum,
            ch.noise_estimator.prev_noise_spectrum(),
            ch.noise_estimator.noise_spectrum(),
            &mut prior_snr,
            &mut post_snr,
        );

        // Update speech probability.
        ch.speech_probability_estimator.update(&SignalAnalysis {
            num_analyzed_frames: self.num_analyzed_frames,
            prior_snr: &prior_snr,
            post_snr: &post_snr,
            conservative_noise_spectrum: ch.noise_estimator.conservative_noise_spectrum(),
            signal_spectrum: &fbs.signal_spectrum,
            signal_spectral_sum,
            signal_energy,
        });

        // Post-update noise estimator with speech probability.
        ch.noise_estimator.post_update(
            ch.speech_probability_estimator.probability(),
            &fbs.signal_spectrum,
        );

        // Store magnitude spectrum for the process step.
        ch.prev_analysis_signal_spectrum = fbs.signal_spectrum;
    }

    /// Apply noise suppression to the band-0 frame.
    ///
    /// `frame` must have exactly [`NS_FRAME_SIZE`] (160) samples.
    /// The frame is modified in-place with the suppressed output.
    ///
    /// When operating in multi-band mode, this also computes the upper band
    /// gain internally. After calling this, use [`upper_band_gain()`](Self::upper_band_gain) to
    /// retrieve the gain, and [`process_upper_band()`](Self::process_upper_band) to apply delay and
    /// gain to upper bands.
    pub fn process(&mut self, frame: &mut [f32; NS_FRAME_SIZE]) {
        let ch = &mut self.channel;
        let fbs = &mut self.filter_bank_state;

        // Form extended frame and apply analysis window.
        form_extended_frame(
            frame,
            &mut ch.process_analysis_memory,
            &mut fbs.extended_frame,
        );
        apply_filterbank_window(&mut fbs.extended_frame);

        let energy_before_filtering = compute_energy(&fbs.extended_frame);

        // FFT and magnitude spectrum.
        self.fft
            .fft(&mut fbs.extended_frame, &mut fbs.real, &mut fbs.imag);

        compute_magnitude_spectrum(&fbs.real, &fbs.imag, &mut fbs.signal_spectrum);

        // Update the Wiener filter.
        ch.wiener_filter.update(
            self.num_analyzed_frames,
            ch.noise_estimator.noise_spectrum(),
            ch.noise_estimator.prev_noise_spectrum(),
            ch.noise_estimator.parametric_noise_spectrum(),
            &fbs.signal_spectrum,
        );

        // Compute upper band gain before applying the filter (needs both
        // prev_analysis_signal_spectrum and the current signal_spectrum).
        if self.num_bands > 1 {
            self.cached_upper_band_gain = compute_upper_band_gain(
                self.suppression_params.minimum_attenuating_gain,
                ch.wiener_filter.filter(),
                ch.speech_probability_estimator.probability(),
                &ch.prev_analysis_signal_spectrum,
                &fbs.signal_spectrum,
            );
        }

        // Only apply the filter and run synthesis if the capture output is used
        // (matches C++ `NoiseSuppressor::Process`).
        if !self.capture_output_used {
            return;
        }

        // Apply the filter to the frequency domain.
        let filter = ch.wiener_filter.filter();

        for (i, &f) in filter.iter().enumerate() {
            fbs.real[i] *= f;
            fbs.imag[i] *= f;
        }

        // Inverse FFT.
        self.fft.ifft(&fbs.real, &fbs.imag, &mut fbs.extended_frame);

        let energy_after_filtering = compute_energy(&fbs.extended_frame);

        // Apply synthesis window.
        apply_filterbank_window(&mut fbs.extended_frame);

        // Compute overall gain adjustment.
        let gain_adjustment = ch.wiener_filter.compute_overall_scaling_factor(
            self.num_analyzed_frames,
            ch.speech_probability_estimator.prior_probability(),
            energy_before_filtering,
            energy_after_filtering,
        );

        // Apply gain adjustment.
        for v in fbs.extended_frame.iter_mut() {
            *v *= gain_adjustment;
        }

        // Overlap-and-add to produce the output frame.
        overlap_and_add(&fbs.extended_frame, &mut ch.process_synthesis_memory, frame);

        // Clamp output to valid range.
        for v in frame.iter_mut() {
            *v = v.clamp(MIN_S16, MAX_S16);
        }
    }

    /// Return the upper band gain computed during the most recent [`process()`](Self::process)
    /// call.
    ///
    /// Only meaningful when `num_bands > 1`. Returns 1.0 for single-band
    /// instances.
    pub fn upper_band_gain(&self) -> f32 {
        self.cached_upper_band_gain
    }

    /// Apply delay compensation and gain to a single upper band frame.
    ///
    /// `upper_band_index` is 0-based (band 1 → index 0, band 2 → index 1).
    /// `gain` is the (potentially multi-channel aggregated) upper band gain.
    ///
    /// The band is delayed by [`OVERLAP_SIZE`] samples to match the latency
    /// of the band-0 analysis/synthesis filter bank, then scaled by `gain`.
    pub fn process_upper_band(
        &mut self,
        frame: &mut [f32; NS_FRAME_SIZE],
        upper_band_index: usize,
        gain: f32,
    ) {
        debug_assert!(
            upper_band_index < self.channel.process_delay_memory.len(),
            "upper_band_index {} out of range (max {})",
            upper_band_index,
            self.channel.process_delay_memory.len()
        );

        let mut delayed_frame = [0.0f32; NS_FRAME_SIZE];
        delay_signal(
            frame,
            &mut self.channel.process_delay_memory[upper_band_index],
            &mut delayed_frame,
        );

        // Apply gain and write back.
        for j in 0..NS_FRAME_SIZE {
            frame[j] = gain * delayed_frame[j];
        }
    }

    /// Clamp all bands (including band 0) to `[-32768, 32767]`.
    ///
    /// Band 0 is already clamped by [`process()`](Self::process), so this is only needed for
    /// upper bands. Provided for completeness to match C++ which clamps all
    /// bands after upper band processing.
    pub fn clamp_frame(frame: &mut [f32; NS_FRAME_SIZE]) {
        for v in frame.iter_mut() {
            *v = v.clamp(MIN_S16, MAX_S16);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_creates_valid_instance() {
        let ns = NoiseSuppressor::new(NsConfig::default());
        assert_eq!(ns.num_analyzed_frames, -1);
    }

    #[test]
    fn with_level_creates_valid_instance() {
        let ns = NoiseSuppressor::with_level(SuppressionLevel::K18dB);
        assert_eq!(ns.num_analyzed_frames, -1);
    }

    #[test]
    fn analyze_zero_frame_skips_processing() {
        let mut ns = NoiseSuppressor::new(NsConfig::default());
        let frame = [0.0f32; NS_FRAME_SIZE];
        ns.analyze(&frame);
        // Frame counter should not increment for zero frames.
        assert_eq!(ns.num_analyzed_frames, -1);
    }

    #[test]
    fn analyze_nonzero_frame_increments_counter() {
        let mut ns = NoiseSuppressor::new(NsConfig::default());
        let mut frame = [0.0f32; NS_FRAME_SIZE];
        frame[0] = 1.0;
        ns.analyze(&frame);
        assert_eq!(ns.num_analyzed_frames, 0);
        ns.analyze(&frame);
        assert_eq!(ns.num_analyzed_frames, 1);
    }

    #[test]
    fn process_zero_frame_produces_near_zero() {
        let mut ns = NoiseSuppressor::new(NsConfig::default());
        let zero_frame = [0.0f32; NS_FRAME_SIZE];
        ns.analyze(&zero_frame);

        let mut output = [0.0f32; NS_FRAME_SIZE];
        ns.process(&mut output);

        let energy: f32 = output.iter().map(|&v| v * v).sum();
        assert!(
            energy < 1e-6,
            "zero input should produce near-zero output, got energy {energy}"
        );
    }

    #[test]
    fn process_produces_bounded_output() {
        let mut ns = NoiseSuppressor::new(NsConfig::default());

        // Feed several frames of noise.
        for _ in 0..100 {
            let mut frame = [0.0f32; NS_FRAME_SIZE];
            for (i, v) in frame.iter_mut().enumerate() {
                *v = (i as f32 * 0.1).sin() * 10000.0;
            }
            ns.analyze(&frame);
            ns.process(&mut frame);

            // All output samples should be in [-32768, 32767].
            for &v in &frame {
                assert!(
                    (-32768.0..=32767.0).contains(&v),
                    "output {v} out of bounds"
                );
            }
        }
    }

    #[test]
    fn noise_is_suppressed() {
        let mut ns = NoiseSuppressor::with_level(SuppressionLevel::K21dB);

        // Feed constant-level "noise" for many frames to let estimator converge.
        let mut total_input_energy = 0.0f32;
        let mut total_output_energy = 0.0f32;

        for i in 0..500 {
            let mut frame = [0.0f32; NS_FRAME_SIZE];
            // Pseudo-random noise pattern.
            for (j, v) in frame.iter_mut().enumerate() {
                let t = (i * NS_FRAME_SIZE + j) as f32;
                *v =
                    (t * 0.073).sin() * 100.0 + (t * 0.137).sin() * 50.0 + (t * 0.291).sin() * 25.0;
            }

            let input_energy: f32 = frame.iter().map(|&v| v * v).sum();
            total_input_energy += input_energy;

            ns.analyze(&frame);
            ns.process(&mut frame);

            let output_energy: f32 = frame.iter().map(|&v| v * v).sum();
            total_output_energy += output_energy;
        }

        // After convergence, output energy should be significantly less than input.
        let ratio = total_output_energy / total_input_energy;
        assert!(
            ratio < 0.8,
            "noise should be suppressed: output/input energy ratio = {ratio}"
        );
    }

    #[test]
    fn filterbank_window_shape() {
        let mut x = [1.0f32; FFT_SIZE];
        apply_filterbank_window(&mut x);

        // First 96 samples are the rising taper: x[i] == w[i].
        for i in 0..OVERLAP_SIZE {
            assert_eq!(x[i], BLOCKS_160W256_FIRST_HALF[i], "rising taper at {i}");
        }

        // Middle samples (96..161) should be 1.0 (unwindowed).
        for (i, &v) in x
            .iter()
            .enumerate()
            .take(NS_FRAME_SIZE + 1)
            .skip(OVERLAP_SIZE)
        {
            assert_eq!(v, 1.0, "middle sample {i} should be 1.0");
        }

        // Last 95 samples (161..256) are the falling taper: x[i] == w[k], k=95..1.
        // C++ loop: for (i = 161, k = 95; i < 256; ++i, --k)
        for (&x_i, &w) in x[NS_FRAME_SIZE + 1..]
            .iter()
            .zip(BLOCKS_160W256_FIRST_HALF.iter().rev())
        {
            assert!(
                (x_i - w).abs() < 1e-6,
                "falling taper mismatch: got {x_i}, expected {w}"
            );
        }
    }

    #[test]
    fn overlap_add_roundtrip() {
        let mut memory = [0.0f32; OVERLAP_SIZE];
        let extended = [1.0f32; FFT_SIZE];
        let mut output = [0.0f32; NS_FRAME_SIZE];

        overlap_and_add(&extended, &mut memory, &mut output);

        // First overlap region: 0 + 1 = 1.
        for &v in &output[..OVERLAP_SIZE] {
            assert_eq!(v, 1.0);
        }
        // Remaining: direct copy.
        for &v in &output[OVERLAP_SIZE..] {
            assert_eq!(v, 1.0);
        }
        // Memory should hold the tail.
        for &v in &memory {
            assert_eq!(v, 1.0);
        }
    }

    #[test]
    fn capture_output_unused_skips_synthesis_but_updates_estimators() {
        let mut ns = NoiseSuppressor::new(NsConfig::default());
        ns.set_capture_output_usage(false);

        let mut frame = [0.0f32; NS_FRAME_SIZE];
        for (i, s) in frame.iter_mut().enumerate() {
            *s = 500.0 * ((i as f32) * 0.25).sin();
        }
        let orig = frame;
        let initial_filter = *ns.channel.wiener_filter.filter();

        for _ in 0..10 {
            ns.analyze(&frame);
            ns.process(&mut frame);
            assert_eq!(frame, orig, "muted frame should not be modified");
            assert_eq!(
                ns.channel.process_synthesis_memory, [0.0; OVERLAP_SIZE],
                "synthesis memory must remain untouched while muted"
            );
        }

        assert_ne!(
            *ns.channel.wiener_filter.filter(),
            initial_filter,
            "Wiener filter must keep updating while muted"
        );

        // Re-enabling output resumes suppression immediately.
        ns.set_capture_output_usage(true);
        ns.analyze(&frame);
        ns.process(&mut frame);
        assert_ne!(frame, orig, "unmuted frame should be filtered");
    }
}
