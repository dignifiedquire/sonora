//! RNN-based Voice Activity Detector for AGC2.
//!
//! A neural network-based VAD that uses spectral features and pitch
//! analysis to estimate speech probability. Operates at 24kHz internally.

pub(crate) mod activations;
pub(crate) mod auto_correlation;
pub(crate) mod common;
pub(crate) mod fc_layer;
pub(crate) mod features_extraction;
pub(crate) mod gru_layer;
pub(crate) mod lp_residual;
pub(crate) mod pitch_search;
pub(crate) mod pitch_search_internal;
pub(crate) mod ring_buffer;
pub(crate) mod rnn;
pub(crate) mod sequence_buffer;
pub(crate) mod spectral_features;
pub(crate) mod spectral_features_internal;
pub(crate) mod symmetric_matrix_buffer;
pub(crate) mod vector_math;
pub(crate) mod weights;

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use sonora_common_audio::push_sinc_resampler::PushSincResampler;

    use super::common::{FRAME_SIZE_10MS_24K_HZ, FeatureVector};
    use super::features_extraction::FeaturesExtractor;
    use super::rnn::RnnVad;

    const FRAME_SIZE_10MS_48K_HZ: usize = 480;

    fn read_resource(name: &str) -> Vec<u8> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/resources/rnn_vad")
            .join(name);
        fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    #[test]
    fn rnn_vad_probability_within_tolerance() {
        let samples: Vec<f32> = read_resource("samples.pcm")
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes(*b)))
            .collect();
        let expected: Vec<f32> = read_resource("vad_prob.dat")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let (frames, _) = samples.as_chunks::<FRAME_SIZE_10MS_48K_HZ>();
        assert_eq!(frames.len(), expected.len());

        for backend in sonora_simd::available_backends() {
            let mut decimator =
                PushSincResampler::new(FRAME_SIZE_10MS_48K_HZ, FRAME_SIZE_10MS_24K_HZ);
            let mut features_extractor = FeaturesExtractor::new(backend);
            let mut rnn_vad = RnnVad::new(backend);
            let mut samples_24k = [0.0; FRAME_SIZE_10MS_24K_HZ];
            let mut feature_vector = FeatureVector::default();
            let mut cumulative_error = 0.0;
            for (i, (frame, expected)) in frames.iter().zip(&expected).enumerate() {
                decimator.resample(frame, &mut samples_24k);
                let is_silence = features_extractor
                    .check_silence_compute_features(&samples_24k, &mut feature_vector);
                let probability = rnn_vad.compute_vad_probability(&feature_vector, is_silence);
                let error = (probability - expected).abs();
                assert!(
                    error <= 1e-3,
                    "{backend:?} frame {i}: {probability}, expected {expected}"
                );
                cumulative_error += error;
            }
            let mean_error = cumulative_error / expected.len() as f32;
            assert!(mean_error < 1e-4, "{backend:?}: mean error {mean_error}");
        }
    }
}
