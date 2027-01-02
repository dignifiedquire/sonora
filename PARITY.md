# Upstream parity

This file compares sonora with upstream WebRTC audio processing, feature by
feature and module by module. It reflects upstream main `fa2a9d1d1f`
(2026-11-30). [UPSTREAM.md](UPSTREAM.md) tracks upstream releases and sync
items.

Statuses:

- **Ported**: same behaviour as upstream.
- **Ported with deviation**: present, but behaves differently. The notes say
  how.
- **Deliberately skipped**: left out on purpose.
- **Field-trial only**: upstream reaches it only through a field trial. Sonora
  has no field-trial mechanism.
- **Missing**: not ported and not documented as skipped.

## Summary

Every module the processing pipeline needs is ported, with no stubs. Sonora
leaves out GainController1 (legacy AGC1), the PostFilter, the CaptureMixer, AEC
dumps, data dumps, telemetry histograms and the neural residual echo estimator.

These deviations change audio output, ordered by how many configurations they
reach:

1. **High-pass filter band.** With echo cancellation or noise suppression on
   and `high_pass_filter` unset, upstream still filters the full band, because
   `apply_in_full_band` defaults to true. Sonora filters only the lowest band.
   This changes output at 32 and 48 kHz
   (`crates/sonora/src/audio_processing_impl.rs:1277`).
2. **Multi-channel noise suppression.** Upstream applies one Wiener filter to
   all channels, the per-bin minimum of the channels' filters, and shares the
   silent-frame check. Sonora runs an independent suppressor per channel and
   shares only the upper-band gain (`audio_processing_impl.rs:1365`). This
   changes stereo capture with echo cancellation and noise suppression on.
3. **Adaptive capture mixing.** Upstream turned it on by default for stereo
   echo cancellation in `0b796a5634` (M160). Sonora does not have it.
4. **PostFilter.** Upstream removes content above 19.5 kHz when echo
   cancellation runs at a 48 kHz processing rate. Sonora has no PostFilter, so
   it differs when `maximum_internal_processing_rate` is `Rate48kHz`.
5. **Noise suppression analysis with `analyze_linear_aec_output_when_available`.**
   Sonora cannot export the linear AEC output. When the flag is true, it
   analyses the signal after echo cancellation. Upstream analyses the signal
   before it.
6. **Emulated mic gain.** Fixed in #80. A change of the emulated analog level
   counts as an input volume change, as upstream.
7. **Transparent mode.** Fixed in #81. `TransparentModeType::Hmm` also applies
   to the multichannel AEC3 configuration, as upstream's field trial does.
8. **Muted output.** Fixed in #82. Noise suppression skips filtering while the
   capture output is unused, as upstream.
9. **Numerics.** The RNN VAD's pffft is scalar where upstream uses SSE or NEON.
   Some AVX2 and NEON kernels place fused multiply-adds differently from
   upstream. 32-bit ARM runs scalar code. These cause rounding differences
   only.

The C++ comparison tests miss items 1, 2 and 4. They use a pipeline tolerance
of 0.2 and a low-frequency test signal (`crates/sonora-bench/tests/cpp_comparison.rs:34`).

## Pipeline and API

| Feature | Status | Notes |
|---|---|---|
| `pipeline.maximum_internal_processing_rate` (32 kHz) | Ported | An enum. |
| `multi_channel_render`, `multi_channel_capture` (true) | Ported | |
| `capture_downmix_method` (average) | Ported | |
| Adaptive capture mixing: `DownmixMethod::kAdaptive`, `capture_downmix_method_stereo_aec`, `capture_mixer/` | Missing | Default upstream since M160. See UPSTREAM.md. |
| Adaptive downmix of stereo to mono | Field-trial only | `WebRTC-ApmAdaptiveCaptureDownmixing` |
| `pre_amplifier`, `capture_level_adjustment` | Ported | Emulated mic gain matches upstream. Summary item 6, fixed in #80. |
| `high_pass_filter` | Ported with deviation | Band choice when unset, summary item 1. |
| `echo_canceller`, `enforce_high_pass_filtering` | Ported | `mobile_mode` was removed upstream. |
| `export_linear_aec_output`, `GetLinearAecOutput` | Missing | AEC3 fills the linear output internally but nothing exposes it. |
| `noise_suppression` levels (6, 12, 18, 21 dB) | Ported | |
| `transient_suppression` flag | Missing | Has no effect upstream. |
| `gain_controller1`, compression gain runtime setting | Deliberately skipped | Recorded only in `cpp/webrtc/modules/audio_processing/rust_audio_processing.h`. |
| `gain_controller2` | Ported | All defaults match. |
| PostFilter | Missing | Summary item 4. |
| `ProcessStream`, `ProcessReverseStream` (i16 and f32) | Ported | |
| `AnalyzeReverseStream` | Missing | Exists privately. |
| `num_input_channels` and the other stream-state queries, `proc_split_sample_rate_hz` | Missing | Exist privately. `proc_sample_rate_hz` is public. |
| `set_output_will_be_muted` | Ported | `set_capture_output_used`, applied on the next frame. Summary item 8, fixed in #82. |
| `set_stream_analog_level`, `recommended_stream_analog_level` | Ported | Setting a level clears the previous recommendation, as upstream, since #80. |
| `set_stream_delay_ms` | Ported | |
| `set_stream_key_pressed` | Missing | Upstream only records it in AEC dumps. |
| AEC dump | Deliberately skipped | Same record as `gain_controller1`. |
| `AudioProcessingStats` (8 fields) | Ported | |
| Runtime settings for gains, playout volume and device, capture output | Ported | One method per setting. The queue is unbounded. |
| Custom render setting, `CustomProcessing`, `CustomAudioAnalyzer`, `EchoControlFactory` | Missing | No injection points. |
| Builder: echo canceller config | Ported with deviation | One config for mono and multichannel, noted in CHANGELOG 0.3.0. |
| Builder: echo detector | Ported with deviation | Built-in detector only. |
| Builder: neural residual echo estimator | Deliberately skipped | `crates/sonora-aec3/README.md` |
| Concurrent capture and render | Ported with deviation | `&mut self`, so the caller serializes calls. |

## Echo cancellation (AEC3)

`EchoCanceller3Config` matches upstream field by field, including defaults,
`Validate()` and the default multichannel config, and adds one field. Upstream
has not changed the header since M145. Every AEC3 module is ported.

| Feature | Status | Notes |
|---|---|---|
| Config, validation, multichannel default | Ported | |
| `transparent_mode` (sonora only, replaces a field trial) | Ported | Applies to mono and multichannel render, as the field trial does. Summary item 7, fixed in #81. |
| `filter.startup_linear_estimate_seconds` (sonora only) | Ported | Upstream hard-codes the 0.4 s default (#60). |
| Stereo detection and config switching | Ported | |
| Render high-pass filter, capture delay, saturation detection | Ported | |
| Metrics: ERL, ERLE, delay | Ported | |
| Audio buffer delay, external delay estimator, capture output usage | Ported | |
| About 40 config overrides in `AdjustConfig` | Field-trial only | Most are config fields, so a caller can set them directly. |
| Low early and late reflection gains, two kill switches, ERLE onset compensation | Field-trial only | No config field reaches them. |
| Neural residual echo estimator | Deliberately skipped | `crates/sonora-aec3/README.md` |
| `EchoControl` interface and factory | Missing | |
| Histograms and data dumps | Missing | Telemetry only. |
| `delay.log_warning_on_delay_changes` | Ported with deviation | The field exists but has no effect. |

## Gain control

| Feature | Status | Notes |
|---|---|---|
| AGC2 config and defaults (adaptive digital, fixed digital) | Ported | |
| Input volume controller, 11 parameters, with clipping predictor | Ported | Includes the -12 dBFS target from `d9b92fe1bc`. |
| AGC2 config validation | Ported | An invalid config disables AGC2, as upstream. |
| RNN VAD | Ported | Rounding differs on aarch64, summary item 9. |
| Experimental speech level estimator | Field-trial only | Documented in `crates/sonora-agc2/src/speech_level_estimator.rs`. |
| AGC2 SIMD kill switches | Field-trial only | |
| Histograms and input volume stats reporter | Missing | Telemetry only. |
| GainController1 (AGC1) | Deliberately skipped | See the pipeline table. |

## Noise suppression

| Feature | Status | Notes |
|---|---|---|
| Suppression levels and parameters | Ported | |
| Single-channel suppressor | Ported | Upstream has no SIMD here. |
| Multi-channel suppression | Ported with deviation | Summary item 2. |
| Skipping work while output is unused | Ported | Summary item 8, fixed in #82. |
| `analyze_linear_aec_output_when_available` | Ported with deviation | Summary item 5. |

## Shared code, FFTs and SIMD

Every `common_audio` part the ported pipeline needs is ported: audio utilities,
channel buffers, the sinc and push resamplers, the QMF splitting filter, the
three-band filter bank, cascaded biquads and the RNNoise weights. Sonora skips
the fixed-point signal processing library, the GMM VAD and the fixed-point
resampler, which only AGC1 uses.

| Component | Status | Notes |
|---|---|---|
| Ooura FFT (AEC3, 128 points) | Ported | SSE2 and NEON. Upstream also has MIPS. |
| Ooura `fft4g` (noise suppression) | Ported | |
| pffft (RNN VAD) | Ported with deviation | Scalar only (`crates/sonora-fft/src/pffft.rs`). Upstream uses SSE or NEON. |
| Denormal handling | Ported with deviation | x86 and aarch64 only. Upstream also covers 32-bit ARM. |

| Kernel | Upstream | Sonora |
|---|---|---|
| AEC3 adaptive filter, ERL, matched filter, square root | SSE2, AVX2, NEON | SSE2, AVX2, NEON. Some AVX2 kernels fuse where upstream does not, and the reverse. |
| AEC3 spectrum (`FftData`) | SSE2, AVX2 | SSE2, AVX2, NEON |
| RNN VAD dot product | SSE2, AVX2, NEON | SSE2, AVX2, NEON. NEON is unfused in sonora and fused upstream. |
| Sinc resampler | SSE, AVX2, NEON | SSE2, AVX2, NEON |

Dispatch differs in three ways:

- Sonora enables NEON only on aarch64. Upstream also uses it on 32-bit ARM.
- Sonora selects AVX2 only when the CPU has FMA too. Upstream AEC3 checks AVX2
  alone, although its AVX2 code uses FMA.
- Sonora has no WASM SIMD backend.

## C API

`sonora-ffi` exposes 23 functions: lifecycle, config, initialization, i16 and
f32 processing in both directions, six runtime setters, analog level, stream
delay, statistics and version.

- It does not expose the echo detector, so residual echo statistics are always
  absent in C.
- It does not expose `EchoCanceller3Config`, `transparent_mode` or
  `proc_sample_rate_hz`.
- The f32 functions reject more than 8 channels with `WapError::NullPointer`.
  The i16 functions have no limit.
- It drops `apply_in_full_band` when the high-pass filter is disabled, which
  feeds summary item 1.

## Method

Four read-only reviews compared the code at upstream `fa2a9d1d1f` with sonora,
one each for the pipeline and API, AEC3, gain control with noise suppression,
and shared code with SIMD. Each deviation that changes output was then checked
against the source on both sides. No build or measurement was made, so the size
of each output difference is unknown.
