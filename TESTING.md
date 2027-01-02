# Test coverage against upstream

Every part of sonora should be checked against upstream WebRTC in at least one
of the three ways below. This file records which parts are checked today and
plans the rest. The audit compared sonora with the M145 unit tests in
`cpp/tests/unit` on 2026-11-30.

## Kinds of test

- **Ported test.** A Rust test checks the same property as an upstream unit
  test, with a comparable stimulus and an equally strict assertion. A port
  with a weaker stimulus or a looser tolerance counts as weaker.
- **Direct test.** A test in `crates/sonora-bench` runs the C++ code of the
  same part through `crates/sonora-sys` and compares the outputs. A
  full-pipeline comparison counts for the pipeline only, not for the parts
  inside it.
- **Upstream test run against sonora.** `cargo make cpp-validate` builds the
  C++ suite with the Rust backend. Only cases that build the APM without
  injected components reach sonora. They are in `audio_processing_unittest.cc`
  and `audio_processing_impl_unittest.cc`. Component tests, and every case that
  injects an echo detector or a mock, still test C++.

Data types, module lists and Rust-only helpers need no upstream test. Their own
tests and their callers' tests are enough.

## Status

| Area | Upstream cases | Ported | Weaker | Missing | Run against sonora | n/a |
|---|---|---|---|---|---|---|
| AEC3 | 233 | 63 | 25 | 80 | 0 | 65 |
| AGC2, with the RNN VAD and the input volume controller | 279 | 154 | 11 | 19 | 0 | 95 |
| APM level and C API | 193 | 61 | 1 | 13 | 28 | 90 |
| Common audio, FFT, noise suppression, SIMD | 150 | 21 | 7 | 10 | 0 | 112 |

- `aec3/vector_math_unittest.cc` (9 cases) is counted in both the AEC3 and the
  library rows.
- 35 of the 80 missing AEC3 cases only check that a wrong size panics.
- The 28 cases run against sonora are test definitions. With their
  parameters, they run about 160 times.
- Most n/a cases test code that sonora leaves out on purpose: GainController1
  (all 49 `agc_manager_direct` cases), AECM, AEC dumps, field trials, metrics,
  the neural residual echo estimator, and 11 upstream modules that only those
  features use. The others are disabled upstream, test DCHECKs, or test C++
  API shape.

Direct tests exist for the three-band filter bank, the high-pass filter, the
noise suppressor and the full pipeline. No internal part of AEC3 or AGC2 has
one.

## Tests that cannot fail

These tests pass whatever the code does, or reach little of the code they
name. Later fixes rely on them, so they come first.

| Test | Problem |
|---|---|
| `rust_cpp_pipeline_comparison`, `hmm_transparent_mode_matches_cpp` | No render signal, so AEC3 has no echo to cancel. Return codes are ignored. The tolerance is 0.2 on a 0.1-amplitude input; #65 lowers it to 1e-3, but the input stays echo-free. AGC2 runs without adaptive digital, so the RNN VAD never runs. |
| `ns_analyze_process_matches_cpp`, `ns_all_levels_match_cpp` | 20 frames of a sine, all inside the 50-frame startup phase. Code that starts after frames 50, 200 and 500 never runs against C++. |
| `saturation_zeros_gain` (coarse and refined filter gains) | One call, which the warm-up guard zeroes whether or not the capture saturates. |
| `gain_controller2_processes_multiple_frames`, the `filter_analyzer.rs` test | No assertion. |
| `set_ratio_changes_output`, `flush_resets_state` (sinc resampler) | The first asserts the lengths of buffers it allocated. The second passes when `flush` does nothing. |
| `VerifyGainAdjustment` port in `audio_samples_scaler.rs` | Allows `<= target + 1e-4` where upstream asserts `< target`, so an instant gain step passes. |
| SIMD tests of the matched filter and the adaptive FIR filter | One call instead of 1000. The matched filter test accepts an absolute error of about 30, and the FIR test a relative error of 1e-2 where upstream uses 1e-5. |
| Random generators in the AEC3 tests | Two say they match `webrtc::Random`, and neither does. Ported stimuli therefore differ from upstream's. |

## Plan

S is under 2 hours of work. M is half a day to a day.

### 1. Make the comparisons able to fail (about 3 days)

- [ ] Rebuild the pipeline comparisons. Feed render with echo to every
      configuration with the echo canceller, in mono and stereo, at 16, 32,
      44.1 and 48 kHz. Add a delay change during the run, one run through the
      i16 API, and AGC2 with adaptive digital. Assert return codes. Set each
      tolerance from measurements on macOS arm64 and Linux x86_64, as
      `STEREO_ECHO_TOL` does. M.
- [ ] Run the noise suppressor comparison for at least 1000 frames of
      changing input at all four levels (S). Then add the upper bands at 32
      and 48 kHz (M). This is the only check against upstream for
      `histograms.rs`, `noise_estimator.rs`, `noise_suppressor.rs`,
      `prior_signal_model.rs`, `prior_signal_model_estimator.rs`,
      `quantile_noise_estimator.rs`, `signal_model_estimator.rs`,
      `speech_probability_estimator.rs`, `suppression_params.rs` and
      `wiener_filter.rs`.
- [ ] Fix the other tests in the table above. S each.
- [ ] Port upstream's test helpers: `webrtc::Random`,
      `RandomizeSampleVector`, `DelayBuffer`, and a reader for upstream's PCM
      test files. S.

### 2. Infrastructure for direct tests (about 1 day)

- [ ] Extend `apply_config` in the shim, as the next round in
      [UPSTREAM.md](UPSTREAM.md) already requires, and add the analog level
      calls.
- [ ] Let sonora-bench reach internal Rust types. Most AEC3 types are
      `pub(crate)`. A cargo feature, off by default, can export them as
      `#[doc(hidden)]`, so normal builds gain no public API. M.

The C++ library exports its internal classes, so each direct test below adds
one handle to the shim in the style of `NsHandle`.

### 3. Direct tests (about 8 days)

These parts have no useful upstream test, or upstream's test is too loose to
pin the numbers.

| Part | C++ code | Compare | Size |
|---|---|---|---|
| `render_delay_controller.rs` | `BlockProcessor` | Delay per block, with capture delayed 0 to 4000 samples at 16, 32 and 48 kHz. Upstream disabled all six cases in 2019. | M |
| `filter_analyzer.rs` | `FilterAnalyzer`, `RenderDelayBuffer` | Filter delay, consistency, maximum echo path gain and adjusted filters per block | M |
| `echo_audibility.rs`, `stationarity_estimator.rs` | `EchoAudibility`, `RenderDelayBuffer` | Residual echo scaling and stationarity per block | M |
| `transparent_mode.rs` | `TransparentMode`, Legacy and HMM | `Active()` per block | S |
| `nearend_detector.rs` | `DominantNearendDetector`, `SubbandNearendDetector` | Near-end state per block | S |
| `gain_controller2.rs`, `input_volume_controller.rs` | `GainController2` | Output samples and recommended volume per frame, with adaptive digital and the input volume controller on | M |
| `limiter.rs` | `Limiter` | Output near and above full scale | S |
| `config.rs` (APM) | `AudioProcessing::Config{}` | Every default | M |
| `splitting_filter.rs` | `SplittingFilter`, two bands | Bands and synthesis at 32 kHz | M |
| `push_resampler.rs`, `push_sinc_resampler.rs`, `sinc_resampler.rs` | `PushResampler<float>`, `PushResampler<int16_t>` | Output for every rate pair, with 1, 2 and 8 channels | M |
| `pffft.rs` | `Pffft` | See "SIMD pffft" in [UPSTREAM.md](UPSTREAM.md). Unordered output is comparable only after the SIMD port. | M |
| `ooura_fft.rs`, with its SSE2 and NEON files | `OouraFft` | Forward and inverse on random input | S |
| `fft4g.rs` | `WebRtc_rdft` | Forward and inverse, sizes 4 to 1024 | S |

Optional: compare each sonora-simd kernel with upstream's kernel for the same
instruction set (M). That measures item 9 of [PARITY.md](PARITY.md) kernel by
kernel.

### 4. Ports (about 13 days)

AEC3, about 8 days. Convergence and delay estimation come first, because no
ported test checks them today.

- [ ] `subtractor.rs`: the 6 convergence and non-convergence cases (M).
- [ ] `coarse_filter_update_gain.rs`, `refined_filter_update_gain.rs`:
      convergence, decreasing gain and saturation (M, then S).
- [ ] `adaptive_fir_filter.rs`: `FilterAndAdapt` (M). SIMD tests at
      upstream's channel counts, partition counts and tolerance (S).
- [ ] `matched_filter.rs`: lag estimation, pre-echo, uncorrelated signals
      and low-level render (M). The shared SIMD test of `matched_filter/`
      at upstream's length and tolerance (S).
- [ ] `echo_path_delay_estimator.rs`: 3 cases (S).
- [ ] `aec_state.rs` (M); `erle_estimator.rs`, which also covers the
      fullband and subband estimators (M); `reverb_model_estimator.rs`, which
      also covers the decay and frequency response (S);
      `residual_echo_estimator.rs` (M); `signal_dependent_erle_estimator.rs`
      (S).
- [ ] `alignment_mixer.rs`, `render_signal_analyzer.rs`,
      `multi_channel_content_detector.rs`, `render_delay_buffer.rs`,
      `echo_remover.rs` and the config's `validate` (S each).
      `block_processor.rs` with an external delay (M).
- [ ] `echo_canceller3.rs`: a test seam for the block processor and the 6
      transport cases (M), the 4 stereo cases (S), and the
      `BlockDelayBuffer` grid (S).
- [ ] Optional: the 35 size panics, as `#[should_panic]` tests under
      `debug_assertions` (about 6 hours).

AGC2, about 2 days.

- [ ] `input_volume_controller.rs`: 14 cases, 4 of them with `agc_audio.pcm`
      (M).
- [ ] `gain_controller2.rs`: `CheckFinalGainWithAdaptiveDigitalController`
      with `near48_stereo.pcm` (S).
- [ ] `rnn_vad.rs`: `RnnVadProbabilityWithinTolerance`. Its data is already
      in sonora-agc2 (S).
- [ ] RNN VAD parts: golden vectors in `spectral_features_internal.rs`,
      averages in `spectral_features.rs`, the golden case and tolerance in
      `auto_correlation.rs`, `LpResidualPipelineBitExactness` in
      `lp_residual.rs`,
      `pitch_search_internal.rs` on every backend, and `vector_math.rs` at 4
      ULP (S each).
- [ ] `saturation_protector_buffer.rs`: 3 cases (S).

APM level and C API, about 2 days.

- [ ] `audio_processing_impl.rs`: echo detector statistics (S), echo path
      gain change and capture output usage (M), and the re-initialization
      trigger (S).
- [ ] `audio_buffer.rs` and `swap_queue.rs` (S each).
- [ ] Noise suppression with identical channels, at APM level (S).
- [ ] C API: a CI check that the committed header matches cbindgen's output
      (S), and a C program that includes the header and links the library
      (M).

Libraries, about 1.5 days.

- [ ] `cascaded_biquad_filter.rs`: 4 cases (S). `channel_buffer.rs`: 1 case
      (S).
- [ ] Sinc resamplers: chirp accuracy for upstream's 45 and 67 rate pairs
      (M), `ChunkedResample` and `Flush` (S).
- [ ] sonora-simd: `convolve_sinc` on every backend (S).
- [ ] `pffft.rs`: upstream's valid and invalid size lists (S).

### Total

About 25 days of work. Phases 1 and 2 and the pffft test overlap with the next
round in [UPSTREAM.md](UPSTREAM.md), which needs them for its deviation fixes.

## Parts already covered

- **AEC3:** `config_selector.rs`, `adaptive_fir_filter_erl.rs`,
  `vector_math.rs`, `fft_data.rs`, `aec3_fft.rs`, `decimator.rs`,
  `matched_filter_lag_aggregator.rs`, `block_framer.rs`, `frame_blocker.rs`,
  `api_call_jitter_metrics.rs`, `clockdrift_detector.rs`,
  `echo_path_variability.rs`, `moving_average.rs`, `erl_estimator.rs`,
  `suppression_filter.rs`, `suppression_gain.rs`,
  `comfort_noise_generator.rs`, `block_processor_metrics.rs`. Own tests
  suffice for `subtractor_output.rs`, `subtractor_output_analyzer.rs`,
  `render_buffer.rs`, `reverb_model.rs`, `common.rs` and `circular_buffer.rs`.
  `block.rs`, `block_buffer.rs`, `delay_estimate.rs`,
  `downsampled_render_buffer.rs`, `fft_buffer.rs`, `spectrum_buffer.rs`, the
  `cascaded_biquad_filter.rs` re-export and `lib.rs` need no test of their
  own. `render_delay_controller_metrics.rs` and `echo_remover_metrics.rs`
  produce nothing observable (see below).
- **AGC2:** `adaptive_digital_gain_controller.rs`, `biquad_filter.rs`,
  `clipping_predictor.rs`, `clipping_predictor_level_buffer.rs`,
  `fixed_digital_level_estimator.rs`, `gain_applier.rs`,
  `interpolated_gain_curve.rs`, `limiter_db_gain_curve.rs`,
  `noise_level_estimator.rs`, `saturation_protector.rs`,
  `speech_level_estimator.rs`, `vad_wrapper.rs`, and in the RNN VAD
  `fc_layer.rs`, `gru_layer.rs`, `features_extraction.rs`, `pitch_search.rs`,
  `ring_buffer.rs`, `rnn.rs`, `sequence_buffer.rs`,
  `symmetric_matrix_buffer.rs` and `activations.rs`. The constants in
  `common.rs` and `rnn_vad/common.rs` need no test of their own, and the
  `rnn_vad.rs` port in phase 4 guards `weights.rs`.
- **APM level:** `audio_processing.rs` (through the upstream suite),
  `audio_converter.rs`, `capture_levels_adjuster.rs`, `denormal_disabler.rs`,
  the four `echo_detector/` parts, `residual_echo_detector.rs`,
  `high_pass_filter.rs`, `rms_level.rs`, `three_band_filter_bank.rs`, and
  `submodule_states.rs` (own tests). `stats.rs`, `stream_config.rs`,
  `echo_detector.rs` and `lib.rs` need no test of their own.
- **Libraries:** `audio_util.rs`, `fast_math.rs`, `ns_fft.rs`,
  `signal_model.rs`, and the sonora-simd backends and `fallback.rs` apart from
  `convolve_sinc`. Each crate's `lib.rs` needs no test of its own.

The other sonora-ns parts are compared with C++ for the first 20 frames only.
Phase 1 extends that comparison.

## Found during the audit

- `MIN_LEVEL_DBFS` in sonora-agc2 is -90.309, and upstream's `kMinLevelDbfs`
  is -90.31. It shifts the saturation protector's initial peak by 0.001 dB.
- On aarch64, `pitch_search_within_tolerance` reads
  `pitch_lp_res_arm64.dat`, which the fork generated from its own C++ build.
  Upstream has no arm64 reference.
- Some state is written and never read: the counters in the AEC3 metrics
  structs and the capture RMS meters in `audio_processing_impl.rs`. Upstream
  feeds them to histograms, which sonora does not report.
- `dual_dot_product`, `multiply_accumulate`, `elementwise_min` and
  `elementwise_multiply` in sonora-simd have no callers outside the crate.
- sonora-agc2's `common.rs` copies three dB helpers from
  sonora-common-audio. Only the sonora-common-audio copies have ported tests.
- `ooura_fft.rs` checks for SSE2 on every call instead of using
  sonora-simd's backend detection.
