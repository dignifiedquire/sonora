# Changelog

## 0.4.0

The version is 0.4.0 because of the breaking changes below. `sonora-aec3` and `sonora-agc2` take `SimdBackend` in their public API, so the `sonora-simd` change breaks them too. Code that uses only the `sonora` crate compiles unchanged, though the behaviour changes alter the output for some callers.

### Breaking changes

- `sonora-simd`: safe code could reach undefined behaviour in release builds through `SimdBackend` (#68, reported by Vlad George Iftode). The methods that take several slices are now `unsafe fn`, because their slices must have equal lengths; C++ checks that only in debug builds as well. `SimdBackend::Sse2` and `SimdBackend::Avx2` are now `#[non_exhaustive]`, so only `detect_backend()` and `available_backends()` create them, and code outside the crate matches them as `SimdBackend::Avx2 { .. }`. The generated code does not change.
- AEC3: `Filter::startup_linear_estimate_seconds` sets how many seconds of active render the linear filter needs after start before its echo estimate is used (#60 by zm2231). Upstream has no such setting, and the default, 0.4, is its fixed value. `Filter` gains a public field, so code that builds it as a struct literal without `..Default::default()` needs the new field.

### Behaviour changes

- High-pass filter: with echo cancellation or noise suppression enabled and `high_pass_filter` unset, the filter they require now runs on the full band, as upstream. It ran only on the lowest split band, so output at 32 and 48 kHz changes and now matches C++. In the 48 kHz echo cancellation comparison the largest difference from C++ drops from 0.16 to 3e-5.
- AGC2: the RNN voice activity detector smooths its log spectrum as upstream does, letting the smoothing floor fall by 1.5 per band. The floor never fell before, so the cepstral features came out nearly flat and speech probabilities differed from upstream's reference by up to 0.67. They now match it within 1.2e-6. This changes the output whenever `adaptive_digital` or `input_volume_controller` is enabled: with adaptive digital at 16 kHz, the applied gain differed from C++ by up to 0.7 dB.
- C API: `wap_process_stream_i16` and `wap_process_reverse_stream_i16` count a negative `src_len` or `dest_len` as zero samples, so they return `BadDataLength` where they read it as a huge length before. A stream config with more than 65535 channels returns `BadNumberChannels`, where 65537 channels used to wrap to mono (#79 by offlineartisan).
- Emulated mic gain: with `capture_level_adjustment.analog_mic_gain_emulation`, a change of the emulated level now counts as an input volume change, as upstream. AGC2 then resets its speech level estimator and saturation protector, and the echo canceller sees an echo path gain change. `set_stream_analog_level()` also clears the previous recommendation, so `recommended_stream_analog_level()` returns the set level until the next frame is processed (#80 by offlineartisan).
- AEC3 transparent mode: `TransparentModeType::Hmm` now also applies after stereo render is detected, as upstream's field trial does. AEC3 used to fall back to the legacy detector then, so output changes for callers using `Hmm` with stereo render (#81 by offlineartisan).
- Noise suppression: after `set_capture_output_used(false)`, noise suppression keeps updating its estimates but skips filtering, as upstream. Muted output is no longer filtered, so the first frames after unmuting change. A noise suppressor rebuilt while muted filters again, also as upstream (#82 by offlineartisan).
- Biquad filters on AArch64 and on x86 built with `fma`: the high-pass filter and the AEC3 decimator now fuse their recursion in the order clang compiles upstream's expression to. Each output waits on two fused operations instead of four, and the full pipeline is 9-16% faster on those targets. The output changes by small rounding amounts and stays about as close to C++ as before (#91).

## 0.3.0

The port now tracks M145 plus 15 later upstream WebRTC changes, up to M156. `cpp/NEWS` lists them. Three of them (multi-channel defaults, shared comfort noise, joint coarse/refined filter choice) were already in 0.2.0.

Code written for 0.2.0 compiles unchanged. The version is 0.3.0 because of the behaviour changes below, which change the output for some callers.

### Behaviour changes

- Input volume controller: the default config is now upstream's production config (upstream d9b92fe1bc). With `input_volume_controller` enabled, `recommended_stream_analog_level()` targets a speech level in [-50, -12] dBFS instead of [-30, -18] dBFS, updates the volume from the speech level at most once every 100 frames, and also lowers it when clipping is predicted. The controller does not modify samples itself, but its recommendation reaches the output whenever it is applied: through `capture_level_adjustment.analog_mic_gain_emulation`, or when the caller passes it back with `set_stream_analog_level()`, where each volume change resets AGC2's adaptive digital level estimate and, with the echo canceller enabled, signals an echo path gain change to AEC3. So the output changes for callers that apply the recommendation.
- Floating-point environment: like upstream, each `process_*` call now sets hardware flush-to-zero for its duration (MXCSR FTZ and DAZ on x86/x86_64 with SSE, FPCR.FZ on aarch64 with NEON). This targets the AEC3 slowdown on x86 while the render reference is silent (#34). Code that a call reaches, such as `tracing` subscribers and the global allocator, runs in that mode, and the output can differ by tiny amounts on near-silent input. Upstream sets the x86 bits only in clang builds, so on x86 a caller that replaces a GCC-built C++ library gets FTZ/DAZ where it had IEEE gradual underflow. Changing the floating-point environment is formally undefined behavior in Rust, and upstream's `DenormalDisabler`, nih-plug and the `no_denormals` crate also change it; sonora sets flush-to-zero only on the calling thread and restores that thread's setting after each call, but a thread started during a call can inherit flush-to-zero and keep it (on Linux, for example). Other targets do not flush and log "Denormal disabler unsupported" when the processor is built. The "Floating-point environment" section on `AudioProcessing` has the details.
- Arithmetic on targets without native FMA (#37): on x86/x86_64 without the `fma` target feature (including the default x86_64 target), i686, armv7, wasm32 and riscv64, the biquad filters, the three-band filter bank and fft4g now use the C++ expressions instead of `f32::mul_add`, which compiled to an `fmaf` library call there. The pipeline is 1.1-2.2x faster on default x86_64, and output differs from 0.2.0 by small rounding amounts on those targets, closer to C++. AArch64 and x86 built with `fma` are unchanged. New: `sonora_simd::NATIVE_FMA`; `sonora-fft` now depends on `sonora-simd`.

### Other changes

- `AudioProcessingBuilder::echo_canceller3_config` sets the AEC3 tuning (#47, building on #41 by Roman Ernst), like C++ `SetEchoCancellerConfig` without a multichannel config. The configuration also applies to multichannel render, and an invalid one is clamped to valid ranges with a warning. `EchoCanceller3Config` is re-exported from `sonora::config`.
- AGC2 no longer allocates in steady state (#47, building on #41 by Roman Ernst). `sonora-agc2` adds `Limiter::process_owned_signal`, `AdaptiveDigitalGainController::process_owned_frame`, `GainApplier::apply_gain_to_owned_signal` and `NoiseLevelEstimator::analyze_owned_frame`; the existing methods keep their signatures.
- Echo cancellation no longer allocates in steady state (#40, building on #39 by Roman Ernst): through the float and int16 APIs, with rate conversion, downmixing and stereo. `sonora-aec3` adds `FrameBlocker::insert_owned_sub_frame_and_extract_block`; the existing method keeps its signature.
- AEC3: ports the render buffer headroom fix for underruns (d460e60e19). Two further changes are internal and change no behaviour: the code that applies suppressor config updates (e10cd19640) is ported, but nothing in the port triggers it, and the code for three field-trial kill switches that the port never enabled is removed.

## 0.2.0

- `Pipeline::multi_channel_render` and `Pipeline::multi_channel_capture` now default to `true`, as upstream. This changes the output for callers with more than one render or capture channel.
- AEC3: with more than one capture channel, it applies the same comfort noise to all channels (upstream 297352a2fd) and chooses between the coarse and refined filter outputs once for all channels (upstream 573e746914), as upstream.
- AEC3: shrinking the adaptive FIR filter no longer panics (#15, fixes #14).
- `sonora-simd` builds for 32-bit Android (armv7, i686): its `cpufeatures` dependency is now limited to x86 and x86_64.
- C header: with C23, `WapDownmixMethod` and `WapNoiseSuppressionLevel` are declared as enums with an `int32_t` underlying type, as with C++.
- The `examples` feature uses cpal 0.18 and ringbuf 0.5.

## 0.1.0

Initial release. Pure Rust port of WebRTC Audio Processing (M145).

- Echo cancellation (AEC3) with SIMD acceleration (SSE2, AVX2, NEON)
- Noise suppression with multi-band Wiener filtering
- Automatic gain control (AGC2) with RNN-based voice activity detection
- High-pass filter for DC offset removal
- Resampling and channel conversion
- C API via cbindgen for FFI integration
- Float (deinterleaved) and i16 (interleaved) processing
