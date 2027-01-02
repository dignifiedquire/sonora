# Upstream tracking

This file records how sonora relates to upstream WebRTC audio processing, and
what upstream has changed since sonora's reference point.

## Reference point

- Sonora and the C++ reference in `cpp/` are based on WebRTC M145
  (`branch-heads/7632`, `b47e68e696`, 2026-01-12).
- On top of M145 they carry 15 later upstream fixes and one prerequisite,
  picked on 2026-09-29 and listed in `cpp/NEWS`.
- PulseAudio's webrtc-audio-processing, the base of `cpp/`, is at `d0569cf`
  (2025-11-10) and has not changed since.

## Last check

| | Date | Upstream main |
|---|---|---|
| Current | 2026-11-30 | `fa2a9d1d1f` |
| Previous | 2026-09-29 | `8e4eb9d8d2` |

## Releases since M145

Dates are 2026 unless marked. "Audio commits" counts the commits on main
between one branch point and the next that touch `modules/audio_processing`,
`common_audio` or `api/audio`. "Picked" counts the commits sonora took.

| Milestone | Branch | Cut | Stable | Audio commits | Main audio changes | Picked |
|---|---|---|---|---|---|---|
| M146 | 7680 | 02-09 | 03-10 | 19 | AECm removed, comfort noise applied identically on all channels, adaptive capture mixing groundwork (off) | 3 |
| M147 | 7727 | 03-09 | 04-07 | 14 | AEC3 coarse/refined filter switching fix, multi-channel processing on by default, delay estimator fields in AecState | 3 |
| M148 | 7778 | 04-06 | 05-05 | 21 | Render buffer headroom fix, input volume controller max target -12 dB, runtime AEC3 suppressor config, ArrayView to `std::span` | 3 |
| M149 | 7827 | 05-04 | 06-02 | 10 | Four AEC3 kill-switch field trials removed | 4 |
| M150 | 7871 | 06-01 | 06-30 | 6 | Mono push resampler reinit, neural echo estimator tests | 0 |
| M151 | 7922 | 06-29 | 07-28 | 5 | Tests and build only | 0 |
| M152 | 7977 | 07-27 | 08-25 | 5 | Debug-dump parse checks, delayed init for the neural echo estimator | 0 |
| M153 | 8010 | 08-17 | 09-08 | 3 | Build and OWNERS only | 0 |
| M154 | 8037 | 08-31 | 09-22 | 1 | Clang findings | 0 |
| M155 | 8059 | 09-14 | 10-06 | 7 | AGC2 experimental level estimator (field trial) | 0 |
| M156 | 8078 | 09-28 | 10-20 | 20 | Echo metrics sentinel fix, two more AEC3 field trials removed, unused FFT and fixed-point code deleted | 3 |
| M157 | 8103 | 10-12 | 11-03 | 6 | Audio device stats API, test plumbing | 0 |
| M158 | 8127 | 10-26 | 11-17 | 7 | Fixed-point undefined-behaviour fixes, neural echo estimator thread priority (branch cherry-pick) | 0 |
| M159 | 8154 | 11-09 | 12-08 | 3 | Fixed-point saturation fix, audio device deprecation | 0 |
| M160 | | 11-30 | 2027-01-05 | 13 so far | Adaptive capture mixing on by default for stereo AEC, AEC3 initial-state field trials removed, FilterCore restructure | |

Chrome cut a milestone every four weeks up to M152, and every two weeks from
M153. M150 and M156 are extended-stable releases. The only audio cherry-pick on
any release branch since M145 is M158's neural echo estimator fix.

## Status

No upstream change from M146 to M159 alters the default output of the code
sonora ports. M160 is the first release that does, because of the adaptive
capture mixing. Sonora also deviates from upstream in ways that already applied
at M145. [PARITY.md](PARITY.md) lists them.

`cpp/` lacks only the fixed-point fixes from M158 and M159, which the Rust port
does not use.

Since M154, desktop Chrome (Windows, macOS and Linux) turns on AEC3's neural
residual echo estimator by default. Chrome downloads its model from Google
through Optimization Guide, and no license for the model is published. The
WebRTC library leaves the estimator off, and sonora does not port it. Sonora's
echo cancellation therefore matches WebRTC's default and Chrome up to M153, not
current desktop Chrome.

## Open items

1. Decide on adaptive capture mixing for stereo AEC (M160).
   - Upstream turned it on by default in `0b796a5634`, after two reverts.
     The field trial `WebRTC-ApmAdaptiveCaptureMixingForStereoKillSwitch`
     can turn it off until 2027-08-01.
   - Follow-up fixes: `e31e52aa5c`, `e4a4215db3` and `dc5c0350c4` fix
     AudioBuffer, and `aff5d6c3fe` adds an opt-in trial for mono.
   - Porting it needs the `capture_mixer` module (about 1,300 lines of C++)
     and its AudioBuffer integration (`7a98f9d363`, `e5fa3b7591`,
     `f30c9d1aaf`).
   - It adds a `DownmixMethod` variant and a `Pipeline` field. Neither type
     is `#[non_exhaustive]`, so this breaks the API.
   - Proposal: wait until it reaches a release branch, then port it together
     with the other API changes planned for 0.4.0.
2. Pick into `cpp/`, with no Rust change and no change in output:
   `0607c3f8a7` (AEC3 initial-state field trials), `c57e89c3dc` (FilterCore,
   same summation order) and `16f8e1215e` (redundant `std::nullopt`).
3. Optionally pick the fixed-point fixes `38985cc980` and `7b923bff80` into
   `cpp/`. `05b796d225` patches a file that `cpp/` does not build.

## Upstream bugs sonora shares

Sonora keeps upstream's behaviour, bugs included. These bugs are reported
upstream and stay open here until upstream fixes them. The fix is then picked
like any other upstream change.

| Upstream | Sonora | Bug | Status |
|---|---|---|---|
| [601005225](https://issues.webrtc.org/issues/601005225) | [#88](https://github.com/dignifiedquire/sonora/issues/88) | AEC3's delay estimate drifts to a false lag while a tone decays, so the next sound comes back as echo. The C++ reference in `cpp/` shows it in 44 % of the reporter's 480 test signals. | Open upstream, filed 2026-12-28. |

## Checked and not applicable

- `c81db0cd43` (mono push resampler reinit). Sonora's `PushResampler` has a
  fixed size and asserts that it does not change.
- AGC2 commits `b9eac311d1`, `72107b0541`, `34dcecc3a9` and `f5c91ed290`.
  They change the experimental speech level estimator, and sonora ports only
  the default one.
- `fe2da40be5` (16-channel cap). It is in the audio coding path.
- `63f7a75c2b` (linear AEC output flag). It changes a test tool.

## Next

- [x] Inventory every feature and config option of the latest upstream
      version against sonora, and mark each as ported, deliberately skipped
      or missing. See [PARITY.md](PARITY.md).

The next round fixes the deviations in PARITY.md, in the order below. Item
numbers refer to its list of output deviations. Each fix comes with a C++
comparison test strict enough to catch it.

- [ ] Make the C++ comparisons able to fail, as phase 1 of
      [TESTING.md](TESTING.md) describes.
- [ ] Extend the C++ test shim with the maximum processing rate, analog mic
      gain emulation, transparent mode and AGC2's adaptive digital
      controller. Without the last one, the comparison tests never run the
      RNN VAD.
- [ ] High-pass filter band (item 1), in #65.
- [ ] Transparent mode with stereo render (item 7), emulated mic gain
      (item 6) and the noise suppression analysis flag (item 5).
- [ ] Stereo noise suppression (item 2) and muted output (item 8). The
      comparison needs stereo input with different, non-white content in
      each channel.
- [ ] PostFilter at a 48 kHz processing rate (item 4).
- [ ] SIMD pffft (part of item 9). See the plan below.
- [ ] Linear AEC output, the stream-state queries, `AnalyzeReverseStream`
      and the C API fixes.
- [ ] Adaptive capture mixing (item 3).
- [ ] Give every part a ported or direct test, as phases 2 to 4 of
      [TESTING.md](TESTING.md) describe.

### SIMD pffft

The RNN VAD runs two 480-point and three 512-point FFTs per 10 ms frame.
With the scalar pffft, they take about a tenth of the pipeline when AGC2's
adaptive digital controller is on.

pffft.c compiles one set of radix passes for both `float` and a 4-lane
vector. About 500 more lines run only in the vector build: the real and
complex pre- and post-processing, the reordering and the convolution.

1. Make the Rust radix passes generic over a 4-lane type. Implement it for
   `f32`, the current scalar path, and for SSE and NEON vectors.
2. Port the vector-only code and its twiddle setup.
3. Use SSE on x86 and x86_64 and NEON on aarch64, chosen at compile time.
   Other targets keep the scalar path, as upstream does. 32-bit ARM stays
   scalar while its NEON intrinsics are unstable in Rust.
4. Keep the public API. The vector path needs real sizes divisible by 32
   and complex sizes divisible by 16, as upstream's wrapper requires.
   `Pffft::is_valid_fft_size` also accepts other sizes, such as a real 48,
   and those keep the scalar path.

Checks:

- A new test in sonora-bench compares forward, backward and convolution
  results with C++ pffft at sizes 480 and 512. Expect bit-exact results
  where the C++ compiler does not fuse multiply-adds.
- The scalar path's output does not change.
- `pitch_search_within_tolerance` passes, and upstream's
  `RnnVadProbabilityWithinTolerance` is ported. Its data, `samples.pcm` and
  `vad_prob.dat`, is already in sonora-agc2 but unused.
- The pipeline comparison runs with adaptive digital enabled.
- Benchmarks on arm64 and x86_64 show the gain: `pffft/forward_512`, at 1.14
  microseconds on Apple Silicon today, and a new pipeline benchmark with
  adaptive digital enabled.

Estimate: 3 to 5 days.

## How to repeat the check

In a checkout of https://webrtc.googlesource.com/src:

```sh
git fetch origin main 'refs/branch-heads/*:refs/remotes/origin/branch-heads/*'
git log <previous upstream main>..origin/main -- modules/audio_processing common_audio api/audio
```

Chromium's schedule maps milestones to WebRTC branches and dates:

- https://chromiumdash.appspot.com/fetch_milestones?only_branched=true
- https://chromiumdash.appspot.com/fetch_milestone_schedule?mstone=160

Chrome's default for the neural residual echo estimator is
`kWebRtcAudioNeuralResidualEchoEstimation` in `media/base/media_switches.cc`.

Check the status of each bug in "Upstream bugs sonora shares" at
https://issues.webrtc.org, and pick the fixes that have landed.
