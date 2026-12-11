# Phase 1: VAD precision

Silero VAD, threshold 0.5, end-of-turn silence 300 ms, min speech 64 ms. Errors are VAD estimate minus ground truth.

| Noise | Clips with exactly one segment | Start error ms (median, max abs) | End error ms (median, max abs) | Detection delay ms (median) |
|---|---|---|---|---|
| clean | 5/5 | 8, 8 | 2, 110 | 72 |
| white noise, 20 dB SNR | 5/5 | -24, 24 | 60, 142 | 40 |
| white noise, 10 dB SNR | 4/5 | 2, 24 | 2, 110 | 66 |
| white noise, 5 dB SNR | 4/5 | 8, 8 | 66, 124 | 72 |

False speech starts on 10 s of noise only: σ=0.003: 0, σ=0.01: 0, σ=0.03: 0.
