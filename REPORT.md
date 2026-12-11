# Report: real-time multimodal voice agent

> **To finish before submitting:** sections marked **[RUN]** need numbers from the real backends. Run the commands in each section and paste the tables from `results/`. Everything else already holds measured or final content.

## 1. Summary

A modular streaming pipeline (Silero VAD → Deepgram STT → frame filter → Gemini Flash → sentence chunker → Deepgram Aura TTS) built on one WebSocket and an asyncio event bus.

| Target | Result |
|---|---|
| TTFAB < 500 ms after end of speech | **[RUN]** p50 … ms, p95 … ms over … turns |
| Barge-in cancel < 150 ms | **[RUN]** server cancel p95 … ms; client flush p95 … ms |
| Visual-verbal accuracy | **[RUN]** …/… answers correct |
| Fewer frames without losing information | 18 → 3 images per turn (−83%); accuracy **[RUN]** |

## 2. Design

The README has the architecture diagram, event contract and turn states. The main decisions:

| Decision | Why |
|---|---|
| WebSocket, not WebRTC | One connection carries audio, frames and control. Simpler to make robust in the time available; latency is equal on localhost and similar on a good network. |
| Own VAD on the server (Silero) | The turn boundary starts the TTFAB clock, so it must be measured, tunable and testable offline. Provider endpointing is a black box. |
| Deepgram `Finalize` at speech end | Returns the last words immediately instead of waiting for the provider's silence timer. |
| Sentence-level pipelining | TTS starts on the first sentence while the VLM is still generating. The first piece is released early (≥ 24 chars, or a clause break). |
| Frame change filter + max 3 images | Keeps VLM prompt tokens and upload size low without losing what changed during the turn. |
| Event bus + adapters with mocks | Ingest, inference and rendering are decoupled. Any provider can be swapped. Tests and benchmarks run with no keys. |
| Turn id on every audio frame | The client drops late audio from a cancelled turn without a round trip. |

### Latency budget (target)

| Stage | Budget ms | Measured p50 **[RUN]** |
|---|---|---|
| ASR finalize | 100 | |
| Frame select + encode | 10 | |
| VLM first token | 250 | |
| First sentence complete | +60 | |
| TTS first byte | +100 | |
| **TTFAB** | **< 500** | |

The VAD adds a fixed 300 ms of silence before the clock starts. The budget follows the challenge's definition (from the moment the user finishes an utterance, which the VAD decides). Section 5 reports both views.

## 3. Phase 1: ingestion and VAD

Audio: 16 kHz Int16 PCM in 20 ms binary frames from an AudioWorklet. Frames: 2 fps JPEG, 512 px, base64 in JSON. VAD: Silero v5 ONNX on 32 ms windows; start after 64 ms ≥ 0.5, end after 300 ms < 0.35.

Measured with `python -m bench.vad_eval` against energy-based ground truth on 5 clips, clean and with white noise:

| Noise | Clips with exactly one segment | Start error ms (median, max abs) | End error ms (median, max abs) | Detection delay ms (median) |
|---|---|---|---|---|
| clean | 5/5 | 8, 8 | 2, 110 | 72 |
| white noise, 20 dB SNR | 5/5 | −24, 24 | 60, 142 | 40 |
| white noise, 10 dB SNR | 4/5 | 2, 24 | 2, 110 | 66 |
| white noise, 5 dB SNR | 4/5 | 8, 8 | 66, 124 | 72 |

There were no false starts on 10 s of noise-only input at three noise levels. At 10 and 5 dB SNR, one clip was split into two turns at a mid-sentence pause. A longer `VAD_SILENCE_MS` fixes that but adds the same amount to every response. 300 ms is the chosen trade-off.

## 4. Phase 2: visual buffering

Method: 24×24 colour thumbnails, mean absolute difference against the last keyframe, threshold 6. Sensor noise measures about 0.1 and a card change 11–14. Colour is needed because a red and a blue card can have the same grayscale brightness. An earlier grayscale version merged them.

**[RUN]** `VLM_BACKEND=real python -m bench.ablation_vision`. The image counts and sizes below are final; prompt tokens, first-token time and accuracy come from that run.

| Policy | Images sent | Image KB | Prompt tokens | First token ms | Accuracy: now | Accuracy: history |
|---|---|---|---|---|---|---|
| all frames (10 s) | 18 | 135 | | | | |
| filtered (ours) | 3 | 22.5 | | | | |
| latest only | 1 | 7.9 | | | | |

"History" asks about the first card shown, which only a policy that keeps earlier keyframes can answer.

## 5. Phase 3: pipelined TTFAB

**[RUN]** `python -m bench.run_bench --runs 5 --pace 13`, then `python -m bench.report results/bench-*.jsonl`. Paste `results/summary.md` here and add `results/waterfall.png`.

Hardware and network for the run: **[fill: laptop CPU, RAM, OS, network type, location]**.

## 6. Phase 4: barge-in

**[RUN]** `python -m bench.run_bench --runs 2 --barge-in --pace 13`. Paste the barge-in table from `results/summary.md`.

Three numbers are reported:

- **server cancel**: VAD detection → turn task cancelled.
- **flush ack**: detection → client confirms its player is empty. This includes one network round trip.
- **onset → stop**: from the user's first spoken sample to the client receiving `cancel`. This includes the 96 ms of speech the VAD needs to be sure.

## 7. Related work

End-to-end speech models reach lower latency by training one model for the whole loop:

- [Moshi](https://arxiv.org/abs/2410.00037) (Kyutai) is full-duplex with about 200 ms in practice on an L4 GPU.
- [LLaMA-Omni](https://proceedings.iclr.cc/paper_files/paper/2025/hash/90d1fc07f46e31387978b88e7e057a31-Abstract-Conference.html) (ICLR 2025) reports 236 ms.
- [VITA-1.5](https://arxiv.org/abs/2501.01957) (NeurIPS 2025) adds vision and drops the separate ASR and TTS modules.

[VideoLLM-online](https://arxiv.org/abs/2406.11816) (CVPR 2024) handles streaming video frames, and [Full-Duplex-Bench](https://arxiv.org/abs/2503.04721) (ASRU 2025) defines interruption metrics.

This project takes the cascaded route deliberately. It needs no training or GPU, every stage is visible and measurable, and any component can be replaced. The question it answers is how close a cascaded pipeline of off-the-shelf parts gets to the sub-500 ms range of end-to-end models.

## 8. Limitations and next steps

- Network time is inside every cloud number. A local ASR and TTS would remove two round trips.
- Speculative generation on the partial transcript, before end-of-turn, could save 100–200 ms. It isn't implemented, to keep turn semantics simple.
- The benchmark speech is synthetic (espeak-ng). A recorded human set would test ASR more realistically.
