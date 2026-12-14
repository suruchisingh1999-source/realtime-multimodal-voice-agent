# Report: real-time multimodal voice agent

## 1. Summary

A modular streaming pipeline over one WebSocket and an asyncio event bus:

- Silero VAD
- Whisper `small.en` (speech-to-text)
- frame change filter
- SmolVLM-500M (vision-language model)
- sentence chunker
- Piper (text-to-speech)

All models run locally on the test laptop: Whisper and SmolVLM on its RTX 2060 GPU, Piper on the CPU. Cloud adapters remain one setting away: Deepgram for STT and TTS; Groq, Claude or Gemini for the VLM.

| Target | Result |
|---|---|
| TTFAB < 500 ms after end of speech | **Met, with margin, by both clocks and with a moving camera.** After the VAD's end-of-turn decision: p50 **19 ms**, p95 82 ms, max 102 ms. From the user's **last spoken sound** to the first answer audio (the 300 ms end-of-turn silence included): p50 **333 ms**, p95 388 ms, max 408 ms. With a simulated live webcam (a person moving while holding the card): p50 **325 ms**, max 366 ms. **All 60 turns under 500 ms** (2 × 5 runs × 6 cases). Down from 1,349 ms with the cloud pipeline. |
| Barge-in cancel < 150 ms | **Met.** Generation cancelled p50 0.4 ms (max 0.5 ms). From the user's first spoken sample to the client being told to stop: p50 80 ms, max 127 ms, all 9 under 150 ms. |
| Visual-verbal accuracy | **28/30** (93%). Both misses are the open "describe" question, answered "Cloud." (the word on the card) instead of naming the circles. |
| Fewer frames without losing information | 8% of frames kept with still scenes, 1% with a moving webcam (a fixed threshold kept 92% in a live session). With 3 images, the change filter answers about an earlier card (3/3), unlike the 3 newest frames (0/3). Sending all 18 frames is also accurate, but its first token is 4.5× slower (1,021 ms against 226 ms, images not prefetched). |

Three things got TTFAB under 500 ms:

- **Removing network round trips.** All three models now run on the laptop, so no stage waits on the internet.
- **Removing launch overhead.** The local VLM's decoder runs through CUDA graphs from a static KV cache: ~8 ms per token instead of ~60 ms.
- **Overlapping the stages.** The image part of the prompt is computed while the user is still talking, and the answer starts during the user's pause, before the VAD's end of turn. In every turn the first audio was ready within ~100 ms of the end of turn, so what the user waits for is mostly the 300 ms of silence that tells the agent they have finished.
- **Testing against a live camera.** The first live session in a browser was much slower than the benchmark (p50 760 ms from the last word, barge-in cancel 495 ms), because a real webcam never stands still. The design table and section 4 describe what that exposed and how it was fixed; the benchmark now also replays a simulated moving webcam. Section 5 shows each step and its measured effect, including the ideas that did not work.

## 2. Design

The README has the architecture diagram, event contract and turn states. The main decisions:

| Decision | Why |
|---|---|
| WebSocket, not WebRTC | One connection carries audio, frames and control. Simpler to make robust in the time available; latency is equal on localhost and similar on a good network. |
| Own VAD on the server (Silero) | The turn boundary starts the TTFAB clock, so it must be measured, tunable and testable offline. Provider endpointing is a black box. |
| Local models on the GPU | From the test connection every cloud stage cost a round trip of hundreds of ms: Deepgram STT ~260 ms, Groq's first token ~500 ms, Deepgram TTS ~540 ms. Locally: Whisper ~100–150 ms, SmolVLM ~17 ms to the first token once its image prefix is cached, Piper ~45 ms for a short piece. No keys, no quotas. |
| CUDA graphs for the VLM decoder | On Windows each kernel launch costs ~40 µs, and one eager decode step of the 360M-parameter decoder took ~60 ms on the test laptop, about 1,500 launches' worth, almost independent of the GPU's speed. The step is captured once as a CUDA graph over a static KV cache and replayed: ~8 ms per token. The question is padded to a fixed bucket (16–128 tokens) and also run as one graph; the padding sits after the real tokens, so they never attend to it. Output was token-for-token identical to `generate()` on all 6 cases and a 2-image prompt. `LOCAL_VLM_GRAPHS=0` switches back. |
| Image prefix prefetched during speech | The prompt is ordered images → instructions → question. While the user talks, the frames that would be sent are encoded and that prefix (vision encoder + ~170 tokens) is run into the cache. It is refreshed on a view change and at least every 0.8 s, never once the user has gone quiet. A turn uses the prefetched images if the newest is at most 2 s old (a prefetch still running is awaited): freshness is enforced by age, not by the frame filter, which can miss a change on a moving camera. At the turn only the ~20 question tokens remain: first token ~17 ms instead of ~150 ms. The prefix was ready in all 60 benchmark turns. |
| One GPU queue, transcription first | Whisper alone took ~122 ms and a 3-image prefill ~97 ms, but run at the same time 187–278 ms and 136–208 ms. All GPU work now takes one lock. Whisper is marked urgent: the VLM's decode loop and the warm-up bursts step aside between steps while it waits, so it is delayed by at most one prefill. |
| Cancellation never waits for the GPU | The VLM's lock is released by its worker thread when the GPU work ends, not by the stream that started it, so a barge-in returns at once (0.5 ms) while the next generation still waits for the GPU. Before this, a cancel during an image prefill waited up to the 0.5 s timeout (495 ms in the first live session). |
| Early start at the pause | After 96 ms of silence, the utterance so far is transcribed and the answer starts, with its audio held back. If the user stays silent until the end of turn (300 ms), only silence was added, so the transcript cannot have changed and the held answer is released at once. If they speak again, it is discarded. |
| GPU warm-up bursts | A laptop GPU idles at low clocks, which tripled Whisper's time (113 → ~420 ms). A 0.4 s burst of matrix multiplies when the user starts speaking, repeated while they speak, keeps it fast. Bursts stop the moment transcription begins. |
| Answer-first prompt, tiny first piece | The model is asked to start with the bare answer ("Red."). With local TTS, the chunker hands over that first piece immediately instead of waiting for 24 characters. |
| Frame change filter + max 3 images | Keeps prompt tokens and time low (one image ≈ 64 tokens for SmolVLM), and keeps earlier scenes available for questions about them. |
| Event bus + adapters with mocks | Ingest, inference and rendering are decoupled. Every model is one setting (`ASR_PROVIDER`, `VLM_PROVIDER`, `TTS_PROVIDER`). Tests and benchmarks run with no keys and no GPU. |
| Models load at server start | Loading a model takes seconds and holds Python's global lock. Done inside a session, it froze that session's event loop. Now everything is loaded and warmed before the first connection. |
| Turn id on every audio frame | The client drops late audio from a cancelled turn without a round trip. |

### Latency budget against measurement

Times are in ms after the VAD's end-of-turn decision (30 turns, still scenes). Negative times mean the work happened during the user's pause, before the turn ended. The last row is measured by the client from the last audible sample of the question (−40 dB), so it includes the end-of-turn silence and is what a user experiences.

| Stage | Budget ms | Measured p50 ms | Measured p95 ms |
|---|---|---|---|
| ASR final transcript | 100 | 0 (finished during the pause) | 1 |
| Frame select + encode | +10 | −54 (during the pause) | −10 |
| VLM first token | +250 | −37 | 6 |
| First piece ready | +60 | −24 | 28 |
| TTS first byte | +100 | 19 | 82 |
| **TTFAB (after end of turn)** | **< 500** | **19** | **82** |
| **Last spoken sound → first audio** | **< 500** | **333** | **388** |

The early answer started a median 60 ms before the end of turn (range 4–110 ms, used in 29 of 30 turns). From the last word, the time now splits into about 96 ms until the pause is detected, ~130 ms of transcription, ~20 ms of VLM, ~50 ms of Piper, and waiting for the 300 ms end of turn, which usually comes last.

![Where the time goes](results/waterfall.png)

## 3. Phase 1: ingestion and VAD

Audio: 16 kHz Int16 PCM in 20 ms binary frames from an AudioWorklet. Frames: 2 fps JPEG, 512 px, base64 in JSON. VAD: Silero v5 ONNX on 32 ms windows; start after 64 ms ≥ 0.5, end after 300 ms < 0.35. A "pause" signal fires after 96 ms of silence, and a "resume" fires if speech returns before the end.

Measured with `python -m bench.vad_eval` against energy-based ground truth on 5 clips, clean and with white noise:

| Noise | Clips with exactly one segment | Start error ms (median, max abs) | End error ms (median, max abs) | Detection delay ms (median) |
|---|---|---|---|---|
| clean | 5/5 | 8, 8 | 2, 110 | 72 |
| white noise, 20 dB SNR | 5/5 | −24, 24 | 60, 142 | 40 |
| white noise, 10 dB SNR | 4/5 | 2, 24 | 2, 110 | 66 |
| white noise, 5 dB SNR | 4/5 | 8, 8 | 66, 124 | 72 |

There were no false starts on 10 s of noise-only input at three noise levels. At 10 and 5 dB SNR, one clip was split into two turns at a mid-sentence pause. A longer `VAD_SILENCE_MS` fixes that but adds the same amount to every response. 300 ms is the chosen trade-off.

**Transport robustness.** The client reconnects with backoff (250 ms to 4 s), and malformed messages are dropped without ending the session (covered by tests). With the cloud speech-to-text, four failure modes turned up against the real service; all are now handled and unit-tested:

- Deepgram closed the STT socket (`1011`, no audio within its timeout). The adapter reconnects and the session continues; during one benchmark a real 26 s DNS outage cost one turn instead of the session.
- A late transcript from the previous utterance leaked into the next question. Results are now tagged by audio position and stale ones dropped.
- The answer to a start-up `Finalize` arrived during the first question and ended its wait early, with no words. A `Finalize` answer now only counts if it covers all audio sent before the request.
- Deepgram's TTS server closed an idle kept-alive connection. The sentence is retried once on a fresh connection, before any audio has played.

## 4. Phase 2: visual buffering

Method: 24×24 colour thumbnails, mean absolute difference against the last keyframe at the best alignment within ±2 thumbnail pixels, so a person swaying is not counted as new content. The threshold is 6, raised to 2.5× the median frame-to-frame change of the last 8 frames when the camera never stands still. On the still scenes sensor noise measures about 0.1 and a card change 11–15, so the threshold stays at 6. Colour is needed because a red and a blue card can have the same grayscale brightness; an earlier grayscale version merged them.

**On a live camera** the fixed threshold failed: in the first browser session it kept 92% of frames (sensor noise, auto-exposure, the person moving). `bench/webcam_sim.py` reproduces this; there a fixed threshold keeps 41 of 60 frames, and the adaptive, shift-tolerant version keeps 2 of 60 while still catching a card being held up. Its blind spot: one small card swapped for another at the same spot while the person moves scores like the movement itself. The newest frame is always sent, so questions about what is in view are unaffected; only "what did I show before" can miss in that case.

**In the live benchmark,** 8% of incoming frames were kept as keyframes, at ~3 ms of filter time per frame. Each question there shows one card, so each turn sent 1 image (8 KB, a 184-token prompt).

**Ablation** (`VLM_BACKEND=real python -m bench.ablation_vision --repeats 3 --pace 0`). The test feeds 18 frames covering 3 cards and asks two questions: one about the card in view ("now") and one about the first card shown, *Apple* ("history").

| Policy | Images sent | Image KB | Prompt tokens | First token ms (median) | Accuracy: now | Accuracy: history |
|---|---|---|---|---|---|---|
| all frames (9 s) | 18 | 135.0 | 1,329 | 1,021 | 3/3 | 3/3 |
| recent3 (3 newest frames) | 3 | 23.7 | 324 | 223 | 3/3 | **0/3** |
| **filtered (ours)** | 3 | 22.5 | 324 | 226 | 3/3 | **3/3** |
| latest only | 1 | 7.9 | 190 | 153 | 3/3 | 0/3 |

First-token times here include encoding the images and running them through the model in the turn (the prefix cache is cleared before each call), so they show what each policy costs. In the live pipeline that work is done during speech.

- **Against all frames:** the filter keeps the information (3/3 on both questions) at under a quarter of the time to first token.
- **Against `recent3`:** this spends the same 3-image budget on the newest frames, which all show the last card, so it answers "Cloud" to the history question. The filter spends the budget on the three distinct cards.
- **With a cloud model,** filtering is not just faster but required. Groq's Qwen 3.8 rejected the 18-frame request outright ("This model supports up to 3 images"); its run is in `results/ablation_vision_groq.md`.

## 5. Phase 3: pipelined TTFAB

`python -m bench.run_bench --runs 5 --pace 10`, then `python -m bench.report`. The benchmark streams recorded questions and camera frames in real time, exactly like the browser, over 6 cases with known answers.

**Test machine:** Intel Core i7-9750H, 16 GB RAM, NVIDIA GeForce RTX 2060 (6 GB, driver 532), Windows 11 Home, on Wi-Fi (Intel AC 9560). PyTorch 2.5.1 + CUDA 12.1, transformers 4.57.6, faster-whisper 1.2.1, piper-tts 1.9.1.

### Results (5 runs × 6 cases per camera)

| | p50 | p95 | max | under 500 ms |
|---|---|---|---|---|
| **TTFAB, server (after end of turn), still scenes** | **19 ms** | 82 ms | 102 ms | 30/30 |
| TTFAB, client (localhost), still scenes | 19 ms | 82 ms | 102 ms | 30/30 |
| **Last spoken sound → first audio, still scenes** | **333 ms** | 388 ms | 408 ms | **30/30** |
| TTFAB, server, simulated live webcam | 10 ms | 46 ms | 61 ms | 30/30 |
| **Last spoken sound → first audio, simulated live webcam** | **325 ms** | 358 ms | 366 ms | **30/30** |

`python -m bench.run_bench --webcam` replays the moving-camera simulation (`results/summary_webcam.md`). `results/summary.md` also counts the 12 barge-in turns, whose answers start normally (42/42 under 500 ms after end of turn; 33/33 from the last word for the answers that were not interrupted). Raw data: `results/bench-20261213-211917.jsonl` (still), `results/bench-20261213-211204.jsonl` (webcam), `results/bench-20261213-212629.jsonl` (barge-in).

**Browser overlay.** The overlay shows the last-word measure live: the VAD's speech-end position in the mic stream is mapped back to the page's clock, and the audio device's output latency is added. A check with a recorded question fed in as the microphone gave 364 ms (p50 367 ms over 3 turns), about 58 ms more than the benchmark because it includes the speaker's output latency.

**Live session, real webcam and microphone (after the fixes).** A session of 48 spoken questions in Chrome, about real objects (a book, a mug, word cards), on the same laptop. Its last minute is the demo video.

| | Before the fixes | After the fixes |
|---|---|---|
| Last word → sound, played on speakers, p50 / p95 | 760 / 1,143 ms | **437 / 566 ms** |
| TTFAB after end of turn, p50 / p95 | 407 / 785 ms | **77 / 214 ms** |
| Barge-in: generation cancelled | 495 ms | **0.25 ms** (flush ack 1.5 ms) |
| Frames received / kept | 360 / 275 (76%) | 88 / 17 (19%) |

The turns shown in the video measured 405–435 ms from the last word, and 50–75 ms after the end of turn. The live figures are about 100 ms above the benchmark's. The speakers' output latency accounts for ~60 ms of that (it is included live, not in the benchmark). The rest is probably a real voice's trailing sounds and the extra GPU work of refreshing the image while the person moves; that was not measured separately.

### How TTFAB went from 1,734 ms to under 100 ms

Each step was measured with the same benchmark. Times are TTFAB p50.

| Step | TTFAB p50 | What changed |
|---|---|---|
| Cloud: Deepgram STT → Groq Qwen 3.8 → Deepgram TTS over HTTP | 1,734 ms | baseline (`results/bench-baseline-http-tts.jsonl`) |
| TTS over one kept-open WebSocket | 1,349 ms | TTS first byte 872 → 536 ms (`results/bench-20261212-134027.jsonl`) |
| Local Piper TTS, Deepgram warm-up | ~1,100–1,300 ms | TTS ~540 → ~120 ms. Only a partial run: the Groq free-tier daily quota ran out. Groq's first token alone was 500–950 ms. |
| Local Whisper + SmolVLM | ~440 ms | no network left. One 6-turn pass, before the history and warm-up fixes below. |
| + early start at the pause + GPU warm-up | 256 ms | the answer starts before the end of turn on a fast GPU; ~556 ms from the last word, max 635 ms after end of turn (`results/bench-20261213-132141.jsonl`) |
| + CUDA-graph decoding + image prefix prefetched during speech | 7 ms | VLM first token ~150 → ~17 ms, ~60 → ~8 ms per token. 328 ms from the last word on still scenes |
| First live browser session (real webcam) | 407 ms | **Regression found:** p50 760 ms from the last word, barge-in cancel 495 ms. The camera never stood still, so the prefix was recomputed constantly and competed with Whisper for the GPU |
| + one GPU queue (transcription first), adaptive shift-tolerant filter, age-based image freshness, lock released by the worker | **19 ms** (still), **10 ms** (webcam) | **333 / 325 ms from the last word**, all 60 under 500 ms; cancel 0.5 ms. Live in Chrome: p50 437 ms from the last word (TTFAB p50 77 ms), cancel 0.25 ms |

### What did not work, and why

- **Early start from cloud partial transcripts.** Deepgram sends a partial result about once per second of audio. At the pause, the partial usually missed the last words ("What word is written on the" for "…on the card?"), and in a first version the agent answered those cut-off questions. Checking against the final transcript costs the same ~260 ms the early start was meant to hide.
- **Deepgram `Finalize` at the pause.** This got the final text ~90 ms sooner, but forcing a cut at a short mid-sentence pause lost words: one question arrived as "Color is the shape…" without its "What". Both were removed. The working early start needs a recogniser that can transcribe on demand, which local Whisper does in ~100–150 ms.
- **SmolVLM's default image handling.** It tiles each image into up to 16 crops plus a global view (980-token prompt, 800 ms to first token), and first upscales a 384 px frame to 2,048 px (148 ms on the CPU). One 512 px view gives a 184-token prompt, ~250 ms to first token and 41 ms of preprocessing, with the same answers.
- **Streaming by whole words.** `transformers`' `TextStreamer` holds text back until a word is complete, which delayed one-word answers like "Red." to the end of generation. The adapter now streams each token.
- **Trusting the frame filter to say the cached image is current.** With the adaptive filter in place, the moving-webcam benchmark kept 1 frame for a whole session: every case swaps one card for another on a moving person, which the filter cannot tell from movement. The session treated the first prefetched image as "the same view" and answered "Apple." for the River card. Freshness is now enforced by age (at most 2 s), whatever the filter says.
- **A fixed keyframe threshold on a live webcam.** It kept 92% of frames, so every turn sent 3 images and the prefix was rarely ready.
- **Refreshing the image prefix every second during speech (first version).** The first prefetch version recomputed the prefix once a second for a fresher frame. In one turn, that work was running on the GPU at the user's pause: Whisper took 237 ms instead of ~120, and the VLM waited for the refresh, so first audio came 595 ms after the last word. Since an unchanged view reuses the cache anyway, the prefix is now recomputed only when the scene changes.
- **Conversation history with a small model.** Given the last 4 turns, SmolVLM answered "Red." again for the blue card; even 1 turn made it describe "a blue shape" for the green circles. The local model therefore gets no history (`LOCAL_HISTORY_TURNS=0`); cloud models keep 6 turns.

### Visual-verbal accuracy

Graded strictly: the expected word must appear, as a whole word, in the first sentence of the answer. A plural "s" is allowed, so "circles" matches "circle"; that rule changes none of the earlier cloud results. An earlier "keyword anywhere" check had wrongly passed *"I can see six green circles… three on the card…"*.

| Case | Correct | Example answer | Cloud (Groq Qwen 3.8) |
|---|---|---|---|
| colour_red | 5/5 | Red. | 5/5 |
| colour_blue | 5/5 | Blue | 5/5 |
| word_apple | 5/5 | Apple. | 5/5 |
| word_river | 5/5 | River | 5/5 |
| count_three | **5/5** | 3 | **0/5** (said six or seven) |
| describe_green | 3/5 | Three circles. / Cloud. | 5/5 |
| **Total** | **28/30** | | 25/30 |

The local 500M model counts reliably, where the 27B cloud model invented a second card. But it answers the open "describe" question tersely, sometimes naming only the word on the card. Answers are short by design: one to three words first, then at most two short sentences.

## 6. Phase 4: barge-in

`python -m bench.run_bench --runs 2 --barge-in --pace 10`. In each case the agent starts answering, and 0.4 s into the answer a recorded "Wait, stop." is streamed in.

| Measure | p50 | p95 | max | n |
|---|---|---|---|---|
| Server: VAD detection → generation cancelled | 0.4 ms | 0.5 ms | 0.5 ms | 9 |
| Detection → client confirms playback flushed | 1.3 ms | 1.8 ms | 1.8 ms | 9 |
| User speech onset → client told to stop | 80 ms | 115 ms | 127 ms | 9 |

- **Server cancel** covers stopping the VLM generation thread (a stop flag checked at every token), the TTS stream and the queued audio. It does not wait for GPU work in progress: the worker thread frees the GPU lock itself when it finishes. Before this change, a cancel during an image prefill took 495 ms in the first live session.
- **Onset → stop** is what a user feels. It includes the 96 ms of confident speech the VAD requires before it treats sound as an interruption, which guards against the agent's own echo. All 9 were under 150 ms (max 127 ms).
- **3 of the 12 cases had nothing to interrupt.** The answers were so short that playback had already finished when the interruption was detected. That is correct behaviour, so they are not counted.

The earlier cloud run (Groq + Deepgram) measured cancel p50 0.4 ms and onset → stop p50 80 ms, max 110 ms (n = 12); see `results/bench-20261212-151603.jsonl`.

## 7. Related work

End-to-end speech models reach low latency by training one model for the whole loop:

- [Moshi](https://arxiv.org/abs/2410.00037) (Kyutai) is full-duplex with about 200 ms in practice on an L4 GPU.
- [LLaMA-Omni](https://proceedings.iclr.cc/paper_files/paper/2025/hash/90d1fc07f46e31387978b88e7e057a31-Abstract-Conference.html) (ICLR 2025) reports 236 ms.
- [VITA-1.5](https://arxiv.org/abs/2501.01957) (NeurIPS 2025) adds vision and drops the separate ASR and TTS modules.

[VideoLLM-online](https://arxiv.org/abs/2406.11816) (CVPR 2024) handles streaming video frames, and [Full-Duplex-Bench](https://arxiv.org/abs/2503.04721) (ASRU 2025) defines interruption metrics.

This project takes the cascaded route deliberately. It needs no training, every stage is visible and measurable, and any component can be replaced. The question it answers is how close a cascaded pipeline of off-the-shelf parts gets to the end-to-end models. On a 2019 laptop GPU it reaches ~330 ms from the user's last word (under 100 ms after the end-of-turn decision), with a still or a moving camera, in their range, but only by keeping every stage local, removing launch overhead and overlapping the stages. Over free cloud tiers it was 1.35 s.

## 8. Limitations and next steps

- **It needs an NVIDIA GPU for the sub-500 ms result.** Without one, the cloud adapters work (Deepgram, Groq, Claude, Gemini) at ~1.35 s; the Docker image uses them by default.
- **A 500M vision model is the accuracy trade-off.** It answers tersely, sometimes misses the point of an open question ("Cloud." for "describe what you see") and is not given conversation history, because it copies earlier answers. A larger local model such as Qwen2-VL-2B would fit in 6 GB, at some cost in latency.
- **The 300 ms end-of-turn silence is now the largest part of the wait.** Answers are usually ready before it ends. A shorter silence, or a semantic end-of-turn model, would cut the wait further, at the cost of more answers starting at a mid-sentence pause (see section 3).
- **The CUDA-graph engine is specific to this model family.** It drives the decoder of SmolVLM (Idefics3) directly with a static cache, so another local model needs checking against `generate()` first; `LOCAL_VLM_GRAPHS=0` is the fallback. One engine serves one generation at a time, so concurrent sessions queue for the GPU.
- **GPU warm-up bursts use power** (0.4 s of full load per ~1.2 s of user speech). On a desktop GPU, or with clocks locked by an administrator, they are not needed.
- **Early start needs a short trailing silence.** It needs 96 ms of pause plus ~100–150 ms of transcription to fit inside the 300 ms end of turn. A slow transcription can miss that window; then the answer starts at the end of turn, which with the cached image prefix still costs only ~70–100 ms more.
- **The benchmark speech is synthetic** (espeak-ng), and the moving camera is simulated. A recorded human set with real webcam footage would test ASR and the frame filter more realistically.
- **The frame filter can miss a small object swapped for another while the person moves.** The newest frame is always sent, so only questions about earlier scenes are affected.
- **Background GPU work while listening.** The image prefix is refreshed at least every 0.8 s while the user talks.
