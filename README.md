# Real-time multimodal voice agent

A streaming voice assistant that watches your webcam, listens to your microphone, and answers out loud. The target is a **time to first audio byte (TTFAB) under 500 ms** after you stop speaking. If you interrupt it, it **stops speaking within 150 ms**.

The browser streams 16 kHz audio and 2 fps camera frames over one WebSocket. A Python server:

1. detects the end of speech (Silero VAD);
2. transcribes it (Whisper, on the GPU);
3. picks the few camera frames that matter;
4. asks a vision-language model (SmolVLM-500M, on the GPU);
5. speaks the answer one piece at a time (Piper TTS, on the CPU), so audio starts while the model is still writing.

The images are run through the model while the user is still talking, and the answer starts during their pause, before the turn has officially ended. **Measured over 60 turns: first audio 333 ms (p50) after the user's last spoken sound, max 408 ms, with still scenes; 325 ms (p50), max 366 ms, with a simulated moving webcam; all 60 under 500 ms, and under 105 ms after the end-of-turn decision. Interruptions stop in under 130 ms** (see [REPORT.md](REPORT.md)). Cloud models (Deepgram, Groq, Claude, Gemini) are one setting away.

Every model sits behind an adapter with a **mock** version, so the whole system, its tests and its benchmarks run with no API keys.

## Quick start (no keys needed)

```bash
pip install -r requirements.txt
python scripts/download_model.py        # Silero VAD (2 MB, already in models/) + Piper voice (~63 MB)
python -m server.main                   # http://localhost:8000
```

Open **http://localhost:8000 in Chrome**, click Start, allow the camera and mic, and speak. In mock mode the reply is a tone with scripted text. Use headphones, so the agent does not hear itself. The panel on the right shows, for every turn, the time from your last word to the answer's sound (the VAD's speech end mapped to the page's clock, plus the audio device's output latency), the server's TTFAB and each stage.

### With real models, all local (NVIDIA GPU, no keys)

```bash
pip install -r requirements-gpu.txt     # PyTorch CUDA 12.1 (~2.5 GB), transformers, faster-whisper
cp .env.example .env                    # then set BACKEND=real
python -m server.main                   # first start downloads Whisper small.en (~480 MB) and SmolVLM-500M (~1 GB) to models/hf
```

Tested on an RTX 2060 (6 GB). The server loads and warms all models before it accepts connections, which takes ~30 s.

### With cloud models (no GPU)

Set `ASR_PROVIDER=deepgram` and `VLM_PROVIDER=groq` in `.env`, with `DEEPGRAM_API_KEY` and `GROQ_API_KEY`. Keys: Groq from [console.groq.com](https://console.groq.com) (free tier), Deepgram from [console.deepgram.com](https://console.deepgram.com) (free credit). This path measured ~1.35 s to first audio from our connection. Text-to-speech stays local with Piper; `TTS_PROVIDER=deepgram` switches it to Deepgram Aura. Each component can also be switched alone, for example `VLM_BACKEND=real` with the others on mock. Other vision models are one setting away: `VLM_PROVIDER=claude` (Claude Haiku 5.5, `ANTHROPIC_API_KEY`) or `VLM_PROVIDER=gemini` (`GEMINI_API_KEY`).

### Docker

```bash
docker compose up --build     # reads .env if present, otherwise runs in mock mode
```

## Architecture

```mermaid
flowchart LR
    subgraph Browser
      MIC[Mic worklet<br/>16 kHz PCM, 20 ms] --> WS
      CAM[Camera<br/>2 fps JPEG, 512 px] --> WS
      WS((WebSocket /ws)) --> PLAY[Player worklet<br/>24 kHz ring buffer]
      WS --> HUD[Live metrics overlay<br/>last word → sound, TTFAB]
    end
    subgraph Server["Server: one Session per connection"]
      ING[Ingest loop] --> VAD[Silero VAD]
      ING --> ASR[Whisper small.en<br/>GPU, on demand]
      ING --> VIS[Vision buffer<br/>change filter]
      VAD -- speech_end --> TURN[Turn task]
      ASR -- transcript_final --> TURN
      VIS -- keyframes --> TURN
      TURN --> VLM[SmolVLM-500M<br/>GPU, streaming tokens]
      VLM --> CH[Sentence chunker]
      CH --> TTS[Piper TTS<br/>local, CPU]
      TTS --> Q[Audio queue] --> EG[Egress loop]
      VAD -- speech_start while speaking --> CANCEL[Barge-in: cancel task,<br/>drop queue, tell client]
      BUS[(Event bus)] -.-> MET[Metrics JSONL]
    end
    WS <--> ING
    EG --> WS
```

**Three decoupled loops per session** (`server/session.py`):

- **Ingest** reads the socket. Audio goes to the VAD and ASR, frames go to the vision buffer. It never waits on a model.
- **Respond** is one asyncio task per user turn: ASR final → frame selection → VLM stream → chunker → TTS stream. VLM and TTS run as producer and consumer, so the TTS speaks sentence 1 while the VLM writes sentence 2.
- **Egress** is the only writer of audio to the socket, fed by a queue. Audio frames carry a 4-byte turn id, so the client can drop late audio from a cancelled turn.

Modules communicate through **named events on an event bus** (`server/bus.py`). The metrics module subscribes to all of them and builds a per-turn timeline, so none of the producers contain timing code.

| Event | Emitted by | Meaning |
|---|---|---|
| `speech_start` / `speech_end` | VAD | user turn opens / closes (`speech_end` = t0 for all latencies) |
| `transcript_final` | ASR | final text of the turn |
| `keyframes` | vision buffer | images chosen for the VLM, with counts and bytes |
| `llm_first_token` | VLM | first token of the answer |
| `first_sentence` | chunker | first speakable piece ready |
| `tts_first_byte` | TTS | first audio bytes from TTS |
| `first_audio_sent` | egress | first audio written to the socket (**TTFAB**) |
| `cancel` / `generation_cancelled` / `playback_flushed` | session, client | barge-in timeline |
| `turn_done` | session | answer text and token usage |

**Turn states:** LISTENING → THINKING (on `speech_end`) → SPEAKING (first audio plays) → LISTENING. A `speech_start` during THINKING or SPEAKING is a barge-in.

**Adapters** (`server/asr.py`, `server/llm.py`, `server/tts.py`) each have a mock and a real class behind the same small interface. Switching provider means adding one class.

## How each phase is done

**Phase 1: streaming ingestion and VAD.** An AudioWorklet resamples the mic to 16 kHz and posts 20 ms Int16 chunks as binary WebSocket frames. Silero VAD (ONNX, CPU, about 0.1 ms per 32 ms window) runs on the server. A turn opens after 64 ms of speech probability ≥ 0.5 and closes after 300 ms below 0.35. The VAD counts samples, not wall-clock time, so recorded audio replays give the same decisions as a live mic. Precision is measured against ground truth at four noise levels (`python -m bench.vad_eval`).

Transport robustness: if the socket drops, the client keeps the mic and camera running, stops playback, and reconnects with exponential backoff (250 ms up to 4 s). On the server, a disconnect cancels the turn in progress and closes the ASR stream. Malformed messages, such as bad JSON or a corrupt frame, are logged and dropped without ending the session. Tests cover a disconnect mid-turn followed by a reconnect, and malformed input.

**Phase 2: dynamic visual buffering.** Each frame is reduced to a 24×24 colour thumbnail and compared with the last keyframe. It is kept only if the mean absolute difference, at the best alignment within ±2 thumbnail pixels, exceeds the threshold: 6 on a 0–255 scale (sensor noise ~0.1, a scene change 11–15), raised to 2.5× the recent median frame-to-frame change when the camera never stands still. A fixed threshold kept 92% of frames from a real webcam; the adaptive one keeps 2 of 60 in the webcam simulation and still catches a card held up. Each turn sends at most 3 images, downscaled to 384 px: the newest frame plus the most recent keyframes that differ from it. That covers what the camera shows now and what changed while the user spoke. The ablation compares this policy with sending every frame and with sending only the latest (`python -m bench.ablation_vision`).

**Phase 3: pipelined inference.** Every stage runs locally, so none waits on the network:

- **Speech-to-text:** Whisper `small.en` (faster-whisper, fp16) takes ~100–150 ms for a 2–3 s question.
- **Vision model:** SmolVLM-500M (transformers, fp16) gets one 512 px view per image. Its language half runs from a static KV cache through CUDA graphs: on Windows each kernel launch costs ~40 µs, so an eager decode step took ~60 ms; a replayed graph takes ~8 ms, with identical output.
- **Text-to-speech:** Piper.

The stages overlap:

- **Image prefix prefetched during speech.** The prompt puts the images and instructions before the question. While the user talks, the server encodes the current frames and runs that prefix into the model's cache: on a view change and at least every 0.8 s, and a turn reuses it only if its newest image is at most 2 s old. At the turn, only the ~20 question tokens are left to run: first token ~17 ms instead of ~150 ms.
- **Early start.** After 96 ms of silence the VAD signals a pause. The utterance so far is transcribed and the answer starts generating, with its audio and events held back. If the user stays silent until the 300 ms end of turn, only silence was added, so the transcript is unchanged and the answer is released at once. If they speak again, it is discarded.
- **Answer-first prompt.** The model starts with the bare answer ("Red."), and the chunker hands that first piece to Piper immediately, which synthesises it in ~45 ms.
- **GPU warm-up.** A laptop GPU idles at low clocks, which tripled Whisper's time, so the server runs a short burst of GPU work when the user starts speaking, and again while they speak.
- **One GPU queue.** Whisper, the VLM and the warm-up bursts share one lock. Whisper goes first: the VLM steps aside between decode steps while it waits (run concurrently, Whisper went from ~122 ms to up to 278 ms).
- **Cancel without waiting.** The VLM's lock is released by its worker thread when the GPU work ends, so a barge-in returns in under 1 ms even during a prefill.
- **Load once.** All models load and warm up when the server starts, never inside a session.

The cloud adapters stay available:

- **Deepgram STT:** `Finalize` at end of speech; reconnects on a dropped stream.
- **Groq, Claude, Gemini:** streaming, with no thinking step.
- **Deepgram Aura TTS:** one WebSocket kept open per session.


**Phase 4: barge-in.** The VAD keeps running while the agent speaks, with a stricter bar: probability ≥ 0.6 for 96 ms, against speaker echo. On a start the server, in this order:

1. sends `cancel` to the client, whose player worklet empties its buffer at once;
2. cancels the turn task, which closes the VLM and TTS streams;
3. drops queued audio for that turn.

If the user was only pausing (the agent had not spoken yet), their words carry over into the next turn.

## Benchmarks and evidence

The replay benchmark sends fixed spoken questions (`bench/clips`) and camera scenes with known answers (`bench/scenes`). It streams them in real time, exactly like the browser does, then reads the server's per-turn metrics.

```bash
python -m server.main                              # terminal 1
python -m bench.run_bench --runs 5 --pace 10       # terminal 2 (use --pace 25 with Groq's free tier)
python -m bench.run_bench --runs 5 --pace 10 --webcam   # same, with a simulated moving webcam
python -m bench.report results/bench-<webcam run>.jsonl --out summary_webcam.md
python -m bench.run_bench --runs 2 --barge-in --pace 10   # (--pace 50 with Groq)
python -m bench.report results/bench-<run>.jsonl results/bench-<barge-in run>.jsonl   # -> summary.md, waterfall.png, ttfab_runs.png
python -m bench.vad_eval                           # -> results/vad_eval.md (offline)
VLM_BACKEND=real python -m bench.ablation_vision --repeats 3 --pace 0    # -> results/ablation_vision.md (--pace 60 with Groq)
BACKEND=mock python -m pytest -q                   # unit + end-to-end tests (mock mode)
```

**Free-tier limits (cloud only).** On Groq's free tier the vision model allows 8,000 tokens per minute and 200,000 per day, and each camera image costs ~1,900 prompt tokens whatever its size. `--pace` spaces the questions so the benchmark stays under the per-minute limit (a barge-in case makes two model calls, so it needs twice the spacing); the full set above uses about 150,000 tokens, so run it on a fresh daily quota. Without spacing, Groq answers 429 and the SDK waits ~10 s, which shows up as multi-second TTFAB that is quota, not pipeline.

Results are in [REPORT.md](REPORT.md) and `results/`.

## Rubric → evidence

| Criterion | Evidence |
|---|---|
| Phase 1: transport robustness, VAD precision | `results/vad_eval.md`: start/end error at 4 noise levels, no false starts on noise. Binary 20 ms audio framing, client auto-reconnect, malformed messages survive; `tests/` |
| Phase 2: frame filtering efficiency | `results/ablation_vision.md`: 8% of frames kept with still scenes, 1% with a moving webcam (`tests/test_units.py`); 3 filtered images answer both "now" and "earlier" questions (3/3) at 226 ms to first token, against 1,021 ms for all 18 frames |
| Phase 3: pipelined TTFAB, multiple runs; visual-verbal accuracy | `results/summary.md` and `results/waterfall.png`: 30 turns, TTFAB p50 19 ms / max 102 ms after end of turn; **333 ms p50 / 408 ms max from the last spoken sound, 30/30 under 500 ms**; accuracy 28/30. `results/summary_webcam.md`: moving webcam, **325 ms p50 / 366 ms max, 30/30**. Live in Chrome with a real webcam (48 turns): **437 ms p50 from the last word, played on the speakers**, TTFAB p50 77 ms; the demo video's turns are 405–435 ms |
| Phase 4: barge-in cancellation time | `results/summary.md`: generation cancelled in 0.4 ms; speech onset → client told to stop p50 80 ms, max 127 ms (9/9 under 150 ms) |
| Design and architecture | this README: event bus, decoupled ingest / respond / egress loops, adapters |
| Code quality and reproducibility | pinned `requirements.txt` and `requirements-gpu.txt`, Dockerfile, mock mode without keys or GPU, `pytest`, committed benchmark inputs |

## Layout

```
server/   main.py (FastAPI) · session.py (orchestrator) · bus.py · vad.py · asr.py · vision.py
          llm.py · chunker.py · tts.py · metrics.py · config.py · gpu.py (CUDA DLLs, GPU lock, warm-up bursts)
client/   index.html · app.js · recorder-worklet.js · player-worklet.js
bench/    run_bench.py · report.py · vad_eval.py · ablation_vision.py · make_assets.py · webcam_sim.py · clips/ · scenes/
tests/    test_units.py · test_pipeline.py
models/   silero_vad.onnx (Silero VAD, MIT licence); piper/ and hf/ are downloaded, not committed
results/  benchmark outputs
```

## Known limits

- Two clocks are reported everywhere: TTFAB from the VAD's end-of-turn decision (the challenge's definition), and from the user's last spoken sound, which adds the 300 ms end-of-turn silence. The second is what a user feels; it is under 500 ms in every benchmark turn.
- The sub-500 ms numbers need an NVIDIA GPU. With cloud models, network round trips are part of every number (~1.35 s from our connection).
- The benchmark questions are synthetic speech (espeak-ng), so ASR accuracy on them is a lower bound for natural voices. The moving webcam is simulated too.
- The frame filter can miss one small object swapped for another while the person moves; the newest frame is always sent, so only questions about earlier scenes are affected.
- Use Chrome. The client relies on AudioWorklet and on getUserMedia accepting a 16 kHz AudioContext.
