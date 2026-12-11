# Real-time multimodal voice agent

A streaming voice assistant that watches your webcam, listens to your microphone, and answers out loud. The target is a **time to first audio byte (TTFAB) under 500 ms** after you stop speaking. If you interrupt it, it **stops speaking within 150 ms**.

The browser streams 16 kHz audio and 2 fps camera frames over one WebSocket. A Python server detects the end of speech (Silero VAD), transcribes it (Deepgram), picks the few camera frames that matter, and asks a vision-language model (Gemini Flash). The answer goes to text-to-speech (Deepgram Aura) one sentence at a time, so audio starts while the model is still writing.

Every model sits behind an adapter with a **mock** version, so the whole system, its tests and its benchmarks run with no API keys.

## Quick start (no keys needed)

```bash
pip install -r requirements.txt
python scripts/download_model.py        # Silero VAD, 2 MB (already in models/)
python -m server.main                   # http://localhost:8000
```

Open **http://localhost:8000 in Chrome**, click Start, allow the camera and mic, and speak. In mock mode the reply is a tone with scripted text. Use headphones, so the agent does not hear itself.

### With real models

```bash
cp .env.example .env    # then set BACKEND=real, GEMINI_API_KEY, DEEPGRAM_API_KEY
python -m server.main
```

Keys: Gemini from [Google AI Studio](https://aistudio.google.com) (free tier), Deepgram from [console.deepgram.com](https://console.deepgram.com) (free credit). Each component can also be switched alone, for example `VLM_BACKEND=real` with the others on mock.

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
      WS --> HUD[Live metrics overlay]
    end
    subgraph Server["Server: one Session per connection"]
      ING[Ingest loop] --> VAD[Silero VAD]
      ING --> ASR[Deepgram STT<br/>streaming]
      ING --> VIS[Vision buffer<br/>change filter]
      VAD -- speech_end --> TURN[Turn task]
      ASR -- transcript_final --> TURN
      VIS -- keyframes --> TURN
      TURN --> VLM[Gemini Flash<br/>streaming tokens]
      VLM --> CH[Sentence chunker]
      CH --> TTS[Deepgram Aura<br/>streaming PCM]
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

**Phase 2: dynamic visual buffering.** Each frame is reduced to a 24×24 colour thumbnail and compared with the last keyframe. It is kept only if the mean absolute difference exceeds 6 (on a 0–255 scale): sensor noise measures about 0.1 and a scene change 11–14. Each turn sends at most 3 images, downscaled to 384 px: the newest frame plus the most recent keyframes that differ from it. That covers what the camera shows now and what changed while the user spoke. The ablation compares this policy with sending every frame and with sending only the latest (`python -m bench.ablation_vision`).

**Phase 3: pipelined inference.** Deepgram streams interim text during speech, and at `speech_end` a `Finalize` message flushes the final words at once instead of waiting for Deepgram's own silence timer. Gemini streams tokens with thinking disabled. The chunker releases the first piece as soon as it has a sentence of at least 24 characters, or a clause break after 40. Each piece is synthesised by a streaming TTS request over a kept-alive connection. On connect, the server warms the VLM and TTS connections so the first turn doesn't pay for the TLS handshake.

**Phase 4: barge-in.** The VAD keeps running while the agent speaks, with a stricter bar: probability ≥ 0.6 for 96 ms, against speaker echo. On a start the server, in this order:

1. sends `cancel` to the client, whose player worklet empties its buffer at once;
2. cancels the turn task, which closes the VLM and TTS streams;
3. drops queued audio for that turn.

If the user was only pausing (the agent had not spoken yet), their words carry over into the next turn.

## Benchmarks and evidence

The replay benchmark sends fixed spoken questions (`bench/clips`) and camera scenes with known answers (`bench/scenes`). It streams them in real time, exactly like the browser does, then reads the server's per-turn metrics.

```bash
python -m server.main                              # terminal 1
python -m bench.run_bench --runs 5 --pace 13       # terminal 2; --pace 13 respects free-tier rate limits
python -m bench.run_bench --runs 2 --barge-in --pace 13
python -m bench.report results/bench-*.jsonl       # -> results/summary.md, waterfall.png, ttfab_runs.png
python -m bench.vad_eval                           # -> results/vad_eval.md
python -m bench.ablation_vision                    # -> results/ablation_vision.md
python -m pytest -q                                # unit + end-to-end tests (mock mode)
```

Results are in [REPORT.md](REPORT.md) and `results/`.

## Rubric → evidence

| Criterion | Evidence |
|---|---|
| Phase 1: transport robustness, VAD precision | `results/vad_eval.md` (start/end error at 4 noise levels, false starts on noise); binary audio framing; `tests/` |
| Phase 2: frame filtering efficiency | `results/ablation_vision.md` (images, KB, prompt tokens, accuracy for all / filtered / latest) |
| Phase 3: pipelined TTFAB, multiple runs; visual-verbal accuracy | `results/summary.md` (p50/p95 per stage over 30+ turns, accuracy per case), `results/waterfall.png` |
| Phase 4: barge-in cancellation time | `results/summary.md` barge-in table; live overlay in the demo video |
| Design and architecture | this README: event bus, decoupled ingest / respond / egress loops, adapters |
| Code quality and reproducibility | pinned `requirements.txt`, Dockerfile, mock mode without keys, `pytest`, committed benchmark inputs |

## Layout

```
server/   main.py (FastAPI) · session.py (orchestrator) · bus.py · vad.py · asr.py · vision.py
          llm.py · chunker.py · tts.py · metrics.py · config.py
client/   index.html · app.js · recorder-worklet.js · player-worklet.js
bench/    run_bench.py · report.py · vad_eval.py · ablation_vision.py · make_assets.py · clips/ · scenes/
tests/    test_units.py · test_pipeline.py
models/   silero_vad.onnx (Silero VAD, MIT licence)
results/  benchmark outputs
```

## Known limits

- Times are measured from the VAD's end-of-turn decision, which comes 300 ms after the last spoken sample. The report states both views.
- With cloud models, network round trips are part of every number. The waterfall chart shows which part is network and model time.
- The benchmark questions are synthetic speech (espeak-ng), so ASR accuracy on them is a lower bound for natural voices.
- Use Chrome. The client relies on AudioWorklet and on getUserMedia accepting a 16 kHz AudioContext.
