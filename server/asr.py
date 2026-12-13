"""Speech-to-text adapters.

Interface (frozen):
    await asr.start()                 open connections
    await asr.feed(pcm16: bytes)      push 16 kHz mono PCM continuously
    asr.begin_utterance()             VAD saw speech start: clear old text
    await asr.finalize() -> str       VAD saw speech end: return the final transcript
    await asr.close()

Optional, local recognisers only:
    await asr.transcribe_now() -> str transcript of the utterance so far, without closing it.
                                      The session calls it when the user pauses, so the answer
                                      can start before the VAD's end of turn.
    asr.end_utterance()               close the utterance using that transcript.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Awaitable, Callable

from .config import Config

log = logging.getLogger("asr")

PartialCallback = Callable[[str], Awaitable[None]]


class MockASR:
    """Returns a scripted transcript. The benchmark sets it with a `hint` message."""

    def __init__(self, cfg: Config, on_partial: PartialCallback | None = None) -> None:
        self.delay = cfg.mock_asr_ms / 1000
        self.hint = "What do you see in front of me?"

    async def start(self) -> None: ...
    async def feed(self, pcm16: bytes) -> None: ...
    def begin_utterance(self) -> None: ...


    async def warmup(self) -> None: ...

    async def transcribe_now(self) -> str:
        await asyncio.sleep(self.delay)
        return self.hint

    def end_utterance(self) -> None: ...

    async def finalize(self) -> str:
        await asyncio.sleep(self.delay)
        return self.hint

    async def close(self) -> None: ...


class DeepgramASR:
    """Deepgram live streaming STT over one long-lived WebSocket.

    Our own VAD decides turn boundaries, so Deepgram endpointing is off. At speech
    end we send `Finalize`, which flushes Deepgram's buffer and returns the last
    words immediately instead of waiting for its own silence timer.
    """

    URL = "wss://api.deepgram.com/v1/listen"

    def __init__(self, cfg: Config, on_partial: PartialCallback | None = None) -> None:
        if not cfg.deepgram_api_key:
            raise RuntimeError("DEEPGRAM_API_KEY is not set")
        self.cfg = cfg
        self.on_partial = on_partial
        self.ws = None
        self.final_parts: list[str] = []
        self.last_interim = ""          # fallback if Finalize is slow to answer
        self.fed_s = 0.0                # audio seconds sent; Deepgram timestamps use the same clock
        self.utt_start_s = 0.0          # results ending before this belong to an earlier utterance
        self.finalized = asyncio.Event()
        self.finalize_target_s = 0.0    # audio position a pending Finalize must cover
        self.stream_offset_s = 0.0      # fed_s when the current stream opened (its timestamps start at 0)
        self.reader: asyncio.Task | None = None
        self.keepalive: asyncio.Task | None = None
        self.reconnecting: asyncio.Task | None = None
        self.closing = False

    async def start(self) -> None:
        await self._connect()
        self.keepalive = asyncio.create_task(self._keepalive())

    async def _connect(self) -> None:
        import websockets

        params = (f"?model={self.cfg.deepgram_asr_model}&encoding=linear16&sample_rate=16000&channels=1"
                  "&interim_results=true&smart_format=true&punctuate=true&endpointing=false")
        ws = await websockets.connect(self.URL + params,
                                      additional_headers={"Authorization": f"Token {self.cfg.deepgram_api_key}"},
                                      max_size=None, ping_interval=20)
        self.stream_offset_s = self.fed_s
        self.ws = ws
        self.reader = asyncio.create_task(self._read(ws))

    def _lost(self, why: object) -> None:
        """The Deepgram stream is gone: drop audio and reconnect in the background."""
        if self.closing or (self.reconnecting and not self.reconnecting.done()):
            return
        log.warning("deepgram stream lost (%s); reconnecting", str(why)[:120])
        self.ws = None
        self.reconnecting = asyncio.create_task(self._reconnect())

    async def _reconnect(self) -> None:
        delay = 0.25
        while not self.closing:
            try:
                await self._connect()
                log.info("deepgram stream reconnected")
                return
            except Exception as e:
                log.warning("deepgram reconnect failed: %s", str(e)[:120])
                await asyncio.sleep(delay)
                delay = min(delay * 2, 4.0)

    async def _keepalive(self) -> None:
        while not self.closing:
            await asyncio.sleep(5)
            if self.ws is not None:
                try:
                    await self.ws.send(json.dumps({"type": "KeepAlive"}))
                except Exception as e:
                    self._lost(e)

    async def _read(self, ws) -> None:
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("type") != "Results":
                    continue
                alts = msg.get("channel", {}).get("alternatives", [{}])
                text = alts[0].get("transcript", "") if alts else ""
                end_s = self.stream_offset_s + float(msg.get("start", 0)) + float(msg.get("duration", 0))
                stale = end_s < self.utt_start_s  # late result for an earlier utterance
                if msg.get("is_final"):
                    if text and not stale:
                        self.final_parts.append(text)
                        self.last_interim = ""
                    # Only the answer to *our latest* Finalize counts: an older one (e.g. the
                    # warmup's) arriving late must not end the wait with words missing.
                    if msg.get("from_finalize") and not stale and end_s >= self.finalize_target_s - 0.25:
                        self.finalized.set()
                elif text and not stale:
                    self.last_interim = text
                    if self.on_partial:
                        await self.on_partial(" ".join(self.final_parts + [text]))
        except Exception as e:
            if ws is self.ws:
                self._lost(e)
            return
        if ws is self.ws:
            self._lost("closed by server")

    async def feed(self, pcm16: bytes) -> None:
        if self.ws is None:
            return  # reconnecting: this audio is dropped
        try:
            await self.ws.send(pcm16)
        except Exception as e:
            self._lost(e)
            return
        self.fed_s += len(pcm16) / 2 / 16000

    def begin_utterance(self) -> None:
        # The VAD confirms speech ~64 ms after it starts; keep a margin for words just before.
        self.utt_start_s = max(0.0, self.fed_s - 0.5)
        self.final_parts.clear()
        self.last_interim = ""
        self.finalized.clear()

    async def _send_finalize(self) -> None:
        if self.ws is None:
            raise ConnectionError("deepgram stream not connected")
        self.finalized.clear()
        self.finalize_target_s = self.fed_s
        await self.ws.send(json.dumps({"type": "Finalize"}))

    async def warmup(self) -> None:
        """The first Finalize on a new stream can take over 800 ms; pay it on silence before the first turn."""
        try:
            await self.feed(bytes(9600))                      # 300 ms of silence
            if self.ws is not None:
                await self._send_finalize()
                t0 = asyncio.get_running_loop().time()
                await asyncio.wait_for(self.finalized.wait(), 3.0)
                log.info("ASR warmup Finalize answered in %.0f ms", (asyncio.get_running_loop().time() - t0) * 1000)
        except Exception as e:
            log.warning("ASR warmup Finalize got no answer: %s", type(e).__name__)

    async def finalize(self, timeout: float = 0.8) -> str:
        try:
            await self._send_finalize()
            await asyncio.wait_for(self.finalized.wait(), timeout)
        except asyncio.TimeoutError:
            log.warning("Finalize timed out after %.0f ms; using finals + latest interim", timeout * 1000)
            if self.last_interim:
                self.final_parts.append(self.last_interim)
        except Exception as e:  # stream dropped: answer with what we have, reconnect behind
            self._lost(e)
            if self.last_interim:
                self.final_parts.append(self.last_interim)
        text = " ".join(self.final_parts).strip()
        self.final_parts.clear()
        self.last_interim = ""
        return text

    async def close(self) -> None:
        self.closing = True
        for t in (self.keepalive, self.reader, self.reconnecting):
            if t:
                t.cancel()
        if self.ws is not None:
            try:
                await self.ws.send(json.dumps({"type": "CloseStream"}))
                await self.ws.close()
            except Exception:
                pass


_WHISPER: dict[tuple, object] = {}


def _whisper(cfg: Config):
    """Loads the Whisper model once per process (call at server start, see main.py)."""
    key = (cfg.whisper_model, cfg.whisper_device, cfg.whisper_compute)
    if key not in _WHISPER:
        from . import gpu
        gpu.add_cuda_dlls()
        from faster_whisper import WhisperModel

        _WHISPER[key] = WhisperModel(cfg.whisper_model, device=cfg.whisper_device,
                                     compute_type=cfg.whisper_compute, download_root=cfg.model_cache)
    return _WHISPER[key]


class WhisperASR:
    """Local Whisper (faster-whisper on the GPU): no network round trip, and a transcript on demand.

    Audio is kept from shortly before the VAD's speech start. `transcribe_now` runs on the
    utterance so far (used at a pause), `finalize` on the whole utterance. A 3 s question takes
    ~100 ms with `small.en` on the test laptop's RTX 2060.
    """

    PREROLL_S = 0.3  # the VAD confirms speech ~64 ms after it starts; keep the first syllable
    KEEP_S = 30.0

    def __init__(self, cfg: Config, on_partial: PartialCallback | None = None) -> None:
        self.cfg = cfg
        self.model = _whisper(cfg)
        self.audio = bytearray()
        self.start_at: int | None = None  # byte offset of the current utterance in self.audio

    async def start(self) -> None: ...
    async def warmup(self) -> None: ...

    async def feed(self, pcm16: bytes) -> None:
        self.audio += pcm16
        excess = len(self.audio) - int(self.KEEP_S * 32000)
        if excess > 0:
            excess -= excess % 2
            del self.audio[:excess]
            if self.start_at is not None:
                self.start_at = max(0, self.start_at - excess)

    def begin_utterance(self) -> None:
        self.start_at = max(0, len(self.audio) - int(self.PREROLL_S * 32000))
        self.start_at -= self.start_at % 2

    def _transcribe(self, pcm: bytes) -> str:
        import numpy as np

        if len(pcm) < 3200:  # under 0.1 s
            return ""
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        t0 = time.perf_counter()
        from . import gpu

        with gpu.urgent():  # the user has paused: transcription goes first on the GPU
            segments, _ = self.model.transcribe(x, language="en", beam_size=1, without_timestamps=True,
                                                condition_on_previous_text=False, vad_filter=False)
            text = " ".join(s.text.strip() for s in segments).strip()
        log.debug("whisper: %.2f s of audio in %.0f ms: %r", len(x) / 16000, (time.perf_counter() - t0) * 1000, text)
        return text

    async def transcribe_now(self) -> str:
        if self.start_at is None:
            return ""
        return await asyncio.to_thread(self._transcribe, bytes(self.audio[self.start_at:]))

    def end_utterance(self) -> None:
        """The turn ended with a transcript from `transcribe_now` (only silence followed it)."""
        self.start_at = None

    async def finalize(self) -> str:
        text = await self.transcribe_now()
        self.start_at = None
        return text

    async def close(self) -> None: ...


async def preload(cfg: Config) -> None:
    """Loads and warms the local recogniser off the event loop, before any session opens."""
    if cfg.pick("asr") == "real" and cfg.asr_provider == "whisper":
        model = await asyncio.to_thread(_whisper, cfg)
        asr = WhisperASR(cfg)
        asr.model = model
        await asyncio.to_thread(asr._transcribe, bytes(32000))  # first call compiles kernels


def make_asr(cfg: Config, on_partial: PartialCallback | None = None):
    if cfg.pick("asr") != "real":
        return MockASR(cfg, on_partial)
    if cfg.asr_provider == "whisper":
        return WhisperASR(cfg, on_partial)
    if cfg.asr_provider != "deepgram":
        raise ValueError(f"unknown ASR_PROVIDER {cfg.asr_provider!r} (whisper | deepgram)")
    return DeepgramASR(cfg, on_partial)
