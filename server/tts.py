"""Text-to-speech adapters. Output is always 24 kHz mono 16-bit PCM.

Interface (frozen):
    async for pcm in tts.stream(sentence): ...
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from typing import AsyncIterator

import numpy as np

from .config import Config

log = logging.getLogger("tts")


class MockTTS:
    """A soft tone whose length follows the text, so playback and barge-in can be tested."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.rate = cfg.out_rate

    async def warmup(self) -> None: ...

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        await asyncio.sleep(self.cfg.mock_tts_first_ms / 1000)
        seconds = max(0.4, 0.28 * len(text.split()))
        n = int(seconds * self.rate)
        t = np.arange(n) / self.rate
        tone = 0.12 * np.sin(2 * math.pi * 330 * t) * np.minimum(1, np.minimum(t, seconds - t) * 20)
        pcm = (tone * 32767).astype(np.int16).tobytes()
        step = self.rate // 10 * 2  # 100 ms per chunk
        for i in range(0, len(pcm), step):
            yield pcm[i:i + step]
            await asyncio.sleep(0.01)  # synthesis runs ~10x faster than real time


class DeepgramTTS:
    """Deepgram Aura over HTTP with a streamed response body.

    One request per sentence. The shared client keeps the TLS connection alive,
    so only the first request pays the handshake.
    """

    URL = "https://api.deepgram.com/v1/speak"

    def __init__(self, cfg: Config) -> None:
        if not cfg.deepgram_api_key:
            raise RuntimeError("DEEPGRAM_API_KEY is not set")
        import httpx

        self.cfg = cfg
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0),
                                        headers={"Authorization": f"Token {cfg.deepgram_api_key}"})
        self.params = {"model": cfg.deepgram_tts_model, "encoding": "linear16",
                       "sample_rate": str(cfg.out_rate), "container": "none"}

    async def warmup(self) -> None:
        try:
            async for _ in self.stream("Hi."):
                pass
        except Exception:
            pass

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        import httpx

        # A kept-alive connection the server has already closed fails before any byte
        # arrives; retry once on a fresh connection. Never retry after audio has started.
        for attempt in (1, 2):
            started = False
            try:
                async for chunk in self._stream_once(text):
                    started = True
                    yield chunk
                return
            except httpx.TransportError as e:
                if started or attempt == 2:
                    raise
                log.warning("TTS connection dropped before audio (%s); retrying", type(e).__name__)

    async def _stream_once(self, text: str) -> AsyncIterator[bytes]:
        odd = b""
        async with self.client.stream("POST", self.URL, params=self.params, json={"text": text}) as r:
            if r.status_code != 200:
                body = await r.aread()
                raise RuntimeError(f"Deepgram TTS {r.status_code}: {body[:200]!r}")
            async for chunk in r.aiter_bytes(4800):
                chunk = odd + chunk
                cut = len(chunk) - (len(chunk) % 2)  # keep whole 16-bit samples
                odd = chunk[cut:]
                if cut:
                    yield chunk[:cut]


class DeepgramWSTTS:
    """Deepgram Aura over one kept-open WebSocket per session.

    Measured on our connection: first audio ~510 ms after the text is sent, against ~890 ms for
    a new HTTP request per sentence, because no request setup is paid per sentence.

    Each sentence is `Speak` + `Flush`; audio frames follow until `Flushed`. If a
    sentence is abandoned mid-way (barge-in), its remaining audio is still queued on
    the socket, so the next sentence first sends `Clear` and discards frames until
    `Cleared`. A dropped socket is reopened and the sentence retried once, unless
    audio for it had already started.
    """

    URL = "wss://api.deepgram.com/v1/speak"

    def __init__(self, cfg: Config) -> None:
        if not cfg.deepgram_api_key:
            raise RuntimeError("DEEPGRAM_API_KEY is not set")
        self.cfg = cfg
        self.ws = None
        self.dirty = False                 # an abandoned sentence may have audio still queued
        self.lock = asyncio.Lock()         # one sentence on the socket at a time

    async def _connect(self) -> None:
        import websockets

        url = (f"{self.URL}?model={self.cfg.deepgram_tts_model}&encoding=linear16"
               f"&sample_rate={self.cfg.out_rate}")
        self.ws = await websockets.connect(url, max_size=None, ping_interval=20,
                                           additional_headers={"Authorization": f"Token {self.cfg.deepgram_api_key}"})
        self.dirty = False

    async def _drop(self) -> None:
        ws, self.ws = self.ws, None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def warmup(self) -> None:
        try:
            async for _ in self.stream("Hi."):
                pass
        except Exception as e:
            log.warning("TTS warmup failed: %s", e)

    async def _clear(self) -> None:
        await self.ws.send(json.dumps({"type": "Clear"}))
        while True:
            m = await asyncio.wait_for(self.ws.recv(), 2.0)
            if isinstance(m, str) and json.loads(m).get("type") == "Cleared":
                break
        self.dirty = False

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        async with self.lock:
            for attempt in (1, 2):
                started = False
                try:
                    if self.ws is None:
                        await self._connect()
                    if self.dirty:
                        await self._clear()
                    await self.ws.send(json.dumps({"type": "Speak", "text": text}))
                    await self.ws.send(json.dumps({"type": "Flush"}))
                    self.dirty = True          # stays set if the consumer abandons us mid-sentence
                    odd = b""
                    while True:
                        m = await asyncio.wait_for(self.ws.recv(), 10.0)
                        if isinstance(m, bytes):
                            chunk = odd + m
                            cut = len(chunk) - (len(chunk) % 2)  # keep whole 16-bit samples
                            odd = chunk[cut:]
                            if cut:
                                started = True
                                yield chunk[:cut]
                            continue
                        kind = json.loads(m).get("type")
                        if kind == "Flushed":
                            self.dirty = False
                            return
                        if kind == "Warning" or kind == "Error":
                            log.warning("Deepgram TTS %s: %s", kind, m[:200])
                except (asyncio.CancelledError, GeneratorExit):
                    raise
                except Exception as e:
                    await self._drop()
                    if started or attempt == 2:
                        raise
                    log.warning("TTS socket failed before audio (%s); reconnecting", type(e).__name__)

    async def close(self) -> None:
        await self._drop()


_PIPER: dict[str, tuple] = {}


def _piper_voice(path: str) -> tuple:
    """Loads a Piper voice once per process (~1-2 s), shared by all sessions with one lock.

    Call it at server start (see main.py) so no session pays the load on the event loop.
    """
    if path not in _PIPER:
        try:
            from piper_tts import PiperVoice
        except ImportError:  # piper-tts < 1.9 names the package `piper`
            from piper import PiperVoice
        _PIPER[path] = (PiperVoice.load(path), asyncio.Lock(), [False])
    return _PIPER[path]


async def preload(cfg: Config) -> None:
    """Loads and warms local TTS off the event loop, before any session opens."""
    if cfg.pick("tts") == "real" and cfg.tts_provider == "piper":
        await asyncio.to_thread(_piper_voice, cfg.piper_voice)
        await PiperTTS(cfg).warmup()


class PiperTTS:
    """Local neural TTS (Piper, ONNX on the CPU): no network round trip.

    Measured on the test laptop (i7-9750H): a 35-character sentence takes ~120 ms to
    synthesise, against ~530 ms to first audio from Deepgram over the network. Piper
    returns a whole sentence at once, which is fine because the chunker already hands
    over short first pieces. Audio is resampled from the voice's rate to 24 kHz.
    """

    CHUNK_S = 0.1

    def __init__(self, cfg: Config) -> None:
        from pathlib import Path

        if not Path(cfg.piper_voice).exists():
            raise RuntimeError(f"Piper voice not found at {cfg.piper_voice}. Run: python scripts/download_model.py")
        self.cfg = cfg
        self.voice, self.lock, self.warmed = _piper_voice(cfg.piper_voice)

    def _synth(self, text: str) -> bytes:
        parts, rate = [], self.voice.config.sample_rate
        for chunk in self.voice.synthesize(text):
            parts.append(chunk.audio_int16_array)
            rate = chunk.sample_rate
        if not parts:
            return b""
        x = np.concatenate(parts).astype(np.float32)
        out = self.cfg.out_rate
        if rate != out:
            n = int(round(len(x) * out / rate))
            x = np.interp(np.arange(n) * (rate / out), np.arange(len(x)), x)
        return np.clip(x, -32768, 32767).astype(np.int16).tobytes()

    async def warmup(self) -> None:
        """The first synthesis loads kernels (~1.3 s); pay it once per process, before the first turn."""
        if not self.warmed[0]:
            async with self.lock:
                await asyncio.to_thread(self._synth, "Hello there.")
            self.warmed[0] = True

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        async with self.lock:
            pcm = await asyncio.to_thread(self._synth, text)
        step = int(self.cfg.out_rate * self.CHUNK_S) * 2
        for i in range(0, len(pcm), step):
            yield pcm[i:i + step]


def make_tts(cfg: Config):
    if cfg.pick("tts") != "real":
        return MockTTS(cfg)
    if cfg.tts_provider == "piper":
        return PiperTTS(cfg)
    if cfg.tts_provider != "deepgram":
        raise ValueError(f"unknown TTS_PROVIDER {cfg.tts_provider!r} (piper | deepgram)")
    return DeepgramTTS(cfg) if cfg.tts_transport == "http" else DeepgramWSTTS(cfg)
