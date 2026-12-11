"""Text-to-speech adapters. Output is always 24 kHz mono 16-bit PCM.

Interface (frozen):
    async for pcm in tts.stream(sentence): ...
"""

from __future__ import annotations

import asyncio
import math
from typing import AsyncIterator

import numpy as np

from .config import Config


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


def make_tts(cfg: Config):
    return DeepgramTTS(cfg) if cfg.pick("tts") == "real" else MockTTS(cfg)
