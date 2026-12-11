"""Speech-to-text adapters.

Interface (frozen):
    await asr.start()                 open connections
    await asr.feed(pcm16: bytes)      push 16 kHz mono PCM continuously
    asr.begin_utterance()             VAD saw speech start: clear old text
    await asr.finalize() -> str       VAD saw speech end: return the final transcript
    await asr.close()
"""

from __future__ import annotations

import asyncio
import json
import logging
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
        self.finalized = asyncio.Event()
        self.reader: asyncio.Task | None = None
        self.keepalive: asyncio.Task | None = None

    async def start(self) -> None:
        import websockets

        params = (f"?model={self.cfg.deepgram_asr_model}&encoding=linear16&sample_rate=16000&channels=1"
                  "&interim_results=true&smart_format=true&punctuate=true&endpointing=false")
        self.ws = await websockets.connect(self.URL + params,
                                           additional_headers={"Authorization": f"Token {self.cfg.deepgram_api_key}"},
                                           max_size=None, ping_interval=20)
        self.reader = asyncio.create_task(self._read())
        self.keepalive = asyncio.create_task(self._keepalive())

    async def _keepalive(self) -> None:
        while True:
            await asyncio.sleep(5)
            try:
                await self.ws.send(json.dumps({"type": "KeepAlive"}))
            except Exception:
                return

    async def _read(self) -> None:
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if msg.get("type") != "Results":
                    continue
                alts = msg.get("channel", {}).get("alternatives", [{}])
                text = alts[0].get("transcript", "") if alts else ""
                if msg.get("is_final"):
                    if text:
                        self.final_parts.append(text)
                    if msg.get("from_finalize"):
                        self.finalized.set()
                elif text and self.on_partial:
                    await self.on_partial(" ".join(self.final_parts + [text]))
        except Exception as e:
            log.warning("deepgram reader stopped: %s", e)

    async def feed(self, pcm16: bytes) -> None:
        if self.ws is not None:
            await self.ws.send(pcm16)

    def begin_utterance(self) -> None:
        self.final_parts.clear()
        self.finalized.clear()

    async def finalize(self, timeout: float = 0.8) -> str:
        self.finalized.clear()
        await self.ws.send(json.dumps({"type": "Finalize"}))
        try:
            await asyncio.wait_for(self.finalized.wait(), timeout)
        except asyncio.TimeoutError:
            log.warning("Finalize timed out after %.0f ms; using text so far", timeout * 1000)
        text = " ".join(self.final_parts).strip()
        self.final_parts.clear()
        return text

    async def close(self) -> None:
        for t in (self.keepalive, self.reader):
            if t:
                t.cancel()
        if self.ws is not None:
            try:
                await self.ws.send(json.dumps({"type": "CloseStream"}))
                await self.ws.close()
            except Exception:
                pass


def make_asr(cfg: Config, on_partial: PartialCallback | None = None):
    return DeepgramASR(cfg, on_partial) if cfg.pick("asr") == "real" else MockASR(cfg, on_partial)
