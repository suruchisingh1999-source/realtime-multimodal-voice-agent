"""One WebSocket connection = one Session: the orchestrator.

Three decoupled loops run per session:
    ingest  - reads the socket: audio goes to VAD + ASR, frames to the vision buffer
    respond - one task per user turn: ASR final -> frames -> VLM tokens -> chunker -> TTS
    egress  - the only writer of audio to the socket, fed by a queue

Turn states: LISTENING -> THINKING (speech_end) -> SPEAKING (first audio) -> LISTENING.
A speech_start while THINKING or SPEAKING is a barge-in: the turn's task is cancelled,
queued audio is dropped, and the client is told to flush its player.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import struct
import uuid

from fastapi import WebSocket, WebSocketDisconnect

from .asr import make_asr
from .bus import EventBus, now_ms
from .chunker import SentenceChunker
from .config import Config
from .llm import make_vlm
from .metrics import TurnMetrics
from .tts import make_tts
from .vad import VAD, RATE, load_model
from .vision import VisionBuffer

log = logging.getLogger("session")

LISTENING, THINKING, SPEAKING = "LISTENING", "THINKING", "SPEAKING"
_END = object()


class Session:
    def __init__(self, ws: WebSocket, cfg: Config) -> None:
        self.ws = ws
        self.cfg = cfg
        self.id = uuid.uuid4().hex[:8]
        self.bus = EventBus()
        backends = {k: cfg.pick(k) for k in ("asr", "vlm", "tts")}
        self.metrics = TurnMetrics(self.bus, self.id, cfg.metrics_dir, backends)
        self.vad = VAD(load_model(cfg.vad_model_path), cfg.vad_threshold, cfg.vad_silence_ms,
                       cfg.vad_min_speech_ms, cfg.barge_in_threshold, cfg.barge_in_min_ms)
        self.asr = make_asr(cfg, on_partial=self._on_partial)
        self.vlm = make_vlm(cfg)
        self.tts = make_tts(cfg)
        self.vision = VisionBuffer(cfg.vision_policy, cfg.frame_diff_threshold, cfg.max_images_per_turn,
                                   cfg.keyframe_window_s, cfg.image_max_side)
        self.state = LISTENING
        self.turn = 0
        self.history: list[tuple[str, str]] = []
        self.turn_task: asyncio.Task | None = None
        self.audio_q: asyncio.Queue = asyncio.Queue()
        self.send_lock = asyncio.Lock()
        self.audio_sent_turns: set[int] = set()
        self.gen_done: set[int] = set()
        self.played_done: set[int] = set()
        self.finished: set[int] = set()
        self.cancel_t: dict[int, float] = {}
        self.carry_text = ""          # words from a turn cut off before it spoke
        self.last_text = {}           # turn -> transcript

    # ---------- plumbing ----------
    async def send_json(self, obj: dict) -> None:
        async with self.send_lock:
            await self.ws.send_text(json.dumps(obj))

    async def set_state(self, state: str) -> None:
        self.state = state
        self.vad.strict = state == SPEAKING
        await self.send_json({"type": "state", "state": state, "turn": self.turn})

    async def _notify(self, name: str, turn: int, **data) -> None:
        await self.bus.emit(name, turn, **data)
        await self.send_json({"type": "event", "name": name, "turn": turn, **data})

    async def _on_partial(self, text: str) -> None:
        await self.send_json({"type": "transcript", "final": False, "text": text, "turn": self.turn})

    # ---------- main ----------
    async def run(self) -> None:
        await self.asr.start()
        await self.send_json({"type": "hello", "session": self.id, "config": {
            "backends": self.metrics.backend, "vad_silence_ms": self.cfg.vad_silence_ms,
            "vision_policy": self.cfg.vision_policy, "out_rate": self.cfg.out_rate}})
        warm = asyncio.create_task(self._warmup())
        egress = asyncio.create_task(self._egress())
        try:
            await self._ingest()
        except WebSocketDisconnect:
            pass
        finally:
            for t in (warm, egress, self.turn_task):
                if t:
                    t.cancel()
            for turn in list(self.metrics.turns):
                self._finish(turn, send=False)
            await self.asr.close()
            log.info("session %s closed after %d turns", self.id, self.turn)

    async def _warmup(self) -> None:
        await asyncio.gather(self.vlm.warmup(), self.tts.warmup(), return_exceptions=True)

    async def _ingest(self) -> None:
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()
            if msg.get("bytes") is not None:
                await self._on_audio(msg["bytes"])
            elif msg.get("text") is not None:
                try:
                    await self._on_control(json.loads(msg["text"]))
                except (ValueError, KeyError, OSError) as e:  # bad JSON, bad frame: drop it, keep the session
                    log.warning("ignored malformed message: %s", e)
                    await self.send_json({"type": "warning", "message": f"ignored malformed message: {e}"[:200]})

    async def _on_control(self, m: dict) -> None:
        kind = m.get("type")
        if kind == "frame":
            kept = await asyncio.to_thread(self.vision.add, base64.b64decode(m["data"]))
            if kept:
                await self.send_json({"type": "vision", **self.vision.stats.as_dict()})
        elif kind == "hint":  # benchmark only: scripted transcript for the mock ASR
            if hasattr(self.asr, "hint"):
                self.asr.hint = m.get("text", self.asr.hint)
        elif kind == "playback_started":
            await self.bus.emit("playback_started", m.get("turn", 0), client_ms=m.get("client_ms"))
            if m.get("turn") == self.turn and self.state == THINKING:
                await self.set_state(SPEAKING)
        elif kind == "playback_ended":
            turn = m.get("turn", 0)
            self.played_done.add(turn)
            if turn in self.gen_done:
                self._finish(turn)
            if turn == self.turn and self.state == SPEAKING:
                await self.set_state(LISTENING)
        elif kind == "playback_flushed":
            turn = m.get("turn", 0)
            if turn in self.cancel_t:
                await self.bus.emit("playback_flushed", turn, ms=round(now_ms() - self.cancel_t[turn], 1))
            self._finish(turn)

    # ---------- ingestion: audio -> VAD + ASR ----------
    async def _on_audio(self, pcm: bytes) -> None:
        await self.asr.feed(pcm)
        for ev in self.vad.push(pcm):
            if ev.kind == "start":
                if self.state in (THINKING, SPEAKING) and self.turn_task and not self.turn_task.done():
                    await self._barge_in(ev)
                elif self.state == SPEAKING:  # generation done, audio still playing on the client
                    await self._barge_in(ev)
                for t in [t for t in self.metrics.turns if t not in self.finished and t in self.gen_done]:
                    self._finish(t)
                self.turn += 1
                self.asr.begin_utterance()
                await self._notify("speech_start", self.turn)
                await self.set_state(LISTENING)
            else:
                await self._notify("speech_end", self.turn, silence_ms=self.cfg.vad_silence_ms,
                                   audio_pos_ms=round(ev.speech_sample * 1000 / RATE))
                await self.set_state(THINKING)
                self.turn_task = asyncio.create_task(self._respond(self.turn))

    async def _barge_in(self, ev) -> None:
        turn = self.turn
        t0 = now_ms()
        self.cancel_t[turn] = t0
        spoke = turn in self.audio_sent_turns
        await self.send_json({"type": "cancel", "turn": turn})          # client flushes first
        await self.bus.emit("cancel", turn, vad_prob=round(self.vad.last_prob, 3), had_audio=spoke)
        if self.turn_task and not self.turn_task.done():
            self.turn_task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(self.turn_task), 0.5)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        self._drop_audio(turn)
        await self.bus.emit("generation_cancelled", turn, ms=round(now_ms() - t0, 2))
        if not spoke:
            self.carry_text = self.last_text.get(turn, "")  # user paused mid-sentence: keep their words
        self.gen_done.add(turn)

    def _drop_audio(self, turn: int) -> None:
        kept = []
        while not self.audio_q.empty():
            item = self.audio_q.get_nowait()
            if item[1] is _END or item[0] != turn:
                kept.append(item)
        for item in kept:
            self.audio_q.put_nowait(item)

    # ---------- inference: one task per turn ----------
    async def _respond(self, turn: int) -> None:
        response = ""
        try:
            text = (await self.asr.finalize()).strip()
            if self.carry_text:
                text, self.carry_text = f"{self.carry_text} {text}".strip(), ""
            self.last_text[turn] = text
            await self._notify("transcript_final", turn, text=text)
            if not text:
                self.gen_done.add(turn)
                await self.set_state(LISTENING)
                self._finish(turn)
                return

            frames = self.vision.select()
            images = await asyncio.to_thread(self.vision.encode, frames)
            await self.bus.emit("keyframes", turn, policy=self.vision.policy, images_sent=len(images),
                                image_bytes=sum(len(i) for i in images), **self.vision.stats.as_dict())

            sentences: asyncio.Queue = asyncio.Queue()
            speaker = asyncio.create_task(self._speak(turn, sentences))
            chunker = SentenceChunker()
            first_token = True
            try:
                async for tok in self.vlm.stream(text, images, self.history):
                    if first_token:
                        first_token = False
                        await self.bus.emit("llm_first_token", turn)
                    response += tok
                    for s in chunker.push(tok):
                        await sentences.put(s)
                for s in chunker.flush():
                    await sentences.put(s)
            finally:
                await sentences.put(None)
            await speaker
            self.history.append((text, response.strip()))
            await self._notify("turn_done", turn, response=response.strip(), usage=self.vlm.last_usage)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("turn %d failed", turn)
            await self._notify("turn_done", turn, response=response, error=str(e)[:300])
            await self.set_state(LISTENING)
        finally:
            self.gen_done.add(turn)
            await self.audio_q.put((turn, _END))
            if turn in self.played_done:
                self._finish(turn)

    async def _speak(self, turn: int, sentences: asyncio.Queue) -> None:
        first_sentence, first_byte = True, True
        while (s := await sentences.get()) is not None:
            if first_sentence:
                first_sentence = False
                await self.bus.emit("first_sentence", turn, chars=len(s))
            await self.send_json({"type": "assistant_text", "turn": turn, "text": s})
            async for pcm in self.tts.stream(s):
                if first_byte:
                    first_byte = False
                    await self.bus.emit("tts_first_byte", turn)
                await self.audio_q.put((turn, pcm))

    # ---------- rendering: the only audio writer ----------
    async def _egress(self) -> None:
        while True:
            item = await self.audio_q.get()
            turn, payload = item
            if payload is _END:
                await self.send_json({"type": "audio_end", "turn": turn})
                continue
            if turn in self.cancel_t:
                continue
            if turn not in self.audio_sent_turns:
                self.audio_sent_turns.add(turn)
                await self.bus.emit("first_audio_sent", turn)
            async with self.send_lock:
                await self.ws.send_bytes(struct.pack("<I", turn) + payload)

    def _finish(self, turn: int, send: bool = True) -> None:
        if turn in self.finished or turn not in self.metrics.turns:
            return
        self.finished.add(turn)
        rec = self.metrics.finish(turn)
        if send and rec:
            asyncio.create_task(self._safe_send({"type": "metrics", "record": rec}))

    async def _safe_send(self, obj: dict) -> None:
        try:
            await self.send_json(obj)
        except Exception:
            pass
