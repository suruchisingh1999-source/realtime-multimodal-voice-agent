"""One WebSocket connection = one Session: the orchestrator.

Three decoupled loops run per session:
    ingest  - reads the socket: audio goes to VAD + ASR, frames to the vision buffer
    respond - one task per user turn: ASR final -> frames -> VLM tokens -> chunker -> TTS
    egress  - the only writer of audio to the socket, fed by a queue

Turn states: LISTENING -> THINKING (speech_end) -> SPEAKING (first audio) -> LISTENING.
A speech_start while THINKING or SPEAKING is a barge-in: the turn's task is cancelled,
queued audio is dropped, and the client is told to flush its player.

Early start (local recogniser only): when the user has been silent for EARLY_START_MS, well
before the VAD's 300 ms end of turn, the utterance so far is transcribed on the GPU and the
answer starts generating, with its audio, client messages and events held back. If the user
stays silent until the end of turn, the transcript cannot change (only silence followed it), so
the held answer is released at once, with its events at their real times. If they speak again,
it is discarded. Cloud transcripts are never used this way: Deepgram's partial results arrive
about once per second of audio, so at a pause they usually miss the last words.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import struct
import time
import uuid

from fastapi import WebSocket, WebSocketDisconnect

from .asr import make_asr
from .bus import EventBus, now_ms
from .chunker import SentenceChunker
from . import gpu
from .config import Config
from .llm import make_vlm
from .metrics import TurnMetrics
from .tts import make_tts
from .vad import VAD, RATE, load_model
from .vision import VisionBuffer

log = logging.getLogger("session")

LISTENING, THINKING, SPEAKING = "LISTENING", "THINKING", "SPEAKING"
_END = object()


class _Answer:
    """One answer being generated. Until `live`, its audio, client messages and events are held."""

    def __init__(self, turn: int, text: str, live: bool) -> None:
        self.turn, self.text, self.live = turn, text, live
        self.task: asyncio.Task | None = None
        self.held: list[tuple] = []      # ("event", name, t, data) | ("json", obj) | ("audio", pcm)
        self.t0 = now_ms()


class Session:
    def __init__(self, ws: WebSocket, cfg: Config) -> None:
        self.ws = ws
        self.cfg = cfg
        self.id = uuid.uuid4().hex[:8]
        self.bus = EventBus()
        backends = {k: cfg.pick(k) for k in ("asr", "vlm", "tts")}
        self.metrics = TurnMetrics(self.bus, self.id, cfg.metrics_dir, backends)
        self.asr = make_asr(cfg, on_partial=self._on_partial)
        self.vad = VAD(load_model(cfg.vad_model_path), cfg.vad_threshold, cfg.vad_silence_ms,
                       cfg.vad_min_speech_ms, cfg.barge_in_threshold, cfg.barge_in_min_ms,
                       pause_ms=cfg.early_start_ms if hasattr(self.asr, "transcribe_now") else 0)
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
        self.early: tuple | None = None    # (turn, task) transcribing at the user's pause
        self.early_answer: _Answer | None = None
        self.gpu_warm = cfg.uses_gpu()
        # Image prefix computed ahead by the local VLM: (frames, encoded images, monotonic time).
        # The time is kept for debugging only; a cached view is reused for as long as it matches.
        self.prefetched: tuple | None = None
        self.prefetch_task: asyncio.Task | None = None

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
            for t in (warm, egress, self.turn_task, self.early and self.early[1],
                      self.early_answer and self.early_answer.task):
                if t:
                    t.cancel()
            for turn in list(self.metrics.turns):
                self._finish(turn, send=False)
            await self.asr.close()
            if hasattr(self.tts, "close"):
                await self.tts.close()
            log.info("session %s closed after %d turns", self.id, self.turn)

    async def _warmup(self) -> None:
        await asyncio.gather(self.vlm.warmup(), self.tts.warmup(), self.asr.warmup(), return_exceptions=True)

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
            self._maybe_prefetch()
        elif kind == "hint":  # benchmark only: scripted transcript for the mock ASR
            if hasattr(self.asr, "hint"):
                self.asr.hint = m.get("text", self.asr.hint)
        elif kind == "playback_started":
            await self.bus.emit("playback_started", m.get("turn", 0), client_ms=m.get("client_ms"),
                                last_word_ms=m.get("last_word_ms"))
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
        events = self.vad.push(pcm)
        if (self.gpu_warm and self.vad.in_speech and self.vad.run == 0
                and gpu.since_last_warm_up() > 1.2):
            gpu.warm_up()                         # keep the clocks up while the user speaks
        for ev in events:
            if ev.kind == "pause":
                self._drop_early("superseded")
                self.early = (self.turn, asyncio.create_task(self._early_start(self.turn)))
                continue
            if ev.kind == "resume":
                self._drop_early("speech resumed")
                continue
            if ev.kind == "start":
                if self.state in (THINKING, SPEAKING) and self.turn_task and not self.turn_task.done():
                    await self._barge_in(ev)
                elif self.state == SPEAKING:  # generation done, audio still playing on the client
                    await self._barge_in(ev)
                # A cancelled turn waits for the client's flush ack (its playback_flushed handler
                # finishes it, with a 2 s fallback), so the ack time lands in its metrics.
                for t in [t for t in self.metrics.turns
                          if t not in self.finished and t in self.gen_done and t not in self.cancel_t]:
                    self._finish(t)
                if self.gpu_warm:
                    gpu.warm_up()                 # clocks up before the pause, see gpu.warm_up
                self.turn += 1
                self._maybe_prefetch()
                self.asr.begin_utterance()
                await self._notify("speech_start", self.turn)
                await self.set_state(LISTENING)
            else:
                await self._notify("speech_end", self.turn, silence_ms=self.cfg.vad_silence_ms,
                                   audio_pos_ms=round(ev.speech_sample * 1000 / RATE))
                await self.set_state(THINKING)
                self.turn_task = asyncio.create_task(self._respond(self.turn))

    # ---------- image prefetch ----------
    def _maybe_prefetch(self) -> None:
        """Lets the local VLM encode the current frames and prefill the image part of its
        prompt while the user is still talking, so the turn itself only runs the question.
        Redone when the view changes and at least once a second, so the image a turn uses is
        never more than ~2 s old. The frame filter cannot be trusted to notice every change
        on a moving camera (one card swapped for another while the person sways), so freshness
        is enforced by age. Transcription has priority on the GPU (gpu.urgent), so a refresh
        running at the user's pause delays it by at most one prefill (~75 ms for one image)."""
        if (not hasattr(self.vlm, "prefetch") or self.state != LISTENING or self.vad.paused
                or (self.vad.in_speech and self.vad.run > 0)   # user went quiet: a pause may follow
                or (self.prefetch_task and not self.prefetch_task.done())):
            return
        frames = self.vision.select()
        if not frames:
            return
        p = self.prefetched
        if p and (p[0][-1] is self.vision.latest or (            # nothing newer to prefetch
                self.vision.same_view(frames, p[0])
                and self.vision.clock() - p[0][-1].t < self.PREFETCH_REFRESH_S)):
            return
        self.prefetch_task = asyncio.create_task(self._prefetch(frames))

    async def _prefetch(self, frames: list) -> None:
        try:
            images = await asyncio.to_thread(self.vision.encode, frames)
            if await self.vlm.prefetch(images, self.history):
                self.prefetched = (frames, images, time.monotonic())
        except Exception:  # an optimisation only: the turn computes the prefix itself
            log.exception("image prefetch failed")

    PREFETCH_REFRESH_S = 0.8  # prefetch the newest frame again after this long
    PREFETCH_REUSE_S = 2.0    # a turn uses a prefetched view only if its newest frame is this recent

    async def _images_for_turn(self) -> tuple[list, list[bytes]]:
        """The frames for this turn, preferring ones whose prefix the VLM already holds.

        A prefetch still running is awaited (it finishes sooner than starting over). Its
        frames are used if the newest of them is at most PREFETCH_REUSE_S old, even if the
        camera moved a little since: recomputing images in the turn cost ~400 ms in a live
        session. Older ones are never reused, whatever the filter says (see _maybe_prefetch)."""
        task = self.prefetch_task
        if task and not task.done():
            with contextlib.suppress(Exception):
                await asyncio.shield(task)
        frames = self.vision.select()
        p = self.prefetched
        if p and (p[0][-1] is self.vision.latest
                  or self.vision.clock() - p[0][-1].t <= self.PREFETCH_REUSE_S):
            return p[0], p[1]
        return frames, await asyncio.to_thread(self.vision.encode, frames)

    # ---------- early start ----------
    def _with_carry(self, text: str) -> str:
        return f"{self.carry_text} {text}".strip() if self.carry_text else text.strip()

    async def _early_start(self, turn: int) -> str:
        gpu.stop_warm_up()
        text = self._with_carry(await self.asr.transcribe_now())
        if text and self.vad.paused and self.turn == turn and self.state == LISTENING:
            ans = _Answer(turn, text, live=False)
            ans.task = asyncio.create_task(self._generate(ans))
            self.early_answer = ans
        return text

    def _drop_early(self, why: str) -> None:
        early, ans = self.early, self.early_answer
        self.early = self.early_answer = None
        if early and not early[1].done():
            early[1].cancel()
        if ans and ans.task and not ans.task.done():
            ans.task.cancel()
            log.info("turn %d: early answer dropped (%s)", ans.turn, why)

    async def _release(self, ans: _Answer) -> None:
        """Makes a held answer live: its audio first (synchronously, so it stays ahead of new
        audio), then its client messages and its events at their original times."""
        held, ans.held = ans.held, []
        for item in held:
            if item[0] == "audio":
                self.audio_q.put_nowait((ans.turn, item[1]))
        ans.live = True
        for item in held:
            if item[0] == "event":
                await self.bus.emit(item[1], ans.turn, at=item[2], **item[3])
            elif item[0] == "json":
                await self.send_json(item[1])

    async def _emit(self, ans: _Answer, name: str, **data) -> None:
        if ans.live:
            await self.bus.emit(name, ans.turn, **data)
        else:
            ans.held.append(("event", name, now_ms(), data))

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
        asyncio.get_running_loop().call_later(2.0, self._finish, turn)  # if the flush ack never comes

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
        """End of turn: release the early answer if there is one, else transcribe and answer."""
        early = self.early if self.early and self.early[0] == turn else None
        ans = self.early_answer if self.early_answer and self.early_answer.turn == turn else None
        self.early = self.early_answer = None
        text = None
        if early is not None:
            try:
                text = await asyncio.shield(early[1])
                self.asr.end_utterance()
            except asyncio.CancelledError:
                if not early[1].cancelled():
                    if ans:
                        ans.task.cancel()
                    raise                       # this turn was cancelled (barge-in)
            except Exception:
                log.exception("early transcription failed")
        if ans is not None and ans.text == text and not ans.task.done():
            self.carry_text = ""
            self.last_text[turn] = text
            await self._notify("transcript_final", turn, text=text)
            await self.bus.emit("early_start", turn, used=True, head_start_ms=round(now_ms() - ans.t0, 1))
            await self._release(ans)
            try:
                await asyncio.shield(ans.task)
            except asyncio.CancelledError:
                if not ans.task.done():         # barge-in: stop the generation too
                    ans.task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await ans.task
                raise
            return
        if ans is not None:
            ans.task.cancel()
        if text is None:
            gpu.stop_warm_up()
            text = self._with_carry(await self.asr.finalize())
        self.carry_text = ""
        self.last_text[turn] = text
        await self._notify("transcript_final", turn, text=text)
        await self._generate(_Answer(turn, text, live=True))

    async def _generate(self, ans: _Answer) -> None:
        turn, text, response = ans.turn, ans.text, ""
        try:
            if not text:
                self.gen_done.add(turn)
                await self.set_state(LISTENING)
                self._finish(turn)
                return

            frames, images = await self._images_for_turn()
            prefix = {"image_prefix_ready": self.vlm.has_prefix(images, self.history)} \
                if hasattr(self.vlm, "has_prefix") else {}
            await self._emit(ans, "keyframes", policy=self.vision.policy, images_sent=len(images),
                             image_bytes=sum(len(i) for i in images), **prefix, **self.vision.stats.as_dict())

            sentences: asyncio.Queue = asyncio.Queue()
            speaker = asyncio.create_task(self._speak(ans, sentences))
            local_tts = self.cfg.first_piece_chars() < 24
            chunker = SentenceChunker(first_min_chars=self.cfg.first_piece_chars(),
                                      first_max_chars=24 if local_tts else 48)
            first_token = True
            try:
                async for tok in self.vlm.stream(text, images, self.history):
                    if first_token:
                        first_token = False
                        await self._emit(ans, "llm_first_token")
                    response += tok
                    for s in chunker.push(tok):
                        await sentences.put(s)
                for s in chunker.flush():
                    await sentences.put(s)
            except asyncio.CancelledError:
                speaker.cancel()
                raise
            finally:
                await sentences.put(None)
            await speaker
            while not ans.live:                 # finished during the pause: wait for the end of turn
                await asyncio.sleep(0.01)
            self.history.append((text, response.strip()))
            await self._notify("turn_done", turn, response=response.strip(), usage=self.vlm.last_usage)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if not ans.live:
                raise                           # an early answer that failed: the end of turn starts over
            log.exception("turn %d failed", turn)
            await self._notify("turn_done", turn, response=response, error=str(e)[:300])
            await self.set_state(LISTENING)
        finally:
            if ans.live:                        # a dropped early answer leaves no trace
                self.gen_done.add(turn)
                await self.audio_q.put((turn, _END))
                if turn in self.played_done:
                    self._finish(turn)

    async def _speak(self, ans: _Answer, sentences: asyncio.Queue) -> None:
        turn = ans.turn
        first_sentence, first_byte = True, True
        while (s := await sentences.get()) is not None:
            if first_sentence:
                first_sentence = False
                await self._emit(ans, "first_sentence", chars=len(s))
            msg = {"type": "assistant_text", "turn": turn, "text": s}
            if ans.live:
                await self.send_json(msg)
            else:
                ans.held.append(("json", msg))
            # aclosing: on barge-in the TTS stream is closed now, not whenever it is garbage-collected
            async with contextlib.aclosing(self.tts.stream(s)) as audio:
                async for pcm in audio:
                    if first_byte:
                        first_byte = False
                        await self._emit(ans, "tts_first_byte")
                    if ans.live:
                        await self.audio_q.put((turn, pcm))
                    else:
                        ans.held.append(("audio", pcm))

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
