"""Replay benchmark: feeds the fixed clips and scenes to a running server, exactly
like the browser would (real-time 20 ms audio chunks, 2 fps JPEG frames), and
records the server's per-turn metrics plus client-side timings.

    python -m bench.run_bench --runs 5               # TTFAB + accuracy
    python -m bench.run_bench --runs 5 --barge-in    # adds one interruption per case
    python -m bench.run_bench --runs 5 --webcam      # simulated live camera (person moving)

Results: results/bench-<timestamp>.jsonl  (then run: python -m bench.report)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import struct
import time
import wave
from pathlib import Path

import numpy as np
import websockets

from bench.grading import is_correct

HERE = Path(__file__).parent
ROOT = HERE.parent
CHUNK = 320  # 20 ms at 16 kHz
SILENCE = bytes(CHUNK * 2)


def load_clip(name: str) -> bytes:
    with wave.open(str(HERE / "clips" / f"{name}.wav")) as w:
        return w.readframes(w.getnframes())


def speech_end_s(pcm: bytes) -> float:
    """Time of the last audible sound in a clip: end of the last 10 ms frame whose RMS is
    above 1% of the clip's peak (-40 dB). User-perceived latency is counted from here."""
    x = np.frombuffer(pcm, np.int16).astype(np.float32)
    x = x[:len(x) // 160 * 160].reshape(-1, 160)
    rms = np.sqrt((x ** 2).mean(1))
    return float((np.nonzero(rms > 0.01 * rms.max())[0][-1] + 1) * 0.01)


def frame_b64(scene: str, seed: int) -> str:
    """A scene with fresh sensor noise each time, like a real camera."""
    import io
    from PIL import Image
    img = np.asarray(Image.open(HERE / "scenes" / f"{scene}.jpg"), dtype=np.float32)
    img = np.clip(img + np.random.default_rng(seed).normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode()


class Client:
    """Minimal stand-in for the browser: tracks turns, fakes the audio player."""

    def __init__(self, ws) -> None:
        self.ws = ws
        self.turn = 0
        self.records: dict[int, dict] = {}
        self.speech_end_at: dict[int, float] = {}
        self.first_audio_at: dict[int, float] = {}
        self.audio_s: dict[int, float] = {}
        self.cancel_at: dict[int, float] = {}
        self.events: dict[int, asyncio.Event] = {}
        self.first_audio_evt = asyncio.Event()
        self.play_until: dict[int, float] = {}
        self.webcam = False

    def waiter(self, turn: int) -> asyncio.Event:
        return self.events.setdefault(turn, asyncio.Event())

    async def reader(self) -> None:
        async for msg in self.ws:
            now = time.perf_counter()
            if isinstance(msg, bytes):
                turn = struct.unpack("<I", msg[:4])[0]
                if turn in self.cancel_at:
                    continue
                if turn not in self.first_audio_at:
                    self.first_audio_at[turn] = now
                    self.first_audio_evt.set()
                    t0 = self.speech_end_at.get(turn)
                    await self.ws.send(json.dumps({"type": "playback_started", "turn": turn,
                                                   "client_ms": round((now - t0) * 1000) if t0 else None}))
                self.audio_s[turn] = self.audio_s.get(turn, 0) + (len(msg) - 4) / 2 / 24000
                continue
            m = json.loads(msg)
            if m["type"] == "error":
                raise SystemExit("server error: " + m["message"])
            if m["type"] == "event" and m["name"] == "speech_start":
                self.turn = m["turn"]
            elif m["type"] == "event" and m["name"] == "speech_end":
                self.speech_end_at[m["turn"]] = now
            elif m["type"] == "cancel":
                self.cancel_at[m["turn"]] = now
                await self.ws.send(json.dumps({"type": "playback_flushed", "turn": m["turn"]}))
            elif m["type"] == "audio_end":
                asyncio.create_task(self._fake_playback_end(m["turn"]))
            elif m["type"] == "metrics":
                rec = m["record"]
                self.records[rec["turn"]] = rec
                self.waiter(rec["turn"]).set()

    async def _fake_playback_end(self, turn: int) -> None:
        if turn in self.first_audio_at:
            remaining = self.first_audio_at[turn] + self.audio_s.get(turn, 0) - time.perf_counter()
            await asyncio.sleep(max(0, min(remaining, 3.0)))  # cap: we don't need to wait out long answers
        if turn not in self.cancel_at:
            await self.ws.send(json.dumps({"type": "playback_ended", "turn": turn}))


async def stream_audio(ws, pcm: bytes, stop: asyncio.Event | None = None, tail_s: float = 0.0,
                       started: list | None = None) -> float:
    """Sends PCM in real time. Returns perf_counter time when the clip itself started
    (also appended to `started`, for callers that need it before the clip ends)."""
    start = time.perf_counter()
    if started is not None:
        started.append(start)
    n = 0
    for i in range(0, len(pcm), CHUNK * 2):
        await ws.send(pcm[i:i + CHUNK * 2].ljust(CHUNK * 2, b"\0"))
        n += 1
        await asyncio.sleep(max(0, start + n * 0.02 - time.perf_counter()))
    end = time.perf_counter() + tail_s
    while time.perf_counter() < end and not (stop and stop.is_set()):
        await ws.send(SILENCE)
        n += 1
        await asyncio.sleep(max(0, start + n * 0.02 - time.perf_counter()))
    return start


async def stream_frames(ws, scene: str, stop: asyncio.Event, seed: int, webcam: bool = False) -> None:
    """2 fps frames of the case's scene: the still image with sensor noise, or with
    --webcam a simulated live camera (a person moving, holding the card; bench/webcam_sim.py)."""
    if webcam:
        from bench.webcam_sim import webcam_frames
        seq = [base64.b64encode(j).decode() for _, j in
               await asyncio.to_thread(webcam_frames, 40, 2.0, {0: scene}, seed)]
    i = 0
    while not stop.is_set():
        data = seq[i % len(seq)] if webcam else frame_b64(scene, seed * 1000 + i)
        await ws.send(json.dumps({"type": "frame", "data": data}))
        i += 1
        await asyncio.sleep(0.5)


async def run_case(c: Client, case: dict, manifest: dict, run: int, barge: bool) -> list[dict]:
    ws = c.ws
    question = manifest["questions"][case["question"]]
    await ws.send(json.dumps({"type": "hint", "text": question}))
    stop_frames = asyncio.Event()
    frames = asyncio.create_task(stream_frames(ws, case["scene"], stop_frames, run, c.webcam))
    await asyncio.sleep(1.0)  # the camera has been on for a moment before the question

    turn_before = c.turn
    c.first_audio_evt.clear()
    done = asyncio.Event()
    pcm = load_clip(case["question"])
    clip_start: list = []
    silence = asyncio.create_task(stream_audio(ws, pcm, stop=done, tail_s=30, started=clip_start))
    while c.turn == turn_before:
        await asyncio.sleep(0.01)
    turn = c.turn
    out = []

    barge_info = {}
    if barge:
        await asyncio.wait_for(c.first_audio_evt.wait(), 15)
        await asyncio.sleep(0.4)                           # let the answer play a little
        done.set(); await silence
        await ws.send(json.dumps({"type": "hint", "text": manifest["questions"]["interrupt"]}))
        onset = manifest["onset_ms"]["interrupt"] / 1000
        done2 = asyncio.Event()
        t_clip = time.perf_counter()
        talk = asyncio.create_task(stream_audio(ws, load_clip("interrupt"), stop=done2, tail_s=30))
        for _ in range(1000):
            if turn in c.cancel_at:
                break
            await asyncio.sleep(0.005)
        if turn in c.cancel_at:
            barge_info = {"speech_onset_to_cancel_received_ms": round((c.cancel_at[turn] - t_clip - onset) * 1000, 1)}
        await asyncio.wait_for(c.waiter(turn).wait(), 20)
        await asyncio.wait_for(c.waiter(turn + 1).wait(), 30)
        done2.set(); await talk
    else:
        await asyncio.wait_for(c.waiter(turn).wait(), 30)
        done.set(); await silence
    stop_frames.set(); await frames

    rec = c.records[turn]
    resp = (rec.get("response") or "").lower()
    t0, ta = c.speech_end_at.get(turn), c.first_audio_at.get(turn)
    out.append({
        "case": case["id"], "run": run, "barge_test": barge, "webcam": c.webcam, "turn": turn, "expect": case["expect"],
        "correct": is_correct(rec.get("response") or "", case["expect"]),
        "client_first_audio_ms": round((ta - t0) * 1000, 1) if (t0 and ta) else None,
        # user-perceived: last audible sample sent -> first answer audio received
        "last_word_to_audio_ms": round((ta - clip_start[0] - speech_end_s(pcm)) * 1000, 1)
        if (ta and clip_start) else None,
        **barge_info, "server": rec,
    })
    return out


async def main_async(args) -> Path:
    manifest = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    cases = [c for c in manifest["cases"] if not args.case or c["id"] in args.case]
    out = ROOT / "results" / f"bench-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    out.parent.mkdir(exist_ok=True)
    async with websockets.connect(args.url, max_size=None) as ws:
        c = Client(ws)
        c.webcam = args.webcam
        reader = asyncio.create_task(c.reader())
        await asyncio.sleep(args.warmup)
        with out.open("w", encoding="utf-8") as f:
            for run in range(args.runs):
                for case in cases:
                    try:
                        rows = await run_case(c, case, manifest, run, args.barge_in)
                    except asyncio.TimeoutError:
                        print(f"  run {run} {case['id']}: TIMEOUT")
                        continue
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                        s = r["server"]["stages_ms"]
                        b = r["server"].get("barge_in", {})
                        print(f"  run {run} {r['case']:15s} ttfab_server={s.get('ttfab_server')} ms "
                              f"client={r['client_first_audio_ms']} ms correct={r['correct']}"
                              + (f" cancel={b.get('server_cancel_ms')} ms ack={b.get('flush_ack_ms')} ms "
                                 f"onset->cancel={r.get('speech_onset_to_cancel_received_ms')} ms" if args.barge_in else ""))
                    await asyncio.sleep(args.pace)
        reader.cancel()
    print("wrote", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000/ws")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--case", action="append", help="only run this case id (repeatable)")
    ap.add_argument("--barge-in", action="store_true")
    ap.add_argument("--webcam", action="store_true", help="simulated live camera instead of still scenes")
    ap.add_argument("--pace", type=float, default=0.5, help="seconds between cases (raise for free-tier rate limits)")
    ap.add_argument("--warmup", type=float, default=2.0, help="seconds to wait after connecting")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
