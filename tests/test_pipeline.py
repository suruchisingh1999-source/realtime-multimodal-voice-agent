"""End-to-end test of the mock pipeline through the real WebSocket endpoint."""

import json
import struct
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server.config import CONFIG
from server.main import app

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(any(CONFIG.pick(c) != "mock" for c in ("asr", "vlm", "tts")),
                                reason="pipeline test runs in mock mode (set BACKEND=mock and no *_BACKEND overrides)")


def clip(name):
    with wave.open(str(ROOT / "bench" / "clips" / f"{name}.wav")) as w:
        return w.readframes(w.getnframes())


def send_audio(ws, pcm):
    for i in range(0, len(pcm), 640):
        ws.send_bytes(pcm[i:i + 640].ljust(640, b"\0"))


def receive_until(ws, pred, limit=4000):
    for _ in range(limit):
        m = ws.receive()
        if m.get("bytes") is not None:
            msg = {"type": "audio", "turn": struct.unpack("<I", m["bytes"][:4])[0]}
        else:
            msg = json.loads(m["text"])
        if pred(msg):
            return msg
    raise AssertionError("expected message never arrived")


def test_turn_produces_audio_and_metrics():
    with TestClient(app).websocket_connect("/ws") as ws:
        assert receive_until(ws, lambda m: m["type"] == "hello")
        ws.send_text(json.dumps({"type": "hint", "text": "What colour is it?"}))
        send_audio(ws, bytes(8000) + clip("q_colour") + bytes(16000))
        assert receive_until(ws, lambda m: m["type"] == "audio")["turn"] == 1
        receive_until(ws, lambda m: m["type"] == "audio_end")
        ws.send_text(json.dumps({"type": "playback_ended", "turn": 1}))
        rec = receive_until(ws, lambda m: m["type"] == "metrics")["record"]
        assert rec["transcript"] == "What colour is it?"
        for k in ("asr_final", "llm_first_token", "first_sentence", "tts_first_byte", "ttfab_server"):
            assert k in rec["stages_ms"]
        s = rec["stages_ms"]
        assert s["asr_final"] <= s["llm_first_token"] <= s["first_sentence"] <= s["ttfab_server"]


def test_barge_in_cancels_turn():
    with TestClient(app).websocket_connect("/ws") as ws:
        receive_until(ws, lambda m: m["type"] == "hello")
        send_audio(ws, bytes(8000) + clip("q_word") + bytes(16000))
        receive_until(ws, lambda m: m["type"] == "audio")
        ws.send_text(json.dumps({"type": "playback_started", "turn": 1, "client_ms": 1}))
        receive_until(ws, lambda m: m["type"] == "state" and m["state"] == "SPEAKING")
        send_audio(ws, clip("interrupt"))
        assert receive_until(ws, lambda m: m["type"] == "cancel")["turn"] == 1
        ws.send_text(json.dumps({"type": "playback_flushed", "turn": 1}))
        rec = receive_until(ws, lambda m: m["type"] == "metrics" and m["record"]["turn"] == 1)["record"]
        assert rec["cancelled"] is True
        assert rec["barge_in"]["server_cancel_ms"] < 150
        assert rec["barge_in"].get("flush_ack_ms") is not None  # the client ack lands in the record


def test_malformed_messages_do_not_kill_session():
    with TestClient(app).websocket_connect("/ws") as ws:
        receive_until(ws, lambda m: m["type"] == "hello")
        ws.send_text("{not json")
        ws.send_text(json.dumps({"type": "frame", "data": "bm90IGEganBlZw=="}))  # base64 of "not a jpeg"
        assert receive_until(ws, lambda m: m["type"] == "warning")
        send_audio(ws, bytes(8000) + clip("q_colour") + bytes(16000))
        assert receive_until(ws, lambda m: m["type"] == "audio")["turn"] == 1


def test_disconnect_mid_turn_then_reconnect():
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        receive_until(ws, lambda m: m["type"] == "hello")
        send_audio(ws, bytes(8000) + clip("q_colour") + bytes(16000))
        receive_until(ws, lambda m: m["type"] == "state" and m["state"] == "THINKING")
    # socket closed while the answer was being generated; a fresh session must work normally
    with client.websocket_connect("/ws") as ws:
        receive_until(ws, lambda m: m["type"] == "hello")
        send_audio(ws, bytes(8000) + clip("q_word") + bytes(16000))
        assert receive_until(ws, lambda m: m["type"] == "audio")["turn"] == 1



def _turn_messages(ws, turn=1):
    """Collects the turn's assistant text until its audio ends, then its metrics record."""
    texts = []
    def watch(m):
        if m["type"] == "assistant_text" and m["turn"] == turn:
            texts.append(m["text"])
        return m["type"] == "audio_end" and m["turn"] == turn
    receive_until(ws, watch)
    ws.send_text(json.dumps({"type": "playback_ended", "turn": turn}))
    rec = receive_until(ws, lambda m: m["type"] == "metrics" and m["record"]["turn"] == turn)["record"]
    return " ".join(texts), rec


def test_early_answer_is_released_when_user_stays_silent():
    with TestClient(app).websocket_connect("/ws") as ws:
        receive_until(ws, lambda m: m["type"] == "hello")
        ws.send_text(json.dumps({"type": "hint", "text": "What word is on the card?"}))
        speech = clip("q_word")[:int(1.72 * 16000) * 2]               # without the clip's own trailing silence
        send_audio(ws, bytes(8000) + speech + bytes(6400))            # 200 ms of silence: a pause
        import time; time.sleep(0.3)                                  # (a live mic would be real time)
        send_audio(ws, bytes(16000))                                  # ... then the end of turn
        text, rec = _turn_messages(ws)
        assert rec["early_start"]["used"] is True
        assert "What word is on the card" in text
        assert rec["stages_ms"]["ttfab_server"] >= 0      # audio is never sent before the turn ends


def test_speech_after_a_pause_drops_the_early_answer(monkeypatch, caplog):
    import logging
    caplog.set_level(logging.INFO, logger="session")
    from server.asr import MockASR
    words = iter(["What colour", "What colour is the shape?"])

    async def transcribe_now(self):
        return next(words)
    monkeypatch.setattr(MockASR, "transcribe_now", transcribe_now)
    pcm = clip("q_colour")
    half = len(pcm) // 2 // 640 * 640
    with TestClient(app).websocket_connect("/ws") as ws:
        receive_until(ws, lambda m: m["type"] == "hello")
        ws.send_text(json.dumps({"type": "hint", "text": "What colour is the shape?"}))
        send_audio(ws, bytes(8000) + pcm[:half] + bytes(6400))   # 200 ms pause: an early answer starts
        import time; time.sleep(0.3)                              # let it run before the user goes on
        send_audio(ws, pcm[half:] + bytes(16000))
        text, rec = _turn_messages(ws)
        assert rec["transcript"] == "What colour is the shape?"
        assert "You asked: What colour." not in text              # nothing of the dropped answer leaks
        assert "early answer dropped (speech resumed)" in caplog.text


def test_image_prefix_is_prefetched_during_speech_and_reused(monkeypatch):
    """A VLM that can prefetch gets the frames while the user talks; the turn then sends
    exactly the prefetched images, so the model's cached prefix matches."""
    import io

    from PIL import Image

    from server import session as session_mod
    from server.llm import MockVLM

    calls = {"prefetch": [], "stream": []}

    class PrefetchVLM(MockVLM):
        async def prefetch(self, images, history):
            calls["prefetch"].append(images)
            return True

        def has_prefix(self, images, history):
            return bool(calls["prefetch"]) and images == calls["prefetch"][-1]

        async def stream(self, text, images, history):
            calls["stream"].append(images)
            async for tok in super().stream(text, images, history):
                yield tok

    monkeypatch.setattr(session_mod, "make_vlm", lambda cfg: PrefetchVLM(cfg))
    buf = io.BytesIO()
    Image.open(ROOT / "bench" / "scenes" / "A.jpg").save(buf, "JPEG")
    frame = json.dumps({"type": "frame", "data": __import__("base64").b64encode(buf.getvalue()).decode()})
    with TestClient(app).websocket_connect("/ws") as ws:
        receive_until(ws, lambda m: m["type"] == "hello")
        ws.send_text(frame)
        receive_until(ws, lambda m: m["type"] == "vision")
        send_audio(ws, bytes(8000) + clip("q_colour") + bytes(16000))
        text, rec = _turn_messages(ws)
    assert calls["prefetch"], "the frames were never prefetched"
    assert calls["stream"][0] == calls["prefetch"][-1]
    assert rec["vision"]["image_prefix_ready"] is True
