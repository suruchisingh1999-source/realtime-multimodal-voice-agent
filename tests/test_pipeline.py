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
pytestmark = pytest.mark.skipif(CONFIG.backend != "mock", reason="pipeline test runs in mock mode")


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
