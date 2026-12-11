import io
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from server.chunker import SentenceChunker
from server.config import CONFIG
from server.vad import VAD, load_model
from server.vision import VisionBuffer

ROOT = Path(__file__).resolve().parent.parent


def feed(chunker, text):
    out = []
    for tok in text.split(" "):
        out += chunker.push(tok + " ")
    return out + chunker.flush()


def test_chunker_releases_first_sentence_early():
    c = SentenceChunker()
    pieces = c.push("The shape is red. ")
    assert pieces == []                      # 16 chars: too short to be worth a TTS call alone
    pieces = c.push("It is a circle on a white card. And ")
    assert pieces == ["The shape is red. It is a circle on a white card."]


def test_chunker_keeps_decimals_and_strips_markdown():
    out = feed(SentenceChunker(first_min_chars=5), "It costs **3.5** dollars today. Nothing else.")
    assert out == ["It costs 3.5 dollars today.", "Nothing else."]


def test_chunker_clause_break_for_long_first_sentence():
    c = SentenceChunker()
    out = c.push("I can see a large blue square on the card, and below it ")
    assert out == ["I can see a large blue square on the card,"]


def _jpeg(color, seed=0):
    a = np.full((120, 160, 3), color, np.float32) + np.random.default_rng(seed).normal(0, 3, (120, 160, 3))
    b = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(b, format="JPEG")
    return b.getvalue()


def test_vision_keeps_changes_drops_noise():
    t = [0.0]
    v = VisionBuffer("filtered", 6.0, 3, 10.0, 384, clock=lambda: t[0])
    for i in range(6):
        v.add(_jpeg((200, 40, 40), i)); t[0] += 0.5
    for i in range(6):
        v.add(_jpeg((40, 40, 200), 10 + i)); t[0] += 0.5
    assert v.stats.received == 12 and v.stats.kept == 2
    assert len(v.select()) == 2              # latest blue + the earlier red keyframe


def test_vision_policies():
    t = [0.0]
    for policy, expected in (("latest", 1), ("all", 8)):
        v = VisionBuffer(policy, 6.0, 3, 10.0, 384, clock=lambda: t[0])
        for i in range(8):
            v.add(_jpeg((120, 120, 120), i))
        assert len(v.select()) == expected


@pytest.mark.skipif(not Path(CONFIG.vad_model_path).exists(), reason="Silero model not downloaded")
def test_vad_finds_speech_in_clip():
    with wave.open(str(ROOT / "bench" / "clips" / "q_colour.wav")) as w:
        pcm = w.readframes(w.getnframes())
    lead, tail = bytes(16000), bytes(32000)        # 0.5 s and 1 s of silence
    vad = VAD(load_model(CONFIG.vad_model_path), silence_ms=300)
    events = []
    data = lead + pcm + tail
    for i in range(0, len(data), 640):
        events += vad.push(data[i:i + 640])
    kinds = [e.kind for e in events]
    assert kinds == ["start", "end"]
    start_ms = events[0].speech_sample / 16
    end_ms = events[1].speech_sample / 16
    x = np.frombuffer(pcm, np.int16) / 32768       # ground truth: last 10 ms window with energy
    loud = [i for i in range(0, len(x) - 160, 160) if np.sqrt(np.mean(x[i:i + 160] ** 2)) > 0.02]
    true_end_ms = 500 + loud[-1] / 16
    assert 450 <= start_ms <= 650                  # speech begins at 500 ms
    assert abs(end_ms - true_end_ms) < 100         # end-of-speech estimate within 100 ms
