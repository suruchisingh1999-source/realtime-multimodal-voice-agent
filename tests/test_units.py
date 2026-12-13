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


def test_chunker_cuts_long_first_sentence_at_a_word():
    c = SentenceChunker()
    out = c.push("The card in front of you has the word CLOUD written on it with three ")
    assert out == ["The card in front of you has the word CLOUD"]   # <= 48 chars, whole words
    assert feed(c, "green circles above it. Done.") == ["written on it with three green circles above it.", "Done."]


def test_chunker_releases_a_one_word_answer_without_waiting():
    c = SentenceChunker(first_min_chars=2)
    assert c.push("Red") == [] and c.push(".") == ["Red."]   # no extra token needed after the stop
    c = SentenceChunker(first_min_chars=2)
    assert c.push("It is 3.") == []                          # could still become "3.5"
    assert c.push("5 cm. ") == ["It is 3.5 cm."]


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


class _ScriptedModel:
    """Fake VAD model: returns one scripted probability per 32 ms window."""

    def __init__(self, probs):
        self.probs = list(probs)

    def reset(self):
        pass

    def __call__(self, window):
        return self.probs.pop(0) if self.probs else 0.0


def _vad_kinds(probs, **kw):
    vad = VAD(_ScriptedModel(probs), silence_ms=320, min_speech_ms=64, **kw)
    return [e.kind for e in vad.push(bytes(1024 * len(probs)))]


def test_vad_pause_before_end_and_resume_when_speech_continues():
    speech, gap = [0.9] * 10, [0.0] * 5            # 5 windows = 160 ms: a pause, not an end
    assert _vad_kinds(speech + gap + speech + [0.0] * 12, pause_ms=128) == \
        ["start", "pause", "resume", "pause", "end"]
    assert _vad_kinds(speech + [0.0] * 12) == ["start", "end"]   # off by default


@pytest.mark.skipif(not Path(CONFIG.piper_voice).exists(), reason="Piper voice not downloaded")
def test_piper_tts_outputs_24k_pcm_in_short_chunks():
    import asyncio
    from server.tts import PiperTTS

    async def run():
        tts = PiperTTS(CONFIG)
        return [c async for c in tts.stream("The card is red.")]
    chunks = asyncio.run(run())
    total_s = sum(len(c) for c in chunks) / 2 / 24000
    assert 0.5 < total_s < 3.0 and all(len(c) <= 4800 for c in chunks)


# ---------- Deepgram ASR: stale results and slow Finalize (no network) ----------

class _FakeDeepgramSocket:
    def __init__(self):
        import asyncio
        self.inbox: "asyncio.Queue[str]" = asyncio.Queue()
        self.sent = []

    async def send(self, data):
        self.sent.append(data)

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.inbox.get()


def _result(text, start, duration, is_final=False, from_finalize=False):
    import json
    return json.dumps({"type": "Results", "start": start, "duration": duration, "is_final": is_final,
                       "from_finalize": from_finalize, "channel": {"alternatives": [{"transcript": text}]}})


def _make_asr():
    from dataclasses import replace
    from server.asr import DeepgramASR
    asr = DeepgramASR(replace(CONFIG, deepgram_api_key="test"))
    asr.ws = _FakeDeepgramSocket()
    return asr


def test_asr_drops_late_result_from_previous_utterance():
    import asyncio

    async def run():
        asr = _make_asr()
        reader = asyncio.create_task(asr._read(asr.ws))
        await asr.feed(bytes(32000 * 4))            # 4 s of audio already streamed
        asr.begin_utterance()                       # new utterance starts at ~3.5 s
        await asr.ws.inbox.put(_result("of me?", 1.0, 1.5, is_final=True, from_finalize=True))  # late, ends at 2.5 s
        await asr.ws.inbox.put(_result("What word is written?", 3.6, 1.2, is_final=True, from_finalize=True))
        text = await asr.finalize(timeout=1.0)
        reader.cancel()
        return text

    assert asyncio.run(run()) == "What word is written?"


def test_asr_finalize_ignores_answer_to_an_earlier_finalize():
    import asyncio

    async def run():
        asr = _make_asr()
        reader = asyncio.create_task(asr._read(asr.ws))
        await asr.feed(bytes(9600))                 # warmup: 0.3 s of silence, Finalize sent
        await asr._send_finalize()
        asr.begin_utterance()
        await asr.feed(bytes(32000 * 2))            # the user speaks, then the turn ends
        flush = asyncio.create_task(asr.finalize(timeout=1.0))
        await asyncio.sleep(0.01)
        await asr.ws.inbox.put(_result("", 0.0, 0.32, is_final=True, from_finalize=True))  # late warmup answer
        await asyncio.sleep(0.05)
        early = flush.done()
        await asr.ws.inbox.put(_result("What colour is the shape?", 0.3, 2.0, is_final=True, from_finalize=True))
        text = await flush
        reader.cancel()
        return early, text

    assert asyncio.run(run()) == (False, "What colour is the shape?")


def test_asr_falls_back_to_interim_when_finalize_is_slow():
    import asyncio

    async def run():
        asr = _make_asr()
        reader = asyncio.create_task(asr._read(asr.ws))
        asr.begin_utterance()
        await asr.feed(bytes(32000 * 2))
        await asr.ws.inbox.put(_result("What colour is the shape", 0.0, 1.8))   # interim only
        await asyncio.sleep(0.01)
        text = await asr.finalize(timeout=0.05)     # Deepgram never answers Finalize in time
        reader.cancel()
        return text

    assert asyncio.run(run()) == "What colour is the shape"


def test_grader_checks_first_sentence_whole_words():
    from bench.grading import is_correct
    assert is_correct("The word on the card is RIVER.", ["river"])
    assert is_correct("I can see 3 circles. They are green.", ["three", "3"])
    assert not is_correct("I can see six green circles. There are three on the card.", ["three", "3"])
    assert not is_correct("It is reddish brown.", ["red"])


def test_asr_survives_dropped_stream_and_reconnects():
    import asyncio

    class _Closed(_FakeDeepgramSocket):
        async def send(self, data):
            raise ConnectionError("1011 net0001")

    async def run():
        asr = _make_asr()
        asr.ws = _Closed()
        fresh = _FakeDeepgramSocket()

        async def fake_connect():
            asr.stream_offset_s = asr.fed_s
            asr.ws = fresh

        asr._connect = fake_connect
        await asr.feed(bytes(640))                 # send fails: no exception escapes
        assert asr.ws is None or asr.ws is fresh
        await asyncio.sleep(0.01)                  # background reconnect runs
        await asr.feed(bytes(640))
        return asr.ws is fresh and fresh.sent == [bytes(640)]

    assert asyncio.run(run())


# ---------- Deepgram WebSocket TTS (no network) ----------

class _FakeTTSSocket:
    """Answers Speak+Flush with two audio frames then Flushed; Clear with Cleared."""

    def __init__(self, fail_first_recv=False):
        import asyncio
        self.out: "asyncio.Queue" = asyncio.Queue()
        self.sent = []
        self.fail_first_recv = fail_first_recv

    async def send(self, data):
        import json
        m = json.loads(data)
        self.sent.append(m["type"])
        if m["type"] == "Flush":
            for _ in range(2):
                await self.out.put(b"\x01\x00" * 480)
            await self.out.put(json.dumps({"type": "Flushed"}))
        elif m["type"] == "Clear":
            await self.out.put(json.dumps({"type": "Cleared"}))

    async def recv(self):
        if self.fail_first_recv:
            self.fail_first_recv = False
            raise ConnectionError("socket closed")
        return await self.out.get()

    async def close(self):
        pass


def _make_ws_tts(sockets):
    from dataclasses import replace
    from server.tts import DeepgramWSTTS
    tts = DeepgramWSTTS(replace(CONFIG, deepgram_api_key="test"))
    made = []

    async def fake_connect():
        tts.ws = sockets.pop(0)
        tts.dirty = False
        made.append(tts.ws)

    tts._connect = fake_connect
    return tts, made


def test_ws_tts_streams_a_sentence_and_reuses_the_socket():
    import asyncio

    async def run():
        tts, made = _make_ws_tts([_FakeTTSSocket()])
        a = [c async for c in tts.stream("One.")]
        b = [c async for c in tts.stream("Two.")]
        return len(a), len(b), len(made), made[0].sent

    assert asyncio.run(run()) == (2, 2, 1, ["Speak", "Flush", "Speak", "Flush"])


def test_ws_tts_clears_leftover_audio_after_barge_in():
    import asyncio, contextlib

    async def run():
        tts, made = _make_ws_tts([_FakeTTSSocket()])
        async with contextlib.aclosing(tts.stream("Long answer.")) as s:
            async for _ in s:
                break                                  # user interrupted after the first frame
        frames = [c async for c in tts.stream("Next.")]
        return made[0].sent, len(frames)

    sent, n = asyncio.run(run())
    assert sent == ["Speak", "Flush", "Clear", "Speak", "Flush"] and n == 2


def test_ws_tts_reconnects_when_socket_dropped_before_audio():
    import asyncio

    async def run():
        tts, made = _make_ws_tts([_FakeTTSSocket(fail_first_recv=True), _FakeTTSSocket()])
        frames = [c async for c in tts.stream("Hello.")]
        return len(frames), len(made)

    assert asyncio.run(run()) == (2, 2)


def test_vision_same_view_ignores_noise_but_not_a_new_scene():
    v = VisionBuffer("latest", 6.0, 3, 10.0, 384)
    v.add(_jpeg((200, 40, 40), 1)); red1 = v.select()
    v.add(_jpeg((200, 40, 40), 2)); red2 = v.select()
    v.add(_jpeg((40, 40, 200), 3)); blue = v.select()
    assert v.same_view(red1, red2)          # fresh sensor noise, same scene
    assert not v.same_view(red2, blue)      # the scene changed: the cached prefix is stale
    assert not v.same_view(red1, red1 + blue)


def test_vision_filter_on_a_moving_webcam_keeps_few_frames_but_sees_a_new_card():
    from bench.webcam_sim import webcam_frames
    t = [0.0]
    v = VisionBuffer("filtered", 6.0, 3, 10.0, 384, clock=lambda: t[0])
    kept = []
    for ts, jpeg in webcam_frames(20, cards={8: "A"}):
        t[0] = ts
        if v.add(jpeg):
            kept.append(ts)
    assert len(kept) <= 4, kept                       # a fixed threshold kept ~70% here
    assert any(8.0 <= k <= 9.0 for k in kept), kept   # the card held up at 8 s is a keyframe
