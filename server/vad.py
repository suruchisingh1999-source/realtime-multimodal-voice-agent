"""Voice activity detection with Silero VAD (ONNX, CPU only).

The detector is sample-driven, not clock-driven: it decides on 512-sample windows
(32 ms at 16 kHz), so replaying a recording faster than real time gives the same
decisions as a live microphone. That makes VAD precision testable offline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("vad")

WINDOW = 512          # samples per decision at 16 kHz
CONTEXT = 64          # Silero v5 expects the last 64 samples of the previous window
RATE = 16000
WINDOW_MS = WINDOW * 1000 / RATE  # 32 ms


@dataclass
class VadEvent:
    kind: str                 # "start", "end", or (inside speech) "pause" / "resume"
    sample: int               # sample index where the decision was made
    speech_sample: int        # best estimate of the true speech boundary


class SileroModel:
    def __init__(self, path: str) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT, dtype=np.float32)
        self.sr = np.array(RATE, dtype=np.int64)

    def __call__(self, window: np.ndarray) -> float:
        x = np.concatenate([self.context, window])[None, :]
        prob, self.state = self.sess.run(None, {"input": x, "state": self.state, "sr": self.sr})
        self.context = window[-CONTEXT:]
        return float(prob[0][0])


class EnergyModel:
    """Fallback used only when the Silero model file is missing (logged loudly)."""

    def reset(self) -> None:
        pass

    def __call__(self, window: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(window * window)) + 1e-9)
        return float(np.clip((20 * np.log10(rms) + 45) / 20, 0, 1))


def load_model(path: str):
    if Path(path).exists():
        return SileroModel(path)
    log.warning("Silero model not found at %s - using energy VAD fallback. Run: python scripts/download_model.py", path)
    return EnergyModel()


class VAD:
    """Turns a 16 kHz PCM stream into speech start/end events.

    - start: `min_speech_ms` of windows above `threshold`
    - end:   `silence_ms` of windows below `threshold - 0.15`
    - pause: `pause_ms` of such silence, before the end (0 = off); "resume" if speech comes
             back before the end. The session uses it to start answering early.
    While the assistant is speaking, `strict=True` raises the bar for a start
    (barge-in), which keeps speaker echo from cancelling the assistant.
    """

    def __init__(self, model, threshold=0.5, silence_ms=300, min_speech_ms=64,
                 barge_threshold=0.6, barge_min_ms=96, pause_ms=0) -> None:
        self.model = model
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.05)
        self.silence_windows = max(1, round(silence_ms / WINDOW_MS))
        self.min_speech_windows = max(1, round(min_speech_ms / WINDOW_MS))
        self.barge_threshold = barge_threshold
        self.barge_windows = max(1, round(barge_min_ms / WINDOW_MS))
        self.pause_windows = round(pause_ms / WINDOW_MS) if pause_ms else 0
        self.paused = False
        self.buf = np.zeros(0, dtype=np.float32)
        self.samples = 0
        self.in_speech = False
        self.run = 0          # consecutive windows supporting a state change
        self.strict = False
        self.last_prob = 0.0

    def reset(self) -> None:
        self.model.reset()
        self.buf = np.zeros(0, dtype=np.float32)
        self.in_speech = False
        self.run = 0
        self.paused = False

    def push(self, pcm16: bytes) -> list[VadEvent]:
        x = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        self.buf = np.concatenate([self.buf, x])
        events: list[VadEvent] = []
        while len(self.buf) >= WINDOW:
            win, self.buf = self.buf[:WINDOW], self.buf[WINDOW:]
            p = self.model(win)
            self.last_prob = p
            self.samples += WINDOW
            if not self.in_speech:
                need_p = self.barge_threshold if self.strict else self.threshold
                need_n = self.barge_windows if self.strict else self.min_speech_windows
                self.run = self.run + 1 if p >= need_p else 0
                if self.run >= need_n:
                    self.in_speech, self.run = True, 0
                    events.append(VadEvent("start", self.samples, self.samples - need_n * WINDOW))
            else:
                self.run = self.run + 1 if p < self.neg_threshold else 0
                if self.paused and self.run == 0:
                    self.paused = False
                    events.append(VadEvent("resume", self.samples, self.samples - WINDOW))
                elif (0 < self.pause_windows < self.silence_windows and not self.paused
                      and self.run == self.pause_windows):
                    self.paused = True
                    events.append(VadEvent("pause", self.samples, self.samples - self.run * WINDOW))
                if self.run >= self.silence_windows:
                    self.in_speech, self.run, self.paused = False, 0, False
                    events.append(VadEvent("end", self.samples, self.samples - self.silence_windows * WINDOW))
        return events
