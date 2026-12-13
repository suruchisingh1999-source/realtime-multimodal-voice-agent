"""Per-turn timing records.

Listens to every bus event, builds one record per turn, and writes it to
results/metrics-<session>.jsonl when the turn ends. All stage times are in ms
relative to t0 = speech_end (the moment the VAD closes the user's turn). Work started early,
during the user's pause, is replayed with its real times, so those stages can be negative.
"""

from __future__ import annotations

import json
from pathlib import Path

from .bus import Event, EventBus

STAGES = {
    "transcript_final": "asr_final",
    "keyframes": "frames_selected",
    "llm_first_token": "llm_first_token",
    "first_sentence": "first_sentence",
    "tts_first_byte": "tts_first_byte",
    "first_audio_sent": "ttfab_server",
}


class TurnMetrics:
    def __init__(self, bus: EventBus, session_id: str, out_dir: str, backend: dict) -> None:
        self.session_id = session_id
        self.backend = backend
        self.path = Path(out_dir) / f"metrics-{session_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.turns: dict[int, dict] = {}
        self.t0: dict[int, float] = {}
        bus.on_any(self._on_event)

    def record(self, turn: int) -> dict:
        return self.turns.setdefault(turn, {"session": self.session_id, "turn": turn, "backend": self.backend,
                                            "stages_ms": {}, "cancelled": False})

    async def _on_event(self, ev: Event) -> None:
        if ev.turn <= 0:
            return
        rec = self.record(ev.turn)
        if ev.name == "speech_end":
            self.t0[ev.turn] = ev.t
            rec["speech_end_wall"] = ev.wall
            rec["vad_silence_ms"] = ev.data.get("silence_ms")
        elif ev.name in STAGES and ev.turn in self.t0 and STAGES[ev.name] not in rec["stages_ms"]:
            rec["stages_ms"][STAGES[ev.name]] = round(ev.t - self.t0[ev.turn], 1)
        if ev.name == "transcript_final":
            rec["transcript"] = ev.data.get("text", "")
        elif ev.name == "keyframes":
            rec["vision"] = ev.data
        elif ev.name == "early_start":
            rec["early_start"] = ev.data
        elif ev.name == "turn_done":
            rec.update({k: v for k, v in ev.data.items() if k in ("response", "usage", "error")})
        elif ev.name == "cancel":
            rec["cancelled"] = True
            rec["barge_in"] = {"detected_wall": ev.wall, **ev.data}
        elif ev.name == "generation_cancelled":
            rec.setdefault("barge_in", {})["server_cancel_ms"] = ev.data.get("ms")
        elif ev.name == "playback_flushed":
            rec.setdefault("barge_in", {})["flush_ack_ms"] = ev.data.get("ms")
        elif ev.name == "playback_started":
            if "client_ms" in ev.data:
                rec["stages_ms"]["ttfab_client_played"] = ev.data["client_ms"]
            if ev.data.get("last_word_ms") is not None:  # browser: VAD speech end -> sound out
                rec["last_word_to_audio_ms"] = ev.data["last_word_ms"]

    def finish(self, turn: int) -> dict | None:
        rec = self.turns.get(turn)
        if rec is None:
            return None
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return rec
