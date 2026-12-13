"""A small in-process event bus.

Every module publishes named events here instead of calling other modules directly.
Subscribers are async callables; the bus also keeps a timestamp for each event so the
metrics module can rebuild a per-turn timeline without the producers knowing about it.

Event names are part of the frozen framework (see README):
    speech_start, speech_end, transcript_partial, transcript_final, keyframes,
    llm_token, sentence, tts_chunk, cancel, state, turn_done, playback_started,
    playback_flushed, playback_ended
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

log = logging.getLogger("bus")

Handler = Callable[["Event"], Awaitable[None]]


def now_ms() -> float:
    """Monotonic clock in milliseconds, used for all latency maths on the server."""
    return time.perf_counter() * 1000.0


def wall_ms() -> float:
    """Wall clock in epoch milliseconds, used to compare times across processes."""
    return time.time() * 1000.0


@dataclass
class Event:
    name: str
    turn: int = 0
    data: dict[str, Any] = field(default_factory=dict)
    t: float = field(default_factory=now_ms)
    wall: float = field(default_factory=wall_ms)


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, list[Handler]] = defaultdict(list)
        self._any: list[Handler] = []

    def on(self, name: str, handler: Handler) -> None:
        self._subs[name].append(handler)

    def on_any(self, handler: Handler) -> None:
        self._any.append(handler)

    async def emit(self, name: str, turn: int = 0, at: float | None = None, **data: Any) -> Event:
        """`at` back-dates the event to an earlier now_ms() reading (early work replayed on commit)."""
        ev = Event(name=name, turn=turn, data=data)
        if at is not None:
            ev.wall -= ev.t - at
            ev.t = at
        for h in (*self._any, *self._subs.get(name, ())):
            try:
                await h(ev)
            except asyncio.CancelledError:
                raise
            except Exception:  # a broken subscriber must never break the pipeline
                log.exception("handler for %s failed", name)
        return ev
