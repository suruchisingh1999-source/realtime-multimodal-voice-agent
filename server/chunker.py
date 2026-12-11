"""Cuts a stream of LLM tokens into speakable pieces for TTS.

The first piece is released as early as possible (a sentence end, or a clause
break once it is long enough), because it decides time-to-first-audio. Later
pieces wait for full sentences, which sound more natural.
"""

from __future__ import annotations

import re

_SENT_END = re.compile(r"([.!?…]+[\"')\]]?)(\s+|$)")
_CLAUSE = re.compile(r"([,;:—–])\s+")


class SentenceChunker:
    def __init__(self, first_min_chars: int = 24, clause_min_chars: int = 40, max_chars: int = 220) -> None:
        self.buf = ""
        self.emitted = 0
        self.first_min_chars = first_min_chars
        self.clause_min_chars = clause_min_chars
        self.max_chars = max_chars

    def push(self, token: str) -> list[str]:
        self.buf += token
        out: list[str] = []
        while True:
            piece = self._cut()
            if piece is None:
                break
            out.append(piece)
        return out

    def flush(self) -> list[str]:
        rest = _clean(self.buf)
        self.buf = ""
        return [rest] if rest else []

    def _cut(self) -> str | None:
        first = self.emitted == 0
        for m in _SENT_END.finditer(self.buf):
            if m.end(2) == len(self.buf) and not m.group(2):
                return None  # punctuation at the very end: wait for the next token (could be "3.5")
            end = m.end(1)
            if len(_clean(self.buf[:end])) >= (self.first_min_chars if first else 2) or not first:
                return self._take(m.end())
        if first:
            m = None
            for m in _CLAUSE.finditer(self.buf):
                if m.end(1) >= self.clause_min_chars:
                    return self._take(m.end())
        if len(self.buf) >= self.max_chars:
            cut = self.buf.rfind(" ", 0, self.max_chars)
            return self._take(cut if cut > 0 else self.max_chars)
        return None

    def _take(self, n: int) -> str | None:
        piece, self.buf = _clean(self.buf[:n]), self.buf[n:]
        if not piece:
            return None
        self.emitted += 1
        return piece


def _clean(s: str) -> str:
    s = re.sub(r"[*_#`]+", "", s)  # models sometimes emit markdown; never speak it
    return " ".join(s.split())
