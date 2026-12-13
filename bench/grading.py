"""Answer grading shared by the benchmarks.

The system prompt asks for the direct answer in the first sentence, so only that
sentence is graded, with whole-word matching (a plural "s" is allowed, so "circles"
matches "circle"). A looser "keyword anywhere" check
passed answers such as "I can see six circles... three on the card...".
"""

from __future__ import annotations

import re


def first_sentence(text: str) -> str:
    text = (text or "").strip()
    m = re.search(r"[.!?](\s|$)", text)
    return text[: m.end()].strip() if m else text


def is_correct(response: str, expect: list[str]) -> bool:
    s = first_sentence(response).lower()
    return any(re.search(rf"\b{re.escape(k.lower())}s?\b", s) for k in expect)
