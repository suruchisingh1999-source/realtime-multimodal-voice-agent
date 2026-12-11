"""Vision-language model adapters.

Interface (frozen):
    async for token in vlm.stream(text, images, history): ...
    vlm.last_usage -> dict with prompt/output token counts after a stream ends
"""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator

from .config import Config

log = logging.getLogger("llm")

SYSTEM_PROMPT = (
    "You are a real-time voice assistant that can see the user's camera. "
    "The images are recent camera frames, oldest first; the last image is what the camera shows now. "
    "Answer in one to three short spoken sentences. Put the direct answer in the first sentence and keep "
    "that sentence short. Plain words only: no markdown, lists or emojis. If the images do not show what "
    "is asked, say so briefly."
)

History = list[tuple[str, str]]  # (user_text, assistant_text)


class MockVLM:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.last_usage: dict = {}

    async def warmup(self) -> None: ...

    async def stream(self, text: str, images: list[bytes], history: History) -> AsyncIterator[str]:
        await asyncio.sleep(self.cfg.mock_llm_first_ms / 1000)
        reply = (f"I can see {len(images)} recent camera frame{'s' if len(images) != 1 else ''}. "
                 f"You asked: {text.rstrip('?.!')}. This is the mock model, so connect an API key for real answers.")
        words = reply.split(" ")
        for i, w in enumerate(words):
            yield w + (" " if i < len(words) - 1 else "")
            await asyncio.sleep(self.cfg.mock_llm_token_ms / 1000)
        self.last_usage = {"prompt_tokens": 60 + 258 * len(images), "output_tokens": len(words), "estimated": True}


class GeminiVLM:
    def __init__(self, cfg: Config) -> None:
        if not cfg.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        from google import genai

        self.cfg = cfg
        self.client = genai.Client(api_key=cfg.gemini_api_key)
        self.last_usage: dict = {}
        self._thinking_ok = cfg.gemini_disable_thinking

    def _config(self):
        from google.genai import types

        kw = dict(system_instruction=SYSTEM_PROMPT, max_output_tokens=self.cfg.max_output_tokens, temperature=0.4)
        if self._thinking_ok:
            # Thinking adds seconds of silent latency; a voice turn cannot afford it.
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kw)

    async def warmup(self) -> None:
        """Opens the HTTPS connection before the first turn so it is not paid on the clock."""
        try:
            async for _ in self.stream("Say OK.", [], []):
                pass
        except Exception as e:
            log.warning("warmup failed: %s", e)

    async def stream(self, text: str, images: list[bytes], history: History) -> AsyncIterator[str]:
        from google.genai import types

        contents = []
        for user, assistant in history[-self.cfg.history_turns:]:
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user)]))
            contents.append(types.Content(role="model", parts=[types.Part.from_text(text=assistant)]))
        parts = [types.Part.from_bytes(data=img, mime_type="image/jpeg") for img in images]
        parts.append(types.Part.from_text(text=text or "(no words recognised)"))
        contents.append(types.Content(role="user", parts=parts))

        try:
            stream = await self.client.aio.models.generate_content_stream(
                model=self.cfg.gemini_model, contents=contents, config=self._config())
        except Exception as e:
            if self._thinking_ok and "thinking" in str(e).lower():
                log.warning("model rejected thinking_budget=0; retrying without it")
                self._thinking_ok = False
                stream = await self.client.aio.models.generate_content_stream(
                    model=self.cfg.gemini_model, contents=contents, config=self._config())
            else:
                raise
        usage = None
        async for chunk in stream:
            if chunk.usage_metadata:
                usage = chunk.usage_metadata
            if chunk.text:
                yield chunk.text
        if usage:
            self.last_usage = {"prompt_tokens": usage.prompt_token_count,
                               "output_tokens": usage.candidates_token_count, "estimated": False}


def make_vlm(cfg: Config):
    return GeminiVLM(cfg) if cfg.pick("vlm") == "real" else MockVLM(cfg)
