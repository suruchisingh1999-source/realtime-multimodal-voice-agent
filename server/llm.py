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
    "Start with the direct answer in a few words and a full stop, for example 'Red.' or 'Three circles.', "
    "then add at most two short spoken sentences. Plain words only: no markdown, lists or emojis. If the "
    "images do not show what is asked, say so briefly."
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


class ClaudeVLM:
    """Anthropic Messages API, streamed. Default model: Claude Haiku 5.5 (fast first token).

    Thinking is turned off: in a voice turn every thinking token is silence before the
    first word. Haiku 5.5 accepts `disabled` at effort low/medium/high.
    The system prompt is ~80 tokens, below the 512-token minimum for prompt caching,
    and the images change every turn, so no cache breakpoints are set.
    """

    def __init__(self, cfg: Config) -> None:
        if not cfg.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        import anthropic

        self.cfg = cfg
        self.client = anthropic.AsyncAnthropic(api_key=cfg.anthropic_api_key, max_retries=1)
        self.last_usage: dict = {}

    def _params(self) -> dict:
        p: dict = {"model": self.cfg.claude_model, "max_tokens": self.cfg.max_output_tokens,
                   "system": SYSTEM_PROMPT, "output_config": {"effort": self.cfg.claude_effort}}
        if self.cfg.claude_disable_thinking:
            p["thinking"] = {"type": "disabled"}
        return p

    async def warmup(self) -> None:
        """Opens the HTTPS connection before the first turn so it is not paid on the clock."""
        try:
            async for _ in self.stream("Say OK.", [], []):
                pass
        except Exception as e:
            log.warning("warmup failed: %s", e)

    async def stream(self, text: str, images: list[bytes], history: History) -> AsyncIterator[str]:
        import base64

        messages: list[dict] = []
        for user, assistant in history[-self.cfg.history_turns:]:
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": assistant})
        content: list[dict] = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.standard_b64encode(img).decode()}}
            for img in images
        ]
        content.append({"type": "text", "text": text or "(no words recognised)"})
        messages.append({"role": "user", "content": content})

        async with self.client.messages.stream(messages=messages, **self._params()) as stream:
            async for chunk in stream.text_stream:
                yield chunk
            final = await stream.get_final_message()
        if final.stop_reason == "refusal":
            log.warning("model refused: %s", getattr(final, "stop_details", None))
        self.last_usage = {"prompt_tokens": final.usage.input_tokens,
                           "output_tokens": final.usage.output_tokens, "estimated": False}


class GroqVLM:
    """Groq chat completions, streamed (free tier available). Default: Qwen 3.8 27B, the vision model on Groq.

    Groq accepts at most 3 images per request for this model (measured), sent as base64 data URLs.
    Token usage arrives on the last streamed chunk under `x_groq.usage`.
    """

    def __init__(self, cfg: Config) -> None:
        if not cfg.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        from groq import AsyncGroq

        self.cfg = cfg
        self.client = AsyncGroq(api_key=cfg.groq_api_key, max_retries=1)
        self.last_usage: dict = {}

    async def warmup(self) -> None:
        """Opens the HTTPS connection before the first turn so it is not paid on the clock."""
        try:
            async for _ in self.stream("Say OK.", [], []):
                pass
        except Exception as e:
            log.warning("warmup failed: %s", e)

    async def stream(self, text: str, images: list[bytes], history: History) -> AsyncIterator[str]:
        import base64

        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for user, assistant in history[-self.cfg.history_turns:]:
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": assistant})
        content: list[dict] = [
            {"type": "image_url",
             "image_url": {"url": "data:image/jpeg;base64," + base64.standard_b64encode(img).decode()}}
            for img in images
        ]
        content.append({"type": "text", "text": text or "(no words recognised)"})
        messages.append({"role": "user", "content": content})

        stream = await self.client.chat.completions.create(
            model=self.cfg.groq_model, messages=messages, stream=True,
            max_completion_tokens=self.cfg.max_output_tokens, temperature=0.4)
        usage = None
        async for chunk in stream:
            x = getattr(chunk, "x_groq", None)
            if x is not None and getattr(x, "usage", None):
                usage = x.usage
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        if usage:
            self.last_usage = {"prompt_tokens": usage.prompt_tokens,
                               "output_tokens": usage.completion_tokens, "estimated": False}


_LOCAL: dict[str, tuple] = {}


def _local_model(cfg: Config) -> tuple:
    """Loads the local vision-language model once per process, in fp16 on the GPU."""
    if cfg.local_vlm_model not in _LOCAL:
        import os

        os.environ.setdefault("HF_HOME", cfg.model_cache)
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(cfg.local_vlm_model, cache_dir=cfg.model_cache)
        ip = getattr(processor, "image_processor", None)
        if ip is not None and hasattr(ip, "do_image_splitting"):
            # SmolVLM/Idefics3 tile each image into up to 4x4 crops plus a global view; one view
            # of our 384 px frame keeps the prompt ~5x shorter (980 -> 185 tokens) for the same card.
            ip.do_image_splitting = False
            # It also first upscales to 2048 px; going straight to the encoder's 512 px cuts
            # preprocessing from ~148 to ~41 ms on the test laptop's CPU.
            if getattr(ip, "max_image_size", None):
                ip.size = dict(ip.max_image_size)
        model = AutoModelForImageTextToText.from_pretrained(
            cfg.local_vlm_model, dtype=torch.float16, cache_dir=cfg.model_cache).to("cuda").eval()
        _LOCAL[cfg.local_vlm_model] = (model, processor, asyncio.Lock())
    return _LOCAL[cfg.local_vlm_model]


class _GraphEngine:
    """Runs the language half of the local VLM from a static KV cache with CUDA graphs.

    On Windows each CUDA kernel launch costs ~40 us, and one eager decode step of this
    360M-parameter decoder is ~1,500 launches: ~60 ms per token, whatever the GPU. A CUDA
    graph replays the whole step as one launch (~8 ms per token, same tokens). The prompt
    is split in two:

      prefix  the images and the instructions, run eagerly (vision encoder included) into
              the static cache. This can happen while the user is still speaking.
      suffix  the question and the reply header, padded to a fixed bucket and run as one
              graph. Padding is safe: it sits after the real tokens, so they never attend
              to it, and its cache slots are masked off and later overwritten.
    """

    BUCKETS = (16, 32, 64, 128)

    def __init__(self, model, max_len: int = 2048) -> None:
        import torch
        from transformers import StaticCache

        self.model, self.max_len = model, max_len
        self.text_model, self.head = model.model.text_model, model.lm_head
        self.cache = StaticCache(config=model.config.text_config, max_batch_size=1,
                                 max_cache_len=max_len, device=model.device, dtype=model.dtype)
        self.prefix_key: str | None = None
        self.prefix_len = 0
        eos = model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.tok = torch.zeros((1, 1), dtype=torch.long, device=model.device)
        self.pos = torch.zeros((1,), dtype=torch.long, device=model.device)
        self.suffix: dict[int, tuple] = {}
        self.decode = None
        self.next_tok = None

    def _run_text(self, ids, pos):
        return self.text_model(input_ids=ids, past_key_values=self.cache, cache_position=pos,
                               use_cache=True).last_hidden_state

    def capture(self, warm_inputs) -> None:
        """Captures the graphs. Needs one real prefill first, so the cache tensors exist."""
        import torch

        with torch.inference_mode():
            self.prefill("warm", warm_inputs)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            # Warm-up and capture run for real, so point them at the end of the cache.
            self.tok.zero_(); self.pos.fill_(self.max_len - 1)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.head(self._run_text(self.tok, self.pos)[:, -1]).argmax(-1)
            torch.cuda.current_stream().wait_stream(stream)
            self.decode = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.decode):
                self.next_tok = self.head(self._run_text(self.tok, self.pos)[:, -1]).argmax(-1)
            for b in self.BUCKETS:
                ids = torch.zeros((1, b), dtype=torch.long, device=self.model.device)
                pos = torch.arange(self.max_len - b, self.max_len, device=self.model.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._run_text(ids, pos)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    hidden = self._run_text(ids, pos)
                self.suffix[b] = (graph, ids, pos, hidden)
        self.prefix_key = None  # the warm prefix's cache slots were overwritten above

    def prefill(self, key: str, inputs) -> None:
        """Runs the prefix (images included) into the cache, unless it is already there."""
        import torch

        if key == self.prefix_key:
            return
        from . import gpu

        n = int(inputs["input_ids"].shape[1])
        self.prefix_key = None  # invalid while being overwritten (also if this fails)
        gpu.yield_to_urgent()
        with gpu.LOCK, torch.inference_mode():
            self.model(**inputs, past_key_values=self.cache, use_cache=True,
                       cache_position=torch.arange(n, device=self.model.device))
            torch.cuda.synchronize()
        self.prefix_key, self.prefix_len = key, n

    def fits(self, n_suffix: int, max_new: int) -> bool:
        return (n_suffix <= self.BUCKETS[-1]
                and self.prefix_len + self.BUCKETS[-1] + max_new < self.max_len)

    def generate(self, suffix: list[int], max_new: int, stop, emit) -> int:
        """Greedy decoding after the cached prefix. Returns the number of tokens generated."""
        import torch

        from . import gpu

        n, s = self.prefix_len, len(suffix)
        b = next(b for b in self.BUCKETS if b >= s)
        graph, ids, pos, hidden = self.suffix[b]
        with torch.inference_mode():
            gpu.yield_to_urgent()
            with gpu.LOCK:
                ids.zero_()
                ids[0, :s] = torch.tensor(suffix, device=ids.device)
                pos.copy_(torch.arange(n, n + b, device=pos.device))
                graph.replay()
                tok = int(self.head(hidden[:, s - 1]).argmax(-1).item())
            p, out = n + s, 0
            while tok not in self.eos and not stop.is_set():
                emit(tok)
                out += 1
                if out >= max_new:
                    break
                gpu.yield_to_urgent()  # a transcription waiting for the GPU goes first
                with gpu.LOCK:
                    self.tok.fill_(tok); self.pos.fill_(p)
                    self.decode.replay()
                    tok = int(self.next_tok.item())
                p += 1
        return out


_ENGINE: dict = {}


class LocalVLM:
    """A small vision-language model on the local GPU (Hugging Face transformers, fp16).

    No network and no quota. Generation runs in a worker thread; tokens are streamed into
    the event loop; cancelling the stream (barge-in, dropped speculation) stops generation
    at the next token. One generation runs on the GPU at a time.

    With the CUDA-graph engine (see _GraphEngine) the image part of the prompt can be
    computed ahead with prefetch(), while the user is still talking; stream() then only
    runs the question. Without it (LOCAL_VLM_GRAPHS=0, or a prompt too long for the
    cache) it falls back to transformers' generate().
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.model, self.processor, self.lock = _local_model(cfg)
        self.engine: _GraphEngine | None = _ENGINE.get(cfg.local_vlm_model)
        self.last_usage: dict = {}
        self.prefix_cached = False  # for metrics: was the image prefix ready before this turn?

    async def warmup(self) -> None: ...

    def _parts(self, text: str, n_images: int, history: History) -> tuple[str, str]:
        """The chat prompt split into (prefix, suffix): images and instructions, then the question."""
        messages: list[dict] = []
        turns = min(self.cfg.history_turns, self.cfg.local_history_turns)
        for user, assistant in (history[-turns:] if turns > 0 else []):
            messages.append({"role": "user", "content": [{"type": "text", "text": user}]})
            messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant}]})
        question = f"\n\nUser: {text or '(no words recognised)'}"
        content = [{"type": "image"} for _ in range(n_images)]
        # Small models follow the instructions better inside the user turn than as a system turn.
        content.append({"type": "text", "text": SYSTEM_PROMPT + question})
        messages.append({"role": "user", "content": content})
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        i = prompt.rindex(question)
        return prompt[:i], prompt[i:]

    def _prefix_inputs(self, prefix: str, images: list[bytes]):
        import io

        from PIL import Image

        pil = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
        inputs = self.processor(text=prefix, images=pil or None, return_tensors="pt")
        return inputs.to(self.model.device, dtype=self.model.dtype) if pil else inputs.to(self.model.device)

    @staticmethod
    def _key(prefix: str, images: list[bytes]) -> str:
        import hashlib

        h = hashlib.sha1(prefix.encode())
        for b in images:
            h.update(hashlib.sha1(b).digest())
        return h.hexdigest()

    def _prefill(self, prefix: str, images: list[bytes]) -> None:
        key = self._key(prefix, images)
        if key != self.engine.prefix_key:
            self.engine.prefill(key, self._prefix_inputs(prefix, images))

    async def prefetch(self, images: list[bytes], history: History) -> bool:
        """Computes the image part of the next prompt now (vision encoder + prefill)."""
        if self.engine is None or self.lock.locked():
            return False
        prefix, _ = self._parts("", len(images), history)
        key = self._key(prefix, images)
        if key == self.engine.prefix_key:
            return True
        inputs = await asyncio.to_thread(self._prefix_inputs, prefix, images)  # CPU, outside the lock
        if self.lock.locked():  # a turn started meanwhile: it has priority
            return False
        await self.lock.acquire()
        loop = asyncio.get_running_loop()
        done = loop.create_future()

        def run() -> None:  # frees the lock itself, so a cancelled caller cannot free it early
            try:
                self.engine.prefill(key, inputs)
            finally:
                loop.call_soon_threadsafe(self.lock.release)
                loop.call_soon_threadsafe(lambda: done.done() or done.set_result(None))

        import threading

        threading.Thread(target=run, daemon=True).start()
        await asyncio.shield(done)
        return self.engine.prefix_key == key

    def has_prefix(self, images: list[bytes], history: History) -> bool:
        if self.engine is None:
            return False
        prefix, _ = self._parts("", len(images), history)
        return self.engine.prefix_key == self._key(prefix, images)

    async def stream(self, text: str, images: list[bytes], history: History) -> AsyncIterator[str]:
        import threading

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        end = object()
        tokenizer = self.processor.tokenizer
        ids: list[int] = []
        sent = [""]

        def emit(tok: int) -> None:
            """Sends text as each token arrives (TextStreamer waits for whole words, which
            would hold back a one-word answer like "Red." until generation ends)."""
            ids.append(tok)
            t = tokenizer.decode(ids, skip_special_tokens=True)
            if not t.endswith("\ufffd") and len(t) > len(sent[0]):  # wait out half characters
                loop.call_soon_threadsafe(queue.put_nowait, t[len(sent[0]):])
                sent[0] = t

        # The lock is released by the worker thread when it has finished with the GPU, not
        # here: a cancelled stream (barge-in) returns at once instead of waiting for a
        # prefill in progress, and the next generation still waits for the GPU to be free.
        await self.lock.acquire()
        try:
            prefix, suffix = self._parts(text, len(images), history)
            suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
        except BaseException:
            self.lock.release()
            raise
        usage = {"prompt_tokens": 0, "output_tokens": 0, "estimated": False}
        use_graphs = self.engine is not None
        self.prefix_cached = use_graphs and self.engine.prefix_key == self._key(prefix, images)

        def run() -> None:
            try:
                if use_graphs and not stop.is_set():
                    self._prefill(prefix, images)
                if stop.is_set():
                    pass
                elif use_graphs and self.engine.fits(len(suffix_ids), self.cfg.max_output_tokens):
                    usage["prompt_tokens"] = self.engine.prefix_len + len(suffix_ids)
                    usage["output_tokens"] = self.engine.generate(
                        suffix_ids, self.cfg.max_output_tokens, stop, emit)
                else:
                    usage.update(self._generate_eager(prefix, suffix_ids, images, stop, emit))
            except Exception as e:  # surfaced to the caller below
                loop.call_soon_threadsafe(queue.put_nowait, e)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, end)
                loop.call_soon_threadsafe(self.lock.release)

        threading.Thread(target=run, daemon=True).start()
        try:
            while (item := await queue.get()) is not end:
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()  # the worker stops at its next token and then frees the lock
        self.last_usage = usage

    def _generate_eager(self, prefix: str, suffix_ids: list[int], images: list[bytes], stop, emit) -> dict:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        from transformers.generation.streamers import BaseStreamer

        inputs = self._prefix_inputs(prefix, images)
        tail = torch.tensor([suffix_ids], device=self.model.device)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], tail], 1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        n_prompt = int(inputs["input_ids"].shape[1])

        class _Streamer(BaseStreamer):
            first = True

            def put(self, value) -> None:
                if self.first:  # the first call carries the prompt
                    self.first = False
                    return
                for tok in value.reshape(-1).tolist():
                    emit(tok)

            def end(self) -> None: ...

        class _Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return stop.is_set()

        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.cfg.max_output_tokens, do_sample=False,
                                      streamer=_Streamer(), stopping_criteria=StoppingCriteriaList([_Stop()]))
        return {"prompt_tokens": n_prompt, "output_tokens": int(out.shape[1]) - n_prompt}


async def preload(cfg: Config) -> None:
    """Loads and warms the local model off the event loop, before any session opens."""
    if cfg.pick("vlm") == "real" and cfg.vlm_provider == "local":
        await asyncio.to_thread(_local_model, cfg)
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (384, 288), (200, 60, 60)).save(buf, "JPEG")
        vlm = LocalVLM(cfg)
        for _ in range(2):  # the first image pass initialises the vision kernels (seconds)
            async for _ in vlm.stream("What colour is this?", [buf.getvalue()], []):
                pass
        if cfg.local_vlm_graphs and cfg.local_vlm_model not in _ENGINE:
            try:
                engine = _GraphEngine(vlm.model)
                prefix, _ = vlm._parts("", 1, [])
                await asyncio.to_thread(engine.capture, vlm._prefix_inputs(prefix, [buf.getvalue()]))
                _ENGINE[cfg.local_vlm_model] = engine
                vlm = LocalVLM(cfg)
                for _ in range(2):
                    async for _ in vlm.stream("What colour is this?", [buf.getvalue()], []):
                        pass
            except Exception:  # graphs are an optimisation: fall back to generate()
                log.exception("CUDA-graph decoding unavailable; using transformers generate()")
                _ENGINE.pop(cfg.local_vlm_model, None)


def make_vlm(cfg: Config):
    if cfg.pick("vlm") != "real":
        return MockVLM(cfg)
    provider = {"local": LocalVLM, "gemini": GeminiVLM, "claude": ClaudeVLM, "groq": GroqVLM}.get(cfg.vlm_provider)
    if provider is None:
        raise RuntimeError(f"unknown VLM_PROVIDER={cfg.vlm_provider!r} (use groq, claude or gemini)")
    return provider(cfg)
