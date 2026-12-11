"""All tunables in one place, read from environment variables (.env supported)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _f(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _i(name: str, default: int) -> int:
    return int(_env(name, str(default)))


@dataclass
class Config:
    # Which adapters to use: "mock" runs without any API key.
    backend: str = field(default_factory=lambda: _env("BACKEND", "mock"))
    asr_backend: str = field(default_factory=lambda: _env("ASR_BACKEND", ""))
    vlm_backend: str = field(default_factory=lambda: _env("VLM_BACKEND", ""))
    tts_backend: str = field(default_factory=lambda: _env("TTS_BACKEND", ""))

    # Keys and models
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-flash-latest"))
    gemini_disable_thinking: bool = field(default_factory=lambda: _env("GEMINI_DISABLE_THINKING", "1") == "1")
    deepgram_api_key: str = field(default_factory=lambda: _env("DEEPGRAM_API_KEY", ""))
    deepgram_asr_model: str = field(default_factory=lambda: _env("DEEPGRAM_ASR_MODEL", "nova-3"))
    deepgram_tts_model: str = field(default_factory=lambda: _env("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en"))

    # Audio
    in_rate: int = 16000          # mic audio from the browser
    out_rate: int = 24000         # TTS audio to the browser

    # Voice activity detection (Silero, 32 ms windows)
    vad_threshold: float = field(default_factory=lambda: _f("VAD_THRESHOLD", 0.5))
    vad_silence_ms: int = field(default_factory=lambda: _i("VAD_SILENCE_MS", 300))
    vad_min_speech_ms: int = field(default_factory=lambda: _i("VAD_MIN_SPEECH_MS", 64))
    barge_in_min_ms: int = field(default_factory=lambda: _i("BARGE_IN_MIN_MS", 96))
    barge_in_threshold: float = field(default_factory=lambda: _f("BARGE_IN_THRESHOLD", 0.6))
    vad_model_path: str = field(default_factory=lambda: _env("VAD_MODEL_PATH", str(ROOT / "models" / "silero_vad.onnx")))

    # Vision buffer
    vision_policy: str = field(default_factory=lambda: _env("VISION_POLICY", "filtered"))  # filtered | latest | all
    frame_diff_threshold: float = field(default_factory=lambda: _f("FRAME_DIFF_THRESHOLD", 6.0))
    max_images_per_turn: int = field(default_factory=lambda: _i("MAX_IMAGES_PER_TURN", 3))
    keyframe_window_s: float = field(default_factory=lambda: _f("KEYFRAME_WINDOW_S", 10.0))
    image_max_side: int = field(default_factory=lambda: _i("IMAGE_MAX_SIDE", 384))

    # Conversation
    history_turns: int = field(default_factory=lambda: _i("HISTORY_TURNS", 6))
    max_output_tokens: int = field(default_factory=lambda: _i("MAX_OUTPUT_TOKENS", 160))

    # Mock latencies (ms) so mock mode behaves like a realistic pipeline
    mock_asr_ms: int = field(default_factory=lambda: _i("MOCK_ASR_MS", 60))
    mock_llm_first_ms: int = field(default_factory=lambda: _i("MOCK_LLM_FIRST_MS", 150))
    mock_llm_token_ms: int = field(default_factory=lambda: _i("MOCK_LLM_TOKEN_MS", 15))
    mock_tts_first_ms: int = field(default_factory=lambda: _i("MOCK_TTS_FIRST_MS", 80))

    metrics_dir: str = field(default_factory=lambda: _env("METRICS_DIR", str(ROOT / "results")))
    port: int = field(default_factory=lambda: _i("PORT", 8000))

    def pick(self, component: str) -> str:
        override = getattr(self, f"{component}_backend")
        return override or self.backend


CONFIG = Config()
