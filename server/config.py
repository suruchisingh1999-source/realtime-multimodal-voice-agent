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
    vlm_provider: str = field(default_factory=lambda: _env("VLM_PROVIDER", "local"))  # local | groq | claude | gemini
    local_vlm_model: str = field(default_factory=lambda: _env("LOCAL_VLM_MODEL", "HuggingFaceTB/SmolVLM-500M-Instruct"))
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: _env("GROQ_MODEL", "qwen/qwen3.8-27b"))
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY", ""))
    claude_model: str = field(default_factory=lambda: _env("CLAUDE_MODEL", "claude-haiku-5-5"))
    claude_effort: str = field(default_factory=lambda: _env("CLAUDE_EFFORT", "low"))
    claude_disable_thinking: bool = field(default_factory=lambda: _env("CLAUDE_DISABLE_THINKING", "1") == "1")
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-flash-latest"))
    gemini_disable_thinking: bool = field(default_factory=lambda: _env("GEMINI_DISABLE_THINKING", "1") == "1")
    deepgram_api_key: str = field(default_factory=lambda: _env("DEEPGRAM_API_KEY", ""))
    asr_provider: str = field(default_factory=lambda: _env("ASR_PROVIDER", "whisper"))  # whisper (local GPU) | deepgram
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "small.en"))
    whisper_device: str = field(default_factory=lambda: _env("WHISPER_DEVICE", "cuda"))   # cuda | cpu
    whisper_compute: str = field(default_factory=lambda: _env("WHISPER_COMPUTE", "float16"))
    # Local model weights are cached here (on the project drive), not in the user profile.
    model_cache: str = field(default_factory=lambda: _env("MODEL_CACHE", str(ROOT / "models" / "hf")))
    deepgram_asr_model: str = field(default_factory=lambda: _env("DEEPGRAM_ASR_MODEL", "nova-3"))
    deepgram_tts_model: str = field(default_factory=lambda: _env("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en"))
    tts_transport: str = field(default_factory=lambda: _env("TTS_TRANSPORT", "ws"))  # ws | http
    tts_provider: str = field(default_factory=lambda: _env("TTS_PROVIDER", "piper"))  # piper (local) | deepgram
    piper_voice: str = field(default_factory=lambda: _env(
        "PIPER_VOICE", str(ROOT / "models" / "piper" / "en_US-lessac-medium.onnx")))

    # Audio
    in_rate: int = 16000          # mic audio from the browser
    out_rate: int = 24000         # TTS audio to the browser

    # Voice activity detection (Silero, 32 ms windows)
    vad_threshold: float = field(default_factory=lambda: _f("VAD_THRESHOLD", 0.5))
    vad_silence_ms: int = field(default_factory=lambda: _i("VAD_SILENCE_MS", 300))
    vad_min_speech_ms: int = field(default_factory=lambda: _i("VAD_MIN_SPEECH_MS", 64))
    barge_in_min_ms: int = field(default_factory=lambda: _i("BARGE_IN_MIN_MS", 96))
    barge_in_threshold: float = field(default_factory=lambda: _f("BARGE_IN_THRESHOLD", 0.6))
    # With a local recogniser: transcribe and start answering after this much silence, before the
    # end of turn; the answer is kept only if the user stays silent until the end. 0 = off.
    early_start_ms: int = field(default_factory=lambda: _i("EARLY_START_MS", 96))
    vad_model_path: str = field(default_factory=lambda: _env("VAD_MODEL_PATH", str(ROOT / "models" / "silero_vad.onnx")))

    # Vision buffer
    vision_policy: str = field(default_factory=lambda: _env("VISION_POLICY", "filtered"))  # filtered | latest | all
    frame_diff_threshold: float = field(default_factory=lambda: _f("FRAME_DIFF_THRESHOLD", 6.0))
    max_images_per_turn: int = field(default_factory=lambda: _i("MAX_IMAGES_PER_TURN", 3))
    keyframe_window_s: float = field(default_factory=lambda: _f("KEYFRAME_WINDOW_S", 10.0))
    image_max_side: int = field(default_factory=lambda: _i("IMAGE_MAX_SIDE", 384))

    # Conversation
    history_turns: int = field(default_factory=lambda: _i("HISTORY_TURNS", 6))
    # A 500M model copies earlier answers ("Red." again for a blue card) when given many turns.
    local_history_turns: int = field(default_factory=lambda: _i("LOCAL_HISTORY_TURNS", 0))
    # CUDA-graph decoding for the local VLM (~60 -> ~8 ms per token on Windows); 0 = generate()
    local_vlm_graphs: bool = field(default_factory=lambda: _env("LOCAL_VLM_GRAPHS", "1") != "0")
    # Shortest first spoken piece. Local TTS has no per-request cost, so even "Red." goes at once;
    # a cloud TTS round trip is only worth it for a longer piece.
    first_piece_min_chars: int = field(default_factory=lambda: _i("FIRST_PIECE_MIN_CHARS", 0))  # 0 = auto
    max_output_tokens: int = field(default_factory=lambda: _i("MAX_OUTPUT_TOKENS", 160))

    # Mock latencies (ms) so mock mode behaves like a realistic pipeline
    mock_asr_ms: int = field(default_factory=lambda: _i("MOCK_ASR_MS", 60))
    mock_llm_first_ms: int = field(default_factory=lambda: _i("MOCK_LLM_FIRST_MS", 150))
    mock_llm_token_ms: int = field(default_factory=lambda: _i("MOCK_LLM_TOKEN_MS", 15))
    mock_tts_first_ms: int = field(default_factory=lambda: _i("MOCK_TTS_FIRST_MS", 80))

    metrics_dir: str = field(default_factory=lambda: _env("METRICS_DIR", str(ROOT / "results")))
    port: int = field(default_factory=lambda: _i("PORT", 8000))

    def uses_gpu(self) -> bool:
        return ((self.pick("asr") == "real" and self.asr_provider == "whisper" and self.whisper_device == "cuda")
                or (self.pick("vlm") == "real" and self.vlm_provider == "local"))

    def first_piece_chars(self) -> int:
        if self.first_piece_min_chars:
            return self.first_piece_min_chars
        return 2 if self.tts_provider == "piper" or self.pick("tts") != "real" else 24

    def pick(self, component: str) -> str:
        override = getattr(self, f"{component}_backend")
        return override or self.backend


CONFIG = Config()
