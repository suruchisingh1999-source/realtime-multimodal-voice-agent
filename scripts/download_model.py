"""Fetches the local models if they are not already in models/:

- Silero VAD ONNX model (MIT licence), 2 MB
- Piper voice en_US-lessac-medium (ONNX + JSON, ~63 MB) from the official rhasspy/piper-voices
  repository on Hugging Face, for local text-to-speech (TTS_PROVIDER=piper)
"""
import subprocess
import sys
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"
VAD_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
VOICE = "en_US-lessac-medium"

vad = MODELS / "silero_vad.onnx"
if vad.exists() and vad.stat().st_size > 1_000_000:
    print("model present:", vad)
else:
    MODELS.mkdir(exist_ok=True)
    urllib.request.urlretrieve(VAD_URL, vad)
    print("downloaded", vad, vad.stat().st_size, "bytes")

voice = MODELS / "piper" / f"{VOICE}.onnx"
if voice.exists() and voice.with_suffix(".onnx.json").exists():
    print("voice present:", voice)
else:
    voice.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "piper_tts.download_voices", "--download-dir", str(voice.parent), VOICE],
                   check=True)
    print("downloaded", voice)
