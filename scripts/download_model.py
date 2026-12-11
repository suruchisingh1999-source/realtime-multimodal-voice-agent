"""Fetches the Silero VAD ONNX model (MIT licence) if it is not already in models/."""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
dest = Path(__file__).resolve().parent.parent / "models" / "silero_vad.onnx"

if dest.exists() and dest.stat().st_size > 1_000_000:
    print("model present:", dest)
else:
    dest.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(URL, dest)
    print("downloaded", dest, dest.stat().st_size, "bytes")
