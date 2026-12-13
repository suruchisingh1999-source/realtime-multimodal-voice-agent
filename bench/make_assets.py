"""Builds the fixed benchmark inputs (already committed; re-run only to change them).

- bench/scenes/*.jpg  synthetic camera scenes with a known answer (colour, word, count)
- bench/clips/*.wav   spoken questions, 16 kHz mono, synthesised with espeak-ng
- bench/cases.json    question + scene + expected keywords for each test case

Needs espeak-ng and ffmpeg only for the clips; scenes need Pillow.
"""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
SCENES, CLIPS = HERE / "scenes", HERE / "clips"

QUESTIONS = {
    "q_colour": "What colour is the shape in front of me?",
    "q_word": "What word is written on the card?",
    "q_count": "How many circles can you see?",
    "q_describe": "Describe what you see in one short sentence.",
    "interrupt": "Wait, stop.",
}

CASES = [
    {"id": "colour_red", "question": "q_colour", "scene": "A", "expect": ["red"]},
    {"id": "word_river", "question": "q_word", "scene": "B", "expect": ["river"]},
    {"id": "count_three", "question": "q_count", "scene": "C", "expect": ["three", "3"]},
    {"id": "word_apple", "question": "q_word", "scene": "A", "expect": ["apple"]},
    {"id": "colour_blue", "question": "q_colour", "scene": "B", "expect": ["blue"]},
    {"id": "describe_green", "question": "q_describe", "scene": "C", "expect": ["green", "circle"]},
]


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def scene(kind: str) -> Image.Image:
    img = Image.new("RGB", (640, 480), (236, 232, 224))
    d = ImageDraw.Draw(img)
    d.rectangle([150, 60, 490, 420], fill=(255, 255, 255), outline=(60, 60, 60), width=4)
    if kind == "A":
        d.ellipse([240, 100, 400, 260], fill=(214, 40, 40))
        word = "APPLE"
    elif kind == "B":
        d.rectangle([240, 100, 400, 260], fill=(36, 84, 214))
        word = "RIVER"
    else:
        for x in (190, 290, 390):
            d.ellipse([x, 140, x + 70, 210], fill=(40, 160, 70))
        word = "CLOUD"
    f = _font(56)
    w = d.textlength(word, font=f)
    d.text((320 - w / 2, 300), word, fill=(20, 20, 20), font=f)
    return img


def noisy(img: Image.Image, seed: int, sigma: float = 3.0) -> Image.Image:
    """Camera-like sensor noise, so 'unchanged' frames are not byte-identical."""
    rng = np.random.default_rng(seed)
    a = np.asarray(img, dtype=np.float32) + rng.normal(0, sigma, (480, 640, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def speech_onset_ms(path: Path) -> int:
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    win = 160
    for i in range(0, len(x) - win, win):
        if np.sqrt(np.mean(x[i:i + win] ** 2)) > 0.02:
            return int(i / 16)
    return 0


def main() -> None:
    SCENES.mkdir(exist_ok=True)
    CLIPS.mkdir(exist_ok=True)
    for k in "ABC":
        scene(k).save(SCENES / f"{k}.jpg", quality=85)
    onsets = {}
    for key, text in QUESTIONS.items():
        raw, out = CLIPS / f"{key}.raw.wav", CLIPS / f"{key}.wav"
        subprocess.run(["espeak-ng", "-v", "en-us", "-s", "155", "-w", str(raw), text], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ar", "16000", "-ac", "1",
                        "-sample_fmt", "s16", str(out)], check=True)
        raw.unlink()
        onsets[key] = speech_onset_ms(out)
    manifest = {"questions": QUESTIONS, "onset_ms": onsets, "cases": CASES}
    (HERE / "cases.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("wrote", len(CASES), "cases,", len(QUESTIONS), "clips, 3 scenes")


if __name__ == "__main__":
    main()
