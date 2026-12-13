"""A simulated live webcam: a person who sways and moves while talking, sensor noise,
auto-exposure flicker and JPEG compression, with cards held up at given times.

The benchmark's fixed scenes are perfectly still, which hides what a real camera does to
the frame filter and to the image prefetch. A first live session kept 92% of frames.

    frames = webcam_frames(seconds=30, cards={8: "A", 18: "B"})   # list of (t, jpeg)
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
W, H = 512, 384


def _card(scene: str, size=(150, 190)) -> Image.Image:
    return Image.open(HERE / "scenes" / f"{scene}.jpg").convert("RGB").resize(size)


def webcam_frames(seconds: float = 30.0, fps: float = 2.0, cards: dict[float, str] | None = None,
                  seed: int = 0, noise: float = 4.0, sway_px: float = 25.0) -> list[tuple[float, bytes]]:
    """Frames at `fps`. `cards` maps a time in s to a scene (bench/scenes/<name>.jpg) held up
    from then on, in front of the person's chest."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    room = np.stack([90 + 40 * xx / W, 85 + 30 * yy / H, 80 + 0 * xx], -1)  # a dim wall
    events = sorted((cards or {}).items())
    out = []
    for i in range(int(seconds * fps)):
        t = i / fps
        img = Image.fromarray(room.astype(np.uint8))
        d = ImageDraw.Draw(img)
        # the person: sways slowly, nods and shifts a little at random
        dx = sway_px * np.sin(2 * np.pi * t / 3.1) + rng.normal(0, 4)
        dy = 6 * np.sin(2 * np.pi * t / 1.7) + rng.normal(0, 2)
        cx, cy = W / 2 + dx, H / 2 + dy
        d.ellipse([cx - 120, cy + 40, cx + 120, cy + 260], fill=(95, 95, 100))       # shirt (grey: a coloured one is a fair answer to "what colour is the shape")
        d.ellipse([cx - 55, cy - 110, cx + 55, cy + 30], fill=(205, 160, 130))       # face
        d.ellipse([cx - 60, cy - 125, cx + 60, cy - 60], fill=(50, 35, 30))          # hair
        held = [s for at, s in events if at <= t]
        if held:
            img.paste(_card(held[-1]), (int(cx - 75), int(cy + 20)))
        a = np.asarray(img, dtype=np.float32)
        a = a * (1 + rng.normal(0, 0.02)) + rng.normal(0, noise, a.shape)  # exposure + noise
        buf = io.BytesIO()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=70)
        out.append((t, buf.getvalue()))
    return out
