"""Dynamic visual buffering (Phase 2).

The browser sends ~2 JPEG frames per second. Sending all of them to the VLM would
flood its context and add latency, so every frame is reduced to a 24x24 colour
thumbnail and compared with the last kept frame. Only frames that differ by more
than the threshold (mean absolute difference, 0-255 scale) become keyframes.

The threshold adapts to the camera. A live webcam is never still: sensor noise,
auto-exposure and a person moving while they talk change every frame a little. With a
fixed threshold of 6 a live session kept 92% of frames. So frames are compared at
their best alignment within a small shift (a sway is not new content), the filter tracks
the usual frame-to-frame change (the median of the last 8), and a keyframe must differ by
`motion_factor` times that, and never less than `diff_threshold`. A static scene keeps
the fixed threshold; a new object held up still clears the raised one. On the simulated
webcam (bench/webcam_sim.py) this keeps 2 of 60 frames instead of 41. What it misses: one
small card swapped for another at the same spot while the person moves. The newest frame
is always sent, so questions about what is in view now are not affected.

At the end of a user turn the VLM receives at most `max_images` images: the latest
frame (what the user sees now) plus the most recent keyframes that differ from it
(what changed while they were talking). Images are downscaled to `image_max_side`.

Policies, for the ablation study:
    filtered - the method above (default)
    latest   - only the newest frame
    all      - every frame from the last `window_s` seconds (the naive baseline)
"""

from __future__ import annotations

import io
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image


@dataclass
class Frame:
    jpeg: bytes
    thumb: np.ndarray
    t: float


@dataclass
class VisionStats:
    received: int = 0
    kept: int = 0
    bytes_received: int = 0
    decode_ms_total: float = 0.0
    threshold: float = 0.0

    def as_dict(self) -> dict:
        return {
            "frames_received": self.received,
            "frames_kept": self.kept,
            "keep_ratio": round(self.kept / self.received, 3) if self.received else 0.0,
            "avg_filter_ms": round(self.decode_ms_total / self.received, 2) if self.received else 0.0,
            "threshold": round(self.threshold, 1),
        }


def _thumb(img: Image.Image) -> np.ndarray:
    # Colour matters: a red and a blue card can have the same grayscale brightness.
    return np.asarray(img.convert("RGB").resize((24, 24), Image.BILINEAR), dtype=np.float32)


def _diff(a: np.ndarray, b: np.ndarray, reach: int = 2) -> float:
    """Mean absolute difference, at the best alignment within +-`reach` thumbnail pixels
    (+-2 px of 24 is about +-40 px of a 512 px frame). A person swaying in front of the camera
    then barely counts; something new in view still does. 25 alignments of 24x24: <1 ms."""
    n, best = a.shape[0], float("inf")
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            pa = a[max(0, dy):n + min(0, dy), max(0, dx):n + min(0, dx)]
            pb = b[max(0, -dy):n + min(0, -dy), max(0, -dx):n + min(0, -dx)]
            best = min(best, float(np.mean(np.abs(pa - pb))))
    return best


class VisionBuffer:
    def __init__(self, policy: str = "filtered", diff_threshold: float = 6.0, max_images: int = 3,
                 window_s: float = 10.0, image_max_side: int = 384, clock=time.monotonic,
                 motion_factor: float = 2.5) -> None:
        self.policy = policy
        self.diff_threshold = diff_threshold
        self.motion_factor = motion_factor
        self.recent_diffs: deque[float] = deque(maxlen=8)  # frame-to-frame change, for the threshold
        self.max_images = max_images
        self.window_s = window_s
        self.image_max_side = image_max_side
        self.clock = clock
        self.latest: Frame | None = None
        self.keyframes: deque[Frame] = deque(maxlen=32)
        self.all_frames: deque[Frame] = deque(maxlen=64)
        self.stats = VisionStats()

    def add(self, jpeg: bytes) -> bool:
        """Store a frame. Returns True if it was kept as a keyframe."""
        t0 = time.perf_counter()
        img = Image.open(io.BytesIO(jpeg))
        frame = Frame(jpeg=jpeg, thumb=_thumb(img), t=self.clock())
        self.stats.received += 1
        self.stats.bytes_received += len(jpeg)
        if self.latest is not None:
            self.recent_diffs.append(_diff(frame.thumb, self.latest.thumb))
        self.latest = frame
        self.all_frames.append(frame)
        last = self.keyframes[-1] if self.keyframes else None
        kept = last is None or _diff(frame.thumb, last.thumb) > self.threshold()
        if kept:
            self.keyframes.append(frame)
            self.stats.kept += 1
        self.stats.decode_ms_total += (time.perf_counter() - t0) * 1000
        return kept

    def threshold(self) -> float:
        """Keyframe threshold: the fixed minimum, raised on a camera that is always changing."""
        t = self.diff_threshold
        if len(self.recent_diffs) >= 3:
            t = max(t, self.motion_factor * float(np.median(self.recent_diffs)))
        self.stats.threshold = t
        return t

    def select(self) -> list[Frame]:
        """Frames to send to the VLM for this turn, oldest first."""
        if self.latest is None:
            return []
        now = self.clock()
        if self.policy == "latest":
            return [self.latest]
        if self.policy == "all":
            return [f for f in self.all_frames if now - f.t <= self.window_s]
        picked = [self.latest]
        for kf in reversed(self.keyframes):
            if len(picked) >= self.max_images:
                break
            if now - kf.t > self.window_s:
                break
            if all(_diff(kf.thumb, p.thumb) > self.threshold() for p in picked):
                picked.append(kf)
        return list(reversed(picked))

    def same_view(self, a: list[Frame], b: list[Frame]) -> bool:
        """True if two selections show the same scene: pairwise thumbnail difference no larger
        than the keyframe threshold, i.e. nothing a new keyframe would have been kept for."""
        t = self.threshold()
        return len(a) == len(b) and all(_diff(x.thumb, y.thumb) <= t for x, y in zip(a, b))

    def encode(self, frames: list[Frame]) -> list[bytes]:
        """Downscale for the model. Small images keep VLM prompt tokens and upload time low."""
        out = []
        for f in frames:
            img = Image.open(io.BytesIO(f.jpeg)).convert("RGB")
            img.thumbnail((self.image_max_side, self.image_max_side))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
            out.append(buf.getvalue())
        return out
