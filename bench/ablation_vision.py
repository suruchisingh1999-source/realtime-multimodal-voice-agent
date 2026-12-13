"""Phase 2 ablation: how many frames to send, and what is lost by sending fewer.

A 9-second camera sequence at 2 fps (18 noisy frames) shows three cards in turn:
red circle "APPLE", blue square "RIVER", three green circles "CLOUD". Then two
questions are asked:
    now     - "What colour are the shapes on the card in front of me now?"  -> green
    history - "What word was written on the first card I showed you?"       -> apple

Each policy (all / filtered / latest) is scored on frames sent, image bytes,
VLM prompt tokens, time to first token, and accuracy. With BACKEND=mock only the
counts are real; set VLM_BACKEND=real (and the key for VLM_PROVIDER) for tokens and accuracy.

    python -m bench.ablation_vision [--repeats 3]
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import statistics as st
import time
from pathlib import Path

import numpy as np
from PIL import Image

from bench.grading import is_correct

from server.config import CONFIG
from server.llm import make_vlm, preload
from server.vision import VisionBuffer

HERE = Path(__file__).parent
RES = HERE.parent / "results"

QUESTIONS = [
    ("now", "What colour are the shapes on the card in front of me now?", ["green"]),
    ("history", "What word was written on the first card I showed you?", ["apple"]),
]


def frames() -> list[bytes]:
    out = []
    for i, scene in enumerate("AAAAAABBBBBBCCCCCC"):
        a = np.asarray(Image.open(HERE / "scenes" / f"{scene}.jpg"), dtype=np.float32)
        a = np.clip(a + np.random.default_rng(i).normal(0, 3, a.shape), 0, 255).astype(np.uint8)
        b = io.BytesIO()
        Image.fromarray(a).save(b, format="JPEG", quality=70)
        out.append(b.getvalue())
    return out


POLICIES = ("all", "recent3", "filtered", "latest")


async def run(repeats: int, pace: float) -> None:
    seq = frames()
    await preload(CONFIG)  # local model: load, warm and build the CUDA-graph engine, as the server does
    vlm = make_vlm(CONFIG)
    rows = []
    for policy in POLICIES:
        t = [0.0]
        # recent3: the naive way to fit the same 3-image budget (keep the 3 newest frames)
        buf = VisionBuffer("all" if policy == "recent3" else policy, CONFIG.frame_diff_threshold, CONFIG.max_images_per_turn,
                           window_s=15, image_max_side=CONFIG.image_max_side, clock=lambda: t[0])
        for f in seq:
            buf.add(f)
            t[0] += 0.5
        picked = buf.select()
        if policy == "recent3":
            picked = picked[-CONFIG.max_images_per_turn:]
        images = buf.encode(picked)
        for qid, q, expect in QUESTIONS:
            for rep in range(repeats):
                t0 = time.perf_counter()
                first, text, error = None, "", None
                vlm.last_usage = {}
                if getattr(vlm, "engine", None) is not None:
                    vlm.engine.prefix_key = None  # measure the images' full cost, not a cached prefix
                try:
                    async for tok in vlm.stream(q, images, []):
                        if first is None:
                            first = (time.perf_counter() - t0) * 1000
                        text += tok
                except Exception as e:  # e.g. the provider rejects 18 images in one request
                    error = f"{type(e).__name__}: {e}"[:200]
                rows.append({"policy": policy, "question": qid, "rep": rep, "frames_received": len(seq),
                             "frames_kept": buf.stats.kept, "images_sent": len(images),
                             "image_kb": round(sum(map(len, images)) / 1024, 1),
                             "prompt_tokens": vlm.last_usage.get("prompt_tokens"),
                             "tokens_estimated": vlm.last_usage.get("estimated", False),
                             "first_token_ms": round(first or 0, 1), "answer": text.strip(),
                             "correct": is_correct(text, expect), "error": error})
                print(f"{policy:8s} {qid:7s} imgs={len(images):2d} tokens={rows[-1]['prompt_tokens']} "
                      f"first_token={rows[-1]['first_token_ms']} ms correct={rows[-1]['correct']}"
                      + (f" ERROR {error[:90]}" if error else ""))
                if CONFIG.pick("vlm") == "real":
                    await asyncio.sleep(pace)  # free-tier rate limits

    RES.mkdir(exist_ok=True)
    (RES / "ablation_vision.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    est = " (estimated, mock)" if rows[0]["tokens_estimated"] else ""
    md = ["# Phase 2 ablation: frame selection policy\n",
          f"18 frames over 9 s (3 cards). VLM backend: {CONFIG.pick('vlm')}"
          + (f" ({CONFIG.vlm_provider})" if CONFIG.pick("vlm") == "real" else "") + ".\n",
          f"| Policy | Images sent | Image KB | Prompt tokens{est} | First token ms (median) | Accuracy: now | Accuracy: history |",
          "|---|---|---|---|---|---|---|"]
    errors = []
    for policy in POLICIES:
        rs = [r for r in rows if r["policy"] == policy]
        ok = [r for r in rs if not r["error"]]
        if not ok:
            errors.append(f"- **{policy}**: every request failed: `{rs[0]['error']}`")
            md.append(f"| {policy} | {rs[0]['images_sent']} | {rs[0]['image_kb']} | rejected | - | - | - |")
            continue
        acc = {q: f"{sum(r['correct'] for r in rs if r['question'] == q)}/{sum(1 for r in rs if r['question'] == q)}"
               for q, _, _ in QUESTIONS}
        if CONFIG.pick("vlm") == "mock":
            acc = {k: "n/a (mock)" for k in acc}
        md.append(f"| {policy} | {rs[0]['images_sent']} | {rs[0]['image_kb']} | {ok[0]['prompt_tokens']} | "
                  f"{st.median(r['first_token_ms'] for r in ok):.0f} | {acc['now']} | {acc['history']} |")
    if errors:
        md += ["", *errors]
    (RES / "ablation_vision.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--pace", type=float, default=4.0, help="seconds between requests (raise for free-tier limits)")
    a = ap.parse_args()
    asyncio.run(run(a.repeats, a.pace))


if __name__ == "__main__":
    main()
