"""Phase 1: VAD precision against ground truth, at several noise levels.

Ground truth comes from the clean clip (first/last 10 ms window above an energy
threshold). Each clip is placed after 0.6 s of silence, noise is added at the
given SNR, and the streaming VAD's start/end estimates are compared with the truth.
Also reports false starts on 10 s of pure noise.

    python -m bench.vad_eval
"""

from __future__ import annotations

import json
import statistics as st
import wave
from pathlib import Path

import numpy as np

from server.config import CONFIG
from server.vad import VAD, load_model

HERE = Path(__file__).parent
RES = HERE.parent / "results"
LEAD_MS = 600


def clip(name: str) -> np.ndarray:
    with wave.open(str(HERE / "clips" / f"{name}.wav")) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def truth(x: np.ndarray) -> tuple[float, float]:
    loud = [i for i in range(0, len(x) - 160, 160) if np.sqrt(np.mean(x[i:i + 160] ** 2)) > 0.02]
    return loud[0] / 16, (loud[-1] + 160) / 16


def run_vad(x: np.ndarray, vad: VAD):
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    ev = []
    for i in range(0, len(pcm), 640):
        ev += vad.push(pcm[i:i + 640])
    return ev


def with_noise(x: np.ndarray, snr_db: float | None, seed: int) -> np.ndarray:
    if snr_db is None:
        return x
    sig = np.sqrt(np.mean(x[np.abs(x) > 0.01] ** 2))
    noise = np.random.default_rng(seed).normal(0, sig / (10 ** (snr_db / 20)), len(x)).astype(np.float32)
    return x + noise


def main() -> None:
    model = load_model(CONFIG.vad_model_path)
    names = ["q_colour", "q_word", "q_count", "q_describe", "interrupt"]
    rows = []
    for snr in (None, 20, 10, 5):
        for n in names:
            x = clip(n)
            t_start, t_end = truth(x)
            sig = np.concatenate([np.zeros(16 * LEAD_MS, np.float32), x, np.zeros(16000, np.float32)])
            vad = VAD(model, CONFIG.vad_threshold, CONFIG.vad_silence_ms, CONFIG.vad_min_speech_ms)
            vad.reset()
            ev = run_vad(with_noise(sig, snr, names.index(n)), vad)
            starts = [e for e in ev if e.kind == "start"]
            ends = [e for e in ev if e.kind == "end"]
            ok = len(starts) == 1 and len(ends) == 1
            rows.append({
                "snr_db": "clean" if snr is None else snr, "clip": n, "segments": len(starts), "ok": ok,
                "start_err_ms": round(starts[0].speech_sample / 16 - LEAD_MS - t_start, 1) if starts else None,
                "end_err_ms": round(ends[-1].speech_sample / 16 - LEAD_MS - t_end, 1) if ends else None,
                "detect_delay_ms": round(starts[0].sample / 16 - LEAD_MS - t_start, 1) if starts else None,
            })
    # false starts on noise only
    fp = {}
    for snr_noise in (0.003, 0.01, 0.03):
        vad = VAD(model, CONFIG.vad_threshold, CONFIG.vad_silence_ms, CONFIG.vad_min_speech_ms)
        noise = np.random.default_rng(1).normal(0, snr_noise, 160000).astype(np.float32)
        fp[snr_noise] = sum(1 for e in run_vad(noise, vad) if e.kind == "start")

    RES.mkdir(exist_ok=True)
    (RES / "vad_eval.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    md = ["# Phase 1: VAD precision\n",
          f"Silero VAD, threshold {CONFIG.vad_threshold}, end-of-turn silence {CONFIG.vad_silence_ms} ms, "
          f"min speech {CONFIG.vad_min_speech_ms} ms. Errors are VAD estimate minus ground truth.\n",
          "| Noise | Clips with exactly one segment | Start error ms (median, max abs) | End error ms (median, max abs) | Detection delay ms (median) |",
          "|---|---|---|---|---|"]
    for snr in ("clean", 20, 10, 5):
        rs = [r for r in rows if r["snr_db"] == snr]
        s = [r["start_err_ms"] for r in rs if r["start_err_ms"] is not None]
        e = [r["end_err_ms"] for r in rs if r["end_err_ms"] is not None]
        d = [r["detect_delay_ms"] for r in rs if r["detect_delay_ms"] is not None]
        label = "clean" if snr == "clean" else f"white noise, {snr} dB SNR"
        md.append(f"| {label} | {sum(r['ok'] for r in rs)}/{len(rs)} | "
                  f"{st.median(s):.0f}, {max(map(abs, s)):.0f} | {st.median(e):.0f}, {max(map(abs, e)):.0f} | "
                  f"{st.median(d):.0f} |")
    md.append("\nFalse speech starts on 10 s of noise only: " +
              ", ".join(f"σ={k}: {v}" for k, v in fp.items()) + ".\n")
    (RES / "vad_eval.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
