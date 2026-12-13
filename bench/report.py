"""Turns benchmark JSONL files into results/summary.md and charts.

    python -m bench.report                      # newest bench file
    python -m bench.report results/bench-*.jsonl
    python -m bench.report --out summary_webcam.md results/bench-<webcam run>.jsonl   # no charts
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

STAGES = [("asr_final", "ASR final transcript"), ("frames_selected", "Frames selected + encoded"),
          ("llm_first_token", "VLM first token"), ("first_sentence", "First sentence ready"),
          ("tts_first_byte", "TTS first audio byte"), ("ttfab_server", "TTFAB (server sends audio)")]


def pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarise(xs: list[float]) -> str:
    if not xs:
        return "| – | – | – | – | 0 |"
    sd = st.stdev(xs) if len(xs) > 1 else 0.0
    f = (lambda v: f"{v:.1f}") if max(xs) < 20 else (lambda v: f"{v:.0f}")
    return f"| {f(pct(xs, .5))} | {f(pct(xs, .95))} | {f(st.mean(xs))} ± {f(sd)} | {f(max(xs))} | {len(xs)} |"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # the summary has arrows; Windows consoles default to cp1252
    args = sys.argv[1:]
    out_name = "summary.md"
    if args[:1] == ["--out"]:
        out_name, args = args[1], args[2:]
    files = [Path(p) for p in args] or sorted(RES.glob("bench-*.jsonl"))[-1:]
    rows = [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit("no benchmark rows found")
    backend = rows[0]["server"]["backend"]
    normal = [r for r in rows if not r["server"].get("cancelled")]

    out = [f"# Benchmark summary\n", f"Files: {', '.join(f.name for f in files)}  ",
           f"Backends: {backend}  ",
           f"Camera: {'simulated live webcam (bench/webcam_sim.py)' if rows[0].get('webcam') else 'still scenes with sensor noise'}  ", f"Turns: {len(rows)} ({len(normal)} completed, "
           f"{len(rows) - len(normal)} interrupted)\n",
           "## Latency by stage (ms after the end-of-turn decision)\n",
           "| Stage | p50 | p95 | mean ± SD | max | n |", "|---|---|---|---|---|---|"]
    med = {}
    for key, label in STAGES:
        xs = [r["server"]["stages_ms"][key] for r in rows if key in r["server"]["stages_ms"]]
        med[key] = pct(xs, .5) if xs else 0
        out.append(f"| {label} " + summarise(xs))
    cl = [r["client_first_audio_ms"] for r in rows if r.get("client_first_audio_ms") is not None]
    out.append("| TTFAB (client receives audio) " + summarise(cl))
    tt = [r["server"]["stages_ms"]["ttfab_server"] for r in rows if "ttfab_server" in r["server"]["stages_ms"]]
    if tt:
        under = sum(1 for x in tt if x < 500)
        out.append(f"\nTTFAB under 500 ms in **{under}/{len(tt)}** turns ({100 * under / len(tt):.0f}%).")
    vad = rows[0]["server"].get("vad_silence_ms")
    out.append(f"\nStage times start at the VAD end-of-turn decision, which fires {vad} ms after the last speech "
               f"sample (negative = done during the user's pause).\n")
    lw = [r["last_word_to_audio_ms"] for r in normal if r.get("last_word_to_audio_ms") is not None]
    if lw:
        under = sum(1 for x in lw if x < 500)
        out += ["## User-perceived latency: last spoken sound → first answer audio\n",
                "Measured by the client: from the last audible sample of the question clip (-40 dB) to the "
                "first answer audio arriving. Includes the end-of-turn silence.\n",
                "| Measure | p50 | p95 | mean ± SD | max | n |", "|---|---|---|---|---|---|",
                "| Last word → first audio " + summarise(lw),
                f"\nUnder 500 ms in **{under}/{len(lw)}** turns ({100 * under / len(lw):.0f}%).\n"]

    acc = [r["correct"] for r in normal]
    if acc and backend.get("vlm") != "mock":
        out.append(f"## Visual-verbal accuracy\n\n{sum(acc)}/{len(acc)} answers had the expected word in their first sentence "
                   f"({100 * sum(acc) / len(acc):.0f}%).\n")
        out.append("| Case | Correct | Example answer |\n|---|---|---|")
        for cid in sorted({r["case"] for r in normal}):
            rs = [r for r in normal if r["case"] == cid]
            out.append(f"| {cid} | {sum(r['correct'] for r in rs)}/{len(rs)} | "
                       f"{(rs[0]['server'].get('response') or '').replace('|', '/')[:90]} |")
        out.append("")

    barge = [r["server"].get("barge_in", {}) for r in rows if r["server"].get("cancelled")]
    if barge:
        out += ["## Barge-in (interruption)\n", "| Measure | p50 | p95 | mean ± SD | max | n |", "|---|---|---|---|---|---|"]
        out.append("| Server: detection → generation cancelled " + summarise([b["server_cancel_ms"] for b in barge if b.get("server_cancel_ms") is not None]))
        out.append("| Detection → client playback flushed (ack) " + summarise([b["flush_ack_ms"] for b in barge if b.get("flush_ack_ms") is not None]))
        on = [r["speech_onset_to_cancel_received_ms"] for r in rows if r.get("speech_onset_to_cancel_received_ms") is not None]
        out.append("| User speech onset → client told to stop " + summarise(on))
        out.append("")

    vis = [r["server"].get("vision") for r in normal if r["server"].get("vision")]
    if vis:
        out.append("## Visual buffering\n")
        out.append(f"Policy `{vis[0]['policy']}`: on average {st.mean(v['images_sent'] for v in vis):.1f} images "
                   f"({st.mean(v['image_bytes'] for v in vis) / 1024:.0f} KB) sent per turn; "
                   f"{vis[-1]['frames_kept']} of {vis[-1]['frames_received']} frames kept as keyframes "
                   f"({100 * vis[-1]['keep_ratio']:.0f}%), filter cost {vis[-1]['avg_filter_ms']} ms per frame.\n")
        pt = [r["server"]["usage"]["prompt_tokens"] for r in normal if r["server"].get("usage", {}).get("prompt_tokens")]
        if pt:
            est = " (estimated: mock model)" if normal[0]["server"]["usage"].get("estimated") else ""
            out.append(f"Median VLM prompt tokens per turn: {pct(pt, .5):.0f}{est}.\n")

    (RES / out_name).write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    if out_name != "summary.md":
        return  # the charts belong to the main summary
    both = [(r["last_word_to_audio_ms"], r["client_first_audio_ms"]) for r in normal
            if r.get("last_word_to_audio_ms") is not None and r.get("client_first_audio_ms") is not None]
    eot = pct([a - c for a, c in both], .5) if both else None   # end of turn, after the last word
    try:
        chart(med, [r["server"]["stages_ms"]["ttfab_server"] for r in normal if "ttfab_server" in r["server"]["stages_ms"]],
              [a for a, _ in both], eot, vad or 300, rows[0]["server"].get("early_start_ms", 96))
    except Exception as e:  # charts are optional
        print("chart skipped:", e)


def chart(med: dict, tt: list[float], lw: list[float] | None = None, eot: float | None = None,
          vad_ms: int = 300, pause_ms: int = 96) -> None:
    """waterfall.png: the median turn on one timeline from the user's last spoken sound
    (when the client measured it), else from the end-of-turn decision.
    ttfab_runs.png: per-turn TTFAB, and last word -> audio when measured."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    off = eot or 0.0  # end of turn, in ms after the last spoken sound
    if eot:
        pause = off - vad_ms + pause_ms
        steps = [("Pause detected (≈)", 0, pause),
                 ("Transcribe (Whisper)", pause, med["frames_selected"] + off),
                 ("VLM first token", med["frames_selected"] + off, med["llm_first_token"] + off),
                 ("First piece ready", med["llm_first_token"] + off, med["first_sentence"] + off),
                 ("TTS first byte (Piper)", med["first_sentence"] + off, med["tts_first_byte"] + off),
                 ("Audio sent", med["tts_first_byte"] + off, med["ttfab_server"] + off)]
    else:
        keys = [k for k, _ in STAGES]
        names = ["ASR finalize", "Frame select", "VLM first token", "First sentence", "TTS first byte", "Send"]
        ends = [med[k] for k in keys]
        steps = list(zip(names, [0] + ends[:-1], ends))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, (name, a, b) in enumerate(steps):
        a = max(a, 0) if eot else a
        ax.barh(i, max(b - a, 1), left=a, color="#e07b39" if "VLM" in name else "#4f8cff", height=0.6)
        ax.text(max(a, b) + 5, i, f"{b - a:.0f} ms", va="center", fontsize=9)
    if eot:
        ax.axvspan(0, off, color="#999999", alpha=0.12, lw=0)
        ax.axvline(off, color="#555555", ls=":", lw=1)
        ax.text(off - 4, len(steps) - 0.45, f"end of turn\n({vad_ms} ms silence)", fontsize=8, color="#555555", ha="right")
    ax.axvline(500, color="#c0392b", ls="--", lw=1)
    ax.text(503, len(steps) - 0.6, "500 ms target", color="#c0392b", fontsize=9)
    ax.set_yticks(range(len(steps)), [n for n, _, _ in steps])
    ax.invert_yaxis()
    ax.set_xlim(left=min(0, min(a for _, a, _ in steps)) - 5, right=560)
    if eot:
        ax.set_xlabel("ms after the user's last spoken sound (medians)")
        ax.set_title(f"Where the time goes: first audio {med['ttfab_server'] + off:.0f} ms after the last word "
                     f"({med['ttfab_server']:.0f} ms after end of turn)", loc="left", fontsize=10)
    else:
        ax.set_xlabel("ms after the end-of-turn decision (median)")
        ax.set_title(f"Where the time goes: median TTFAB {med['ttfab_server']:.0f} ms", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "waterfall.png", dpi=150)

    if tt:
        fig, ax = plt.subplots(figsize=(8, 2.8))
        if lw:
            ax.plot(range(1, len(lw) + 1), lw, "o-", color="#e07b39", ms=4, label="last word → first audio")
        ax.plot(range(1, len(tt) + 1), tt, "o-", color="#4f8cff", ms=4, label="after end of turn (TTFAB)")
        ax.axhline(500, color="#c0392b", ls="--", lw=1)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("turn"); ax.set_ylabel("ms")
        ax.set_title("First audio per turn", loc="left", fontsize=11)
        ax.legend(fontsize=8, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.42), ncol=2)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(RES / "ttfab_runs.png", dpi=150)


if __name__ == "__main__":
    main()
