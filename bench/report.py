"""Turns benchmark JSONL files into results/summary.md and charts.

    python -m bench.report                      # newest bench file
    python -m bench.report results/bench-*.jsonl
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
    files = [Path(p) for p in sys.argv[1:]] or sorted(RES.glob("bench-*.jsonl"))[-1:]
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit("no benchmark rows found")
    backend = rows[0]["server"]["backend"]
    normal = [r for r in rows if not r["server"].get("cancelled")]

    out = [f"# Benchmark summary\n", f"Files: {', '.join(f.name for f in files)}  ",
           f"Backends: {backend}  ", f"Turns: {len(rows)} ({len(normal)} completed, "
           f"{len(rows) - len(normal)} interrupted)\n",
           "## Latency by stage (ms after end of user speech)\n",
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
    out.append(f"\nAll times start at the VAD end-of-turn decision, which fires {vad} ms after the last speech "
               f"sample. Measured from the last spoken sample, add {vad} ms.\n")

    acc = [r["correct"] for r in normal]
    if acc and backend.get("vlm") != "mock":
        out.append(f"## Visual-verbal accuracy\n\n{sum(acc)}/{len(acc)} answers contained the expected keyword "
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

    (RES / "summary.md").write_text("\n".join(out))
    print("\n".join(out))
    try:
        chart(med, tt)
    except Exception as e:  # charts are optional
        print("chart skipped:", e)


def chart(med: dict, tt: list[float]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["ASR finalize", "Frame select", "VLM first token", "First sentence", "TTS first byte", "Send"]
    keys = [k for k, _ in STAGES]
    starts = [0] + [med[k] for k in keys[:-1]]
    ends = [med[k] for k in keys]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, (a, b) in enumerate(zip(starts, ends)):
        ax.barh(i, max(b - a, 1), left=a, color="#4f8cff" if i != 2 else "#e07b39", height=0.6)
        ax.text(b + 5, i, f"{b - a:.0f} ms", va="center", fontsize=9)
    ax.axvline(500, color="#c0392b", ls="--", lw=1)
    ax.text(503, len(labels) - 0.6, "500 ms target", color="#c0392b", fontsize=9)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("ms after end of user speech (median)")
    ax.set_title(f"Where the time goes: median TTFAB {med['ttfab_server']:.0f} ms", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "waterfall.png", dpi=150)

    if tt:
        fig, ax = plt.subplots(figsize=(8, 2.6))
        ax.plot(range(1, len(tt) + 1), tt, "o-", color="#4f8cff", ms=4)
        ax.axhline(500, color="#c0392b", ls="--", lw=1)
        ax.set_xlabel("turn"); ax.set_ylabel("TTFAB (ms)")
        ax.set_title("TTFAB per turn", loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(RES / "ttfab_runs.png", dpi=150)


if __name__ == "__main__":
    main()
