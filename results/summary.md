# Benchmark summary

Files: bench-20261213-142125.jsonl, bench-20261213-142838.jsonl  
Backends: {'asr': 'real', 'vlm': 'real', 'tts': 'real'}  
Turns: 42 (31 completed, 11 interrupted)

## Latency by stage (ms after the end-of-turn decision)

| Stage | p50 | p95 | mean ± SD | max | n |
|---|---|---|---|---|---|
| ASR final transcript | 0.3 | 0.5 | 0.4 ± 0.1 | 0.6 | 42 |
| Frames selected + encoded | -57.6 | -15.8 | -57.8 ± 22.0 | -6.3 | 42 |
| VLM first token | -40.9 | 2.8 | -40.9 ± 22.1 | 10.2 | 42 |
| First sentence ready | -23 | 18 | -23 ± 22 | 37 | 42 |
| TTS first audio byte | 14 | 62 | 18 ± 25 | 92 | 42 |
| TTFAB (server sends audio) | 14 | 62 | 20 ± 23 | 92 | 42 |
| TTFAB (client receives audio) | 15 | 63 | 22 ± 22 | 92 | 42 |

TTFAB under 500 ms in **42/42** turns (100%).

Stage times start at the VAD end-of-turn decision, which fires 300 ms after the last speech sample (negative = done during the user's pause).

## User-perceived latency: last spoken sound → first answer audio

Measured by the client: from the last audible sample of the question clip (-40 dB) to the first answer audio arriving. Includes the end-of-turn silence.

| Measure | p50 | p95 | mean ± SD | max | n |
|---|---|---|---|---|---|
| Last word → first audio | 328 | 400 | 332 ± 36 | 428 | 31 |

Under 500 ms in **31/31** turns (100%).

## Visual-verbal accuracy

29/31 answers had the expected word in their first sentence (94%).

| Case | Correct | Example answer |
|---|---|---|
| colour_blue | 6/6 | Blue |
| colour_red | 5/5 | Red. |
| count_three | 5/5 | 3 |
| describe_green | 3/5 | Three circles. |
| word_apple | 5/5 | Apple. |
| word_river | 5/5 | River |

## Barge-in (interruption)

| Measure | p50 | p95 | mean ± SD | max | n |
|---|---|---|---|---|---|
| Server: detection → generation cancelled | 0.2 | 0.2 | 0.2 ± 0.0 | 0.3 | 11 |
| Detection → client playback flushed (ack) | 0.6 | 1.3 | 0.8 ± 0.3 | 1.4 | 9 |
| User speech onset → client told to stop | 79 | 102 | 73 ± 20 | 110 | 11 |

## Visual buffering

Policy `filtered`: on average 1.0 images (7 KB) sent per turn; 11 of 114 frames kept as keyframes (10%), filter cost 2.78 ms per frame.

Median VLM prompt tokens per turn: 185.
