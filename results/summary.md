# Benchmark summary

Files: bench-20261213-211917.jsonl, bench-20261213-212629.jsonl  
Backends: {'asr': 'real', 'vlm': 'real', 'tts': 'real'}  
Camera: still scenes with sensor noise  
Turns: 42 (33 completed, 9 interrupted)

## Latency by stage (ms after the end-of-turn decision)

| Stage | p50 | p95 | mean ± SD | max | n |
|---|---|---|---|---|---|
| ASR final transcript | 0 | 1 | 1 ± 5 | 33 | 42 |
| Frames selected + encoded | -49 | -3 | -52 ± 29 | 34 | 42 |
| VLM first token | -33 | 14 | -35 ± 29 | 51 | 42 |
| First sentence ready | -19 | 34 | -18 ± 27 | 64 | 42 |
| TTS first audio byte | 20 | 70 | 22 ± 30 | 102 | 42 |
| TTFAB (server sends audio) | 20 | 71 | 25 ± 26 | 102 | 42 |
| TTFAB (client receives audio) | 20 | 71 | 26 ± 26 | 102 | 42 |

TTFAB under 500 ms in **42/42** turns (100%).

Stage times start at the VAD end-of-turn decision, which fires 300 ms after the last speech sample (negative = done during the user's pause).

## User-perceived latency: last spoken sound → first answer audio

Measured by the client: from the last audible sample of the question clip (-40 dB) to the first answer audio arriving. Includes the end-of-turn silence.

| Measure | p50 | p95 | mean ± SD | max | n |
|---|---|---|---|---|---|
| Last word → first audio | 329 | 382 | 329 ± 32 | 408 | 33 |

Under 500 ms in **33/33** turns (100%).

## Visual-verbal accuracy

30/33 answers had the expected word in their first sentence (91%).

| Case | Correct | Example answer |
|---|---|---|
| colour_blue | 5/5 | Blue |
| colour_red | 5/5 | Red. |
| count_three | 7/7 | 3 |
| describe_green | 3/6 | Cloud. |
| word_apple | 5/5 | Apple. |
| word_river | 5/5 | River |

## Barge-in (interruption)

| Measure | p50 | p95 | mean ± SD | max | n |
|---|---|---|---|---|---|
| Server: detection → generation cancelled | 0.4 | 0.5 | 0.3 ± 0.2 | 0.5 | 9 |
| Detection → client playback flushed (ack) | 1.3 | 1.8 | 1.2 ± 0.6 | 1.8 | 9 |
| User speech onset → client told to stop | 80 | 115 | 85 ± 21 | 127 | 9 |

## Visual buffering

Policy `filtered`: on average 1.0 images (8 KB) sent per turn; 9 of 119 frames kept as keyframes (8%), filter cost 3.43 ms per frame.

Median VLM prompt tokens per turn: 184.
