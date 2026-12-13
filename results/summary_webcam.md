# Benchmark summary

Files: bench-20261213-211204.jsonl  
Backends: {'asr': 'real', 'vlm': 'real', 'tts': 'real'}  
Camera: simulated live webcam (bench/webcam_sim.py)  
Turns: 30 (30 completed, 0 interrupted)

## Latency by stage (ms after the end-of-turn decision)

| Stage | p50 | p95 | mean ± SD | max | n |
|---|---|---|---|---|---|
| ASR final transcript | 0.3 | 0.6 | 0.4 ± 0.2 | 1.1 | 30 |
| Frames selected + encoded | -65.7 | -24.7 | -60.6 ± 22.5 | -9.4 | 30 |
| VLM first token | -47.5 | -7.8 | -43.5 ± 22.6 | 7.7 | 30 |
| First sentence ready | -27 | 6 | -25 ± 22 | 22 | 30 |
| TTS first audio byte | 10 | 46 | 14 ± 22 | 60 | 30 |
| TTFAB (server sends audio) | 10 | 46 | 17 ± 18 | 61 | 30 |
| TTFAB (client receives audio) | 11 | 46 | 18 ± 18 | 61 | 30 |

TTFAB under 500 ms in **30/30** turns (100%).

Stage times start at the VAD end-of-turn decision, which fires 300 ms after the last speech sample (negative = done during the user's pause).

## User-perceived latency: last spoken sound → first answer audio

Measured by the client: from the last audible sample of the question clip (-40 dB) to the first answer audio arriving. Includes the end-of-turn silence.

| Measure | p50 | p95 | mean ± SD | max | n |
|---|---|---|---|---|---|
| Last word → first audio | 325 | 358 | 321 ± 26 | 366 | 30 |

Under 500 ms in **30/30** turns (100%).

## Visual-verbal accuracy

25/30 answers had the expected word in their first sentence (83%).

| Case | Correct | Example answer |
|---|---|---|
| colour_blue | 5/5 | Blue |
| colour_red | 5/5 | Red. |
| count_three | 5/5 | 3. |
| describe_green | 0/5 | Cloud. |
| word_apple | 5/5 | Apple. |
| word_river | 5/5 | River. |

## Visual buffering

Policy `filtered`: on average 1.0 images (9 KB) sent per turn; 1 of 153 frames kept as keyframes (1%), filter cost 4.27 ms per frame.

Median VLM prompt tokens per turn: 184.
