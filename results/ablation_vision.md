# Phase 2 ablation: frame selection policy

18 frames over 9 s (3 cards). VLM backend: real (local).

| Policy | Images sent | Image KB | Prompt tokens | First token ms (median) | Accuracy: now | Accuracy: history |
|---|---|---|---|---|---|---|
| all | 18 | 135.0 | 1329 | 991 | 3/3 | 3/3 |
| recent3 | 3 | 23.7 | 324 | 225 | 3/3 | 0/3 |
| filtered | 3 | 22.5 | 324 | 228 | 3/3 | 3/3 |
| latest | 1 | 7.9 | 190 | 148 | 3/3 | 0/3 |
