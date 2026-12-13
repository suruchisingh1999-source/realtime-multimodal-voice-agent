# Phase 2 ablation: frame selection policy

18 frames over 9 s (3 cards). VLM backend: real (groq).

| Policy | Images sent | Image KB | Prompt tokens | First token ms (median) | Accuracy: now | Accuracy: history |
|---|---|---|---|---|---|---|
| all | 18 | 135.0 | rejected | - | - | - |
| recent3 | 3 | 23.7 | 5496 | 967 | 2/2 | 0/2 |
| filtered | 3 | 22.5 | 5496 | 1017 | 2/2 | 2/2 |
| latest | 1 | 7.9 | 1908 | 449 | 2/2 | 0/2 |

- **all**: every request failed: `BadRequestError: Error code: 400 - {'error': {'message': 'Too many images provided.  This model supports up to 3 images', 'type': 'invalid_request_error'}}`
