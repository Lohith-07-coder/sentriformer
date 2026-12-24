# Gradient conflict frequency

Negative cosines out of 24 matched draws. The shared block includes token embeddings and final normalization.

| Tasks | All | Embedding | Layer 1 | Layer 2 | Layer 3 | Layer 4 | Mean cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| routing-csat | 9 | 11 | 9 | 8 | 14 | 11 | 0.00514 |
| routing-sentiment | 7 | 11 | 8 | 10 | 8 | 7 | 0.01654 |
| routing-reply | 14 | 16 | 13 | 14 | 10 | 13 | -0.00221 |
| csat-sentiment | 9 | 9 | 9 | 11 | 9 | 9 | 0.00325 |
| csat-reply | 12 | 15 | 12 | 14 | 9 | 11 | -0.00173 |
| sentiment-reply | 6 | 6 | 12 | 7 | 8 | 3 | 0.00351 |
