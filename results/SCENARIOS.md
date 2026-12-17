# Served models

One specialist per combination of known inputs, chosen by cross-validation (grouped by contest) among a statement model, a metadata-only model and blends of the two. Test = the held-out contests.

| Known besides the statement | Served model | CV MAE | Test MAE | Within ±200 | 80% range coverage (test) |
|---|---|---:|---:|---:|---:|
| nothing | statement | 397 | 431 | 43% | 81% |
| letter | statement | 305 | 307 | 53% | 85% |
| division | statement | 374 | 419 | 43% | 83% |
| tags | statement | 382 | 427 | 42% | 83% |
| letter + division | blend 30% statement | 169 | 187 | 74% | 87% |
| letter + tags | blend 70% statement | 297 | 288 | 58% | 88% |
| division + tags | blend 70% statement | 356 | 387 | 41% | 87% |
| letter + division + tags | blend 30% statement | 172 | 182 | 74% | 87% |
