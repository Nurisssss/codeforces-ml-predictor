# Served models

One specialist per combination of known inputs, chosen by cross-validation (grouped by contest) among a statement model, a metadata-only model and blends of the two. Test = the held-out contests.

| Known besides the statement | Served model | CV MAE | Test MAE | Within ±200 | 80% range coverage (test) |
|---|---|---:|---:|---:|---:|
| nothing | statement | 398 | 434 | 43% | 81% |
| letter | statement | 302 | 298 | 55% | 87% |
| division | statement | 379 | 416 | 40% | 85% |
| tags | statement | 384 | 420 | 42% | 83% |
| letter + division | blend 30% statement | 168 | 186 | 74% | 87% |
| letter + tags | blend 70% statement | 296 | 284 | 56% | 90% |
| division + tags | statement | 356 | 404 | 42% | 83% |
| letter + division + tags | blend 30% statement | 172 | 182 | 73% | 88% |
