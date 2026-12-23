# Served models

One specialist per combination of known inputs, chosen by cross-validation on recent contests among a statement model, a metadata-only model and blends of the two. Test = the held-out recent contests.

| Known besides the statement | Served model | CV MAE | Test MAE | Within ±200 | 80% range coverage (test) |
|---|---|---:|---:|---:|---:|
| nothing | statement | 383 | 391 | 43% | 86% |
| letter | statement | 287 | 279 | 56% | 87% |
| division | statement | 360 | 365 | 46% | 86% |
| tags | statement | 361 | 366 | 46% | 85% |
| letter + division | blend 50% statement | 166 | 172 | 78% | 90% |
| letter + tags | statement | 278 | 262 | 60% | 85% |
| division + tags | statement | 342 | 349 | 46% | 85% |
| letter + division + tags | blend 50% statement | 165 | 172 | 77% | 90% |
