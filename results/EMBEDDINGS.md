# Do pretrained text embeddings help?

Produced by `scripts/embedding_experiment.py`. Same contest split and 5-fold grouped cross-validation as `cfpredict.train`; MAE in rating points.

## Text alone (linear model, CV MAE)

| text representation | CV MAE |
|---|---|
| TF-IDF (current words) | 542 |
| all-MiniLM-L6-v2 | 560 |
| bge-small-en-v1.5 | 571 |
| bge-base-en-v1.5 | 569 |

## Added to the current statement model

The embedding becomes one extra feature (an out-of-fold ridge guess of the rating) next to the TF-IDF topics and the hand-made features.

| inputs | model | CV MAE | test MAE |
|---|---|---|---|
| statement | current | 398 | 434 |
| letter | current | 302 | 299 |
| letter + round | current | 180 | 185 |
| statement | + all-MiniLM-L6-v2 | 402 | 425 |
| letter | + all-MiniLM-L6-v2 | 301 | 303 |
| letter + round | + all-MiniLM-L6-v2 | 180 | 187 |
| statement | + bge-small-en-v1.5 | 398 | 437 |
| letter | + bge-small-en-v1.5 | 301 | 304 |
| letter + round | + bge-small-en-v1.5 | 181 | 185 |
| statement | + bge-base-en-v1.5 | 400 | 432 |
| letter | + bge-base-en-v1.5 | 302 | 303 |
| letter + round | + bge-base-en-v1.5 | 182 | 183 |
