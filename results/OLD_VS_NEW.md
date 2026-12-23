# Previous setup vs current, on every recent problem

MAE over all 2102 problems from contests with id ≥ 1936, each predicted by models that never saw its contest (5 folds by contest). Produced by `scripts/old_vs_new.py`.

- previous: trained on 2024+ contests only; statement topics + features
- current: trained on all 11k problems; text score + features + contest date, recency weights

| known besides the statement | previous | current | change |
|---|---:|---:|---:|
| nothing | 402 | 385 | -17 |
| letter | 295 | 284 | -10 |
| tags | 388 | 361 | -27 |
| letter + round | 169 | 168 | -1 |
