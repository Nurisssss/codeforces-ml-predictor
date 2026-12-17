# Results

Train: 1556 problems, held-out test: 403 problems (split by contest). CV: 5-fold GroupKFold by contest on the train set.
MAE and RMSE are in rating points; `within_200` is the share of predictions, rounded to 100, that are at most 200 points off. `inputs` lists what a model needs besides the statement.

| model | inputs | cv_mae | test_mae | test_rmse | test_within_200 |
|---|---|---|---|---|---|
| blend+letter+division | letter, division | 168 ± 6 | 186 | 277 | 74% |
| letter+division | letter, division | 169 ± 6 | 193 | 288 | 72% |
| letter+division+tags | letter, division, tags | 174 ± 7 | 189 | 286 | 72% |
| meta_gbm+letter+division | letter, division | 175 ± 11 | 191 | 289 | 71% |
| text_svd_meta_gbm+letter+division+tags | letter, division, tags | 180 ± 8 | 181 | 268 | 74% |
| text_svd_meta_gbm+letter+division | letter, division | 180 ± 9 | 185 | 271 | 73% |
| text_svd_meta_gbm+letter | letter | 302 ± 24 | 299 | 407 | 55% |
| meta_gbm+letter | letter | 317 ± 16 | 320 | 452 | 53% |
| text_meta_ridge+letter | letter | 325 ± 23 | 330 | 443 | 50% |
| letter_only | letter | 362 ± 39 | 346 | 469 | 49% |
| text_svd_meta_gbm | - | 398 ± 9 | 434 | 580 | 43% |
| meta_gbm | - | 428 ± 13 | 456 | 606 | 40% |
| text_meta_ridge | - | 433 ± 12 | 455 | 569 | 31% |
| tfidf_rf | - | 504 ± 10 | 483 | 599 | 32% |
| tfidf_ridge | - | 542 ± 10 | 554 | 667 | 24% |
| median_baseline | - | 689 ± 17 | 705 | 825 | 18% |
