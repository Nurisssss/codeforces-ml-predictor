# Results

Train: 1556 problems, held-out test: 403 problems (split by contest). CV: 5-fold GroupKFold by contest on the train set.
MAE and RMSE are in rating points; `within_200` is the share of predictions, rounded to 100, that are at most 200 points off.

| model | uses_letter | cv_mae | test_mae | test_rmse | test_within_200 |
|---|---|---|---|---|---|
| text_svd_meta_gbm+letter | yes | 302 ± 24 | 299 | 407 | 55% |
| meta_gbm+letter | yes | 317 ± 16 | 320 | 452 | 53% |
| text_meta_ridge+letter | yes | 325 ± 23 | 330 | 443 | 50% |
| letter_only | yes | 362 ± 39 | 346 | 469 | 49% |
| text_svd_meta_gbm | no | 398 ± 9 | 434 | 580 | 43% |
| meta_gbm | no | 428 ± 13 | 456 | 606 | 40% |
| text_meta_ridge | no | 433 ± 12 | 455 | 569 | 31% |
| tfidf_rf | no | 504 ± 10 | 483 | 599 | 32% |
| tfidf_ridge | no | 542 ± 10 | 554 | 667 | 24% |
| median_baseline | no | 689 ± 17 | 705 | 825 | 18% |
