# Results

Train: 1556 problems, held-out test: 403 problems (split by contest). CV: 5-fold GroupKFold by contest on the train set.
MAE and RMSE are in rating points; `within_200` is the share of predictions, rounded to 100, that are at most 200 points off.

| model | uses_letter | cv_mae | test_mae | test_rmse | test_within_200 |
|---|---|---|---|---|---|
| text_svd_meta_gbm+letter | yes | 305 ± 27 | 307 | 420 | 53% |
| meta_gbm+letter | yes | 317 ± 16 | 320 | 452 | 53% |
| text_meta_ridge+letter | yes | 325 ± 23 | 330 | 442 | 50% |
| letter_only | yes | 362 ± 39 | 346 | 469 | 49% |
| text_svd_meta_gbm | no | 397 ± 10 | 431 | 577 | 43% |
| meta_gbm | no | 428 ± 13 | 456 | 606 | 40% |
| text_meta_ridge | no | 433 ± 12 | 455 | 568 | 31% |
| tfidf_rf | no | 504 ± 10 | 484 | 600 | 33% |
| tfidf_ridge | no | 542 ± 10 | 553 | 667 | 24% |
| median_baseline | no | 689 ± 17 | 705 | 825 | 18% |
