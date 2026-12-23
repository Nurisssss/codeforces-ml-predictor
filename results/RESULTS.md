# Results

Train: 10712 problems, held-out test: 411 problems from recent contests (id ≥ 1936, split by contest). CV: 5 folds of the recent training contests, older contests always in training. Every model is trained with recency weights (half-life 300 contest ids).
MAE and RMSE are in rating points; `within_200` is the share of predictions, rounded to 100, that are at most 200 points off. `inputs` lists what a model needs besides the statement.

| model | inputs | cv_mae | test_mae | test_rmse | test_within_200 |
|---|---|---|---|---|---|
| meta_gbm+letter+division | letter, division | 170 ± 13 | 166 | 247 | 77% |
| stacked_gbm+letter+division | letter, division | 170 ± 10 | 178 | 254 | 74% |
| letter+division+date | letter, division | 172 ± 13 | 176 | 266 | 77% |
| text_svd_meta_gbm+letter+division+tags | letter, division, tags | 173 ± 10 | 168 | 244 | 76% |
| letter+division+tags | letter, division, tags | 174 ± 13 | 174 | 253 | 78% |
| text_svd_meta_gbm+letter+division | letter, division | 175 ± 10 | 170 | 246 | 75% |
| letter+division | letter, division | 177 ± 13 | 173 | 258 | 78% |
| stacked_gbm+letter | letter | 287 ± 20 | 279 | 375 | 56% |
| text_svd_meta_gbm+letter | letter | 300 ± 20 | 272 | 372 | 58% |
| meta_gbm+letter | letter | 315 ± 28 | 306 | 410 | 51% |
| text_meta_ridge+letter | letter | 321 ± 26 | 320 | 411 | 47% |
| letter_only | letter | 378 ± 24 | 307 | 414 | 56% |
| stacked_gbm | - | 383 ± 18 | 391 | 517 | 43% |
| text_svd_meta_gbm | - | 400 ± 19 | 405 | 531 | 41% |
| text_meta_ridge | - | 422 ± 23 | 441 | 554 | 34% |
| meta_gbm | - | 423 ± 18 | 447 | 588 | 37% |
| tfidf_rf | - | 498 ± 9 | 483 | 602 | 30% |
| tfidf_ridge | - | 506 ± 18 | 502 | 609 | 26% |
| median_baseline | - | 692 ± 12 | 690 | 807 | 18% |
