# Codeforces Difficulty Predictor

[![CI](https://github.com/Nurisssss/codeforces-ml-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Nurisssss/codeforces-ml-predictor/actions/workflows/ci.yml)

Predicts the **Codeforces rating** (800–3500) of a problem from its statement, and serves
the model through a **REST API** (FastAPI, Docker).

The best model is off by **~300 rating points** on average on contests it has never seen.
That is **57% lower error** than always guessing the median, and more than half of its
predictions are within ±200.

## Results

1,959 rated problems from 282 recent contests. The test set is **57 whole contests** held out
(403 problems). Model selection uses 5-fold cross-validation **grouped by contest** on the
remaining data.

| Model | Uses problem letter | CV MAE | Test MAE | Within ±200 |
|---|:-:|---:|---:|---:|
| **Text topics + features, gradient boosting** | yes | **302 ± 24** | **299** | **55%** |
| Features only, gradient boosting | yes | 317 ± 16 | 320 | 53% |
| TF-IDF + features, ridge | yes | 325 ± 23 | 330 | 50% |
| Problem letter only | yes | 362 ± 39 | 346 | 49% |
| **Text topics + features, gradient boosting** | no | **398 ± 9** | **434** | 43% |
| Features only, gradient boosting | no | 428 ± 13 | 456 | 40% |
| TF-IDF + features, ridge | no | 433 ± 12 | 455 | 31% |
| TF-IDF + random forest (first version of this repo) | no | 504 ± 10 | 483 | 32% |
| TF-IDF + ridge | no | 542 ± 10 | 554 | 24% |
| Always predict the median | no | 689 ± 17 | 705 | 18% |

MAE = mean absolute error in rating points. Full numbers: [`results/RESULTS.md`](results/RESULTS.md).

### What I learned

1. **A random split overstated accuracy.** The first version scored MAE 419 with a random
   row split. Easy/Hard versions of one problem (E1/E2) share almost the whole statement,
   so one copy often landed in train and the other in test. Splitting **by contest** gives
   the same model **483**. All numbers above use the contest split.
2. **The problem letter is the strongest single signal.** "Problem D" alone (MAE 346)
   beats every text-only model, so the letter is used when it is known. Without it, the
   API falls back to a text-only model.
3. **Domain features beat raw words.** Features a competitive programmer reads first
   (largest constraint such as `2·10^5` → 5.3, time and memory limits, "modulo 998244353",
   interactive or not, statement length, number of formulas) did better than TF-IDF alone
   (456 vs 554). Combining them with 100 latent topics of the text did best.
4. **Small corpora need simple text models.** Word2Vec trained on 2k statements gave
   MAE 550. TF-IDF, compressed with SVD, works better at this size.

## Quick start

```bash
pip install -r requirements.txt
python -m cfpredict.train          # runs all experiments (~5 min), saves artifacts/model.joblib
uvicorn app.main:app --reload      # API docs at http://localhost:8000/docs
```

Or with Docker. The image trains the served models at build time:

```bash
docker build -t cf-predictor .
docker run -p 8000:8000 cf-predictor
```

### API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness, and whether a model is loaded |
| `GET` | `/model` | Model names, training date, CV and test error |
| `POST` | `/predict` | Rate one statement |
| `POST` | `/predict/batch` | Rate up to 50 statements |

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"statement": "You are given an array of n integers ... Input ... Output ...", "index": "C"}'
```
```json
{"rating": 1500, "raw": 1536.9, "model": "text_svd_meta_gbm+letter",
 "used_letter": true, "expected_error": 298.5}
```

- `index` is optional. If you paste the full page text, the letter is read from the header.
- Input is validated: the statement must be 50–50,000 characters and the letter must look
  like `A`, `C` or `E2`. Invalid input returns `422`.
- If no model is trained, `/health` still answers and `/predict` returns `503`.
- Every response carries an `X-Process-Time-Ms` header.

### Command line

```bash
python -m cfpredict.predict statement.txt --index D
python -m cfpredict.data           # dataset summary
```

### Collecting fresh data

```bash
python scripts/scrape.py --limit 3000 --out problems.csv
```

The scraper uses the official Codeforces API for metadata and tags, and the problem pages
for statements. It retries with backoff, waits 1.5 s between requests and saves its progress,
so an interrupted run resumes where it stopped.

## Project structure

```
cfpredict/
  text.py       parse a raw statement: header, limits, legend / input / output / examples / note
  data.py       load and clean the CSV, split by contest
  features.py   statement → model input; hand-made features (constraints, limits, modulo, ...)
  models.py     all compared models as sklearn pipelines
  train.py      cross-validation, held-out evaluation, results table, saving the best models
  predict.py    Predictor: loads the bundle, picks the letter or text-only model
app/main.py     FastAPI service
scripts/        scraper
tests/          pytest: parsing, features, splitting, predictor, API
results/        experiment results (regenerated by cfpredict.train)
```

## Development

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check .
pytest
```

CI (GitHub Actions) runs the linter and tests, then builds the Docker image and checks
`/health` in it.

## Limitations

- The data covers 282 recent contests. Ratings of very hard problems (3000+) are rare, so
  they are predicted worst.
- The letter means different things in Div. 1 and Div. 2 rounds, and the dataset does not
  record the division yet. That is the next feature to add.
- Codeforces ratings come from how many contestants solved a problem. The statement alone
  cannot capture everything, so ±300 is close to what text can explain.

## History

| Date | Change | MAE |
|---|---|---|
| 2026-09-14 | TF-IDF + random forest, random split | 419 |
| 2026-09-15 | + word count feature | 420 |
| 2026-09-16 | Word2Vec embeddings instead of TF-IDF | 550 |
| 2026-12 | Contest split (honest evaluation): same TF-IDF + RF | 483 |
| 2026-12 | Statement parser, domain features, gradient boosting, text only | 434 |
| 2026-12 | + problem letter | **299** |
