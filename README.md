# Codeforces Difficulty Predictor

[![CI](https://github.com/Nurisssss/codeforces-ml-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Nurisssss/codeforces-ml-predictor/actions/workflows/ci.yml)

Predicts the **Codeforces rating** (800–3500) of a problem from its statement, with an
honest range around it. It comes with a **website** and a **REST API** (FastAPI, Docker).

![The website: a problem typed into the form and its predicted rating](docs/screenshot.png)

Given the **round** (Div. 1 … Div. 4) and the **problem letter**, the model is off by
**~186 rating points** on average on contests it has never seen, and 74% of its predictions
are within ±200. That is **74% lower error** than always guessing the median. From the
statement alone, the error is 434.

## Results

1,959 rated problems from 282 recent contests. The test set is **57 whole contests** held out
(403 problems). Model selection uses 5-fold cross-validation **grouped by contest** on the
remaining data. "Inputs" lists what a model needs besides the statement.

| Model | Inputs | CV MAE | Test MAE | Within ±200 |
|---|---|---:|---:|---:|
| **Blend: round + letter (70%) and text model (30%)** | letter, division | **168 ± 6** | **186** | **74%** |
| Round + letter only, gradient boosting | letter, division | 169 ± 6 | 193 | 72% |
| Text topics + features + round + letter | letter, division | 180 ± 9 | 185 | 73% |
| Text topics + features + round + letter + tags | letter, division, tags | 180 ± 8 | 181 | 74% |
| **Text topics + features, gradient boosting** | letter | **302 ± 24** | **299** | 55% |
| Problem letter only | letter | 362 ± 39 | 346 | 49% |
| **Text topics + features, gradient boosting** | – | **398 ± 9** | **434** | 43% |
| TF-IDF + random forest (first version of this repo) | – | 504 ± 10 | 483 | 32% |
| TF-IDF + ridge | – | 542 ± 10 | 554 | 24% |
| Always predict the median | – | 689 ± 17 | 705 | 18% |

MAE = mean absolute error in rating points. All 16 models: [`results/RESULTS.md`](results/RESULTS.md).

### Any combination of inputs

A problem can come with any subset of {letter, round, tags}. A Codeforces round gives all
three; a problem you invented gives none. The service keeps **one specialist per
combination**, 8 in total. Each was chosen by cross-validation among:
- a statement model
- a metadata-only model
- blends of the two

For each request the predictor uses, among the specialists whose inputs it has, the one
with the lowest CV error, so knowing more never makes a prediction worse.

| Known besides the statement | CV MAE | Test MAE | 80% range coverage (test) |
|---|---:|---:|---:|
| nothing | 398 | 434 | 81% |
| round | 379 | 416 | 85% |
| tags | 384 | 420 | 83% |
| round + tags | 356 | 404 | 83% |
| letter | 302 | 298 | 87% |
| letter + tags | 296 | 284 | 90% |
| letter + round | **168** | **186** | 87% |
| letter + round + tags | 172 | 182 | 88% (served by letter + round, lower CV) |

Details: [`results/SCENARIOS.md`](results/SCENARIOS.md).

### What I learned

1. **A random split overstated accuracy.** The first version scored MAE 419 with a random
   row split. Easy/Hard versions of one problem (E1/E2) share almost the whole statement,
   so one copy often landed in train and the other in test. Splitting **by contest** gives
   the same model **483**. All numbers above use the contest split.
2. **The letter only means something together with the round.** Problem D averages
   **2689** in Div. 1, 1943 in Div. 2, 1300 in Div. 3 and **1100** in Div. 4. Adding the
   round to the letter cut the error from 346 to 193. Once both are known, the statement
   adds little: blending in a text model (30% weight) helps only slightly.
3. **Recent data beats more data.** The round + letter model can be trained on all 11k rated
   problems, since it needs no statements. Training on everything since 2014 gave MAE 215;
   only contests since 2024 gave 192. Older rounds had fewer problems and ratings drift,
   so old data adds noise. See [`results/MORE_DATA.md`](results/MORE_DATA.md).
4. **Tags help only when the letter is unknown.** Codeforces tags ("dp", "graphs") improved
   nothing once the round and letter were known (CV 172 vs 168). Without them, they help a
   little (398 → 384).
5. **One model for every case lost to specialists.** I first trained a single model with
   inputs randomly hidden, so it could handle any combination. With the letter and round
   known it scored 311, against 186 for the specialist. The trees spent their splits on
   text features, which help every row, and diluted the letter × round interaction.
   Explicit "input known" flags and more capacity did not fix it. Eight small specialists
   behind a router did.
6. **Domain features beat raw words.** Without round and letter, features a competitive
   programmer reads first did better than TF-IDF alone (456 vs 554):
   - the largest constraint (`2·10^5` → 5.3)
   - time and memory limits
   - "modulo 998244353"
   - interactive or not
   - statement length and number of formulas

   Adding 100 latent topics of the text did best (434).
7. **A pretrained text model did not help.** I embedded every statement with three
   pretrained sentence models (MiniLM, BGE-small, BGE-base) and added the result to the
   statement model. Cross-validation moved by at most ±4 points in every case (398 → 398
   with the statement only, 180 → 180 with round + letter). On its own, the embedding did
   worse than plain TF-IDF (CV 560 vs 542). These models capture what a problem is
   *about*, and two graph problems can be rated 1200 and 3000 with nearly the same words.
   Learning what makes a problem hard needs more rated statements than the 1,959 here.
   See [`results/EMBEDDINGS.md`](results/EMBEDDINGS.md).

## The website

Run the app (see below) and open **http://localhost:8000**. Fill in the problem field by field:
- the round (Div. 1 … Div. 4, Educational, ICPC-style) and the letter: optional, but
  together they are by far the strongest hint
- time and memory limits, and whether the problem is interactive
- the legend, input format, output format and notes
- **the solution** (optional): the algorithms your intended solution uses, as Codeforces
  tags (`dp`, `graphs`, `binary search`, ...). For a problem you invented yourself, with no
  round and no letter, this is the best hint you can give: it brings the average error
  from 434 to 420, and with a letter from 298 to 284

Constraints can be typed in any common form: `1 ≤ n ≤ 2·10^5`, `n <= 2e5` or
`$1 \le n \le 2 \cdot 10^5$`. They are normalized to the form of real Codeforces statements
before the model sees them.

The result shows:
- the predicted rating and its rank colour (Pupil, Expert, Master, ...)
- an **80% range**, drawn on the rank scale
- the signals the model extracted: largest bound, limits, modulo, multiple tests and more
- which inputs the chosen model used. When the round and the letter are known, the tags
  are skipped, because the model without them is more accurate there

**How the range is computed.** The model is cross-validated by contest, so every problem
gets a prediction from a model that never saw its contest. The spread of those errors,
measured separately for easy, medium and hard predictions, gives the range (split
conformal prediction). Checked on the 57 held-out contests, the 80% range contained the
true rating for **87%** of problems with the round + letter model, 87% with the letter
model and 81% with the text-only one.

## Quick start

```bash
pip install -r requirements.txt
python -m cfpredict.train          # all experiments + served models (~10 min)
python -m cfpredict.train --serve-only   # only the 8 served models (~3 min)
uvicorn app.main:app --reload      # API docs at http://localhost:8000/docs
```

Or with Docker. The image trains the served models at build time:

```bash
docker build -t cf-predictor .
docker run -p 8000:8000 cf-predictor
```

Then open http://localhost:8000 for the website, or http://localhost:8000/docs for the API.

### API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness, and whether a model is loaded |
| `GET` | `/model` | Model names, training date, CV and test error |
| `GET` | `/` | The website |
| `POST` | `/predict/form` | Rate a problem given field by field; returns the range and extracted signals |
| `POST` | `/predict` | Rate one statement (pasted page text) |
| `POST` | `/predict/batch` | Rate up to 50 statements |
| `GET` | `/tags` | The Codeforces tags accepted in `tags` |

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"statement": "You are given an array of n integers ... Input ... Output ...",
       "index": "C", "division": "div2", "tags": ["dp", "greedy"]}'
```
```json
{"rating": 1400, "low": 1100, "high": 1800, "raw": 1430.3,
 "model": "letter+division: blend 30% statement", "used_letter": true, "used_division": true,
 "used_tags": false, "expected_error": 185.9, "coverage": 0.866}
```

- `index` and `division` are optional. If you paste the full page text, the letter is read
  from the header. `division` is one of `div1`, `div1+2`, `div2`, `educational`, `div3`,
  `div4`, `icpc` or `other`.
- `tags` is optional: up to 10 Codeforces tags (see `GET /tags`). The server picks the most
  accurate model for the inputs it got, so `used_*` says which ones were actually used.
- Input is validated: the statement must be 50–50,000 characters and the letter must look
  like `A`, `C` or `E2`. Invalid input returns `422`.
- If no model is trained, `/health` still answers and `/predict` returns `503`.
- Every response carries an `X-Process-Time-Ms` header.

### Command line

```bash
python -m cfpredict.predict statement.txt --index D --division div2 --tags "dp;graphs"
python -m cfpredict.data           # dataset summary
```

### Collecting fresh data

```bash
python scripts/add_metadata.py            # round + tags for problems.csv, all problems' metadata
python scripts/more_data_experiment.py    # the "more data" experiment
python scripts/embedding_experiment.py    # pretrained embeddings (needs: pip install fastembed)
python scripts/scrape.py --limit 3000 --out problems.csv   # statements: run on your own computer
```

`add_metadata.py` uses only the official Codeforces API, so it works anywhere. The scraper
also downloads the problem pages. Those are behind Cloudflare's bot check, which blocks most
cloud servers, so run it on your own machine. It retries with backoff, waits 1.5 s between
requests and saves its progress, so an interrupted run resumes where it stopped.

## Project structure

```
cfpredict/
  codeforces.py Codeforces API client; round type from the contest name (Div. 1 ... ICPC)
  text.py       parse a raw statement: header, limits, legend / input / output / examples / note
  data.py       load and clean the CSV, split by contest
  features.py   statement → model input; hand-made features (letter, round, constraints, ...)
  models.py     all compared models as sklearn pipelines
  train.py      cross-validation, held-out evaluation, results table, saving the best models
  scenarios.py  one specialist per combination of known inputs, and the router logic
  interval.py   prediction ranges from out-of-fold errors (split conformal)
  predict.py    Predictor: loads the bundle, picks the best model for the known inputs
app/main.py     FastAPI service
app/static/     the website (plain HTML, CSS and JavaScript, no build step)
scripts/        scraper, metadata download, more-data and embedding experiments
data/           metadata of all ~11k rated problems (no statements)
tests/          pytest: parsing, round detection, features, splitting, ranges, predictor, API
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
- Rounds that fit no category (Kotlin Heroes, April Fools, ...) are grouped as "other",
  where the letter tells little.
- Codeforces ratings come from how many contestants solved a problem. That depends on the
  round's other problems too, so some error always remains.

## History

| Date | Change | MAE |
|---|---|---|
| 2026-09-14 | TF-IDF + random forest, random split | 419 |
| 2026-09-15 | + word count feature | 420 |
| 2026-09-16 | Word2Vec embeddings instead of TF-IDF | 550 |
| 2026-12 | Contest split (honest evaluation): same TF-IDF + RF | 483 |
| 2026-12 | Statement parser, domain features, gradient boosting, text only | 434 |
| 2026-12 | + problem letter | **299** |
| 2026-12 | Website with structured input and calibrated 80% ranges | 299 |
| 2026-12 | + round type (Div. 1 … Div. 4) from the contest name, blended with the text model | **186** |
| 2026-12 | One specialist per combination of known inputs (letter, round, tags) | 186 / 434 |
| 2026-12 | Solution tags in the website and the API | 186 / 420 |
| 2026-12 | Tried pretrained sentence embeddings: no gain, not used | 186 / 434 |
