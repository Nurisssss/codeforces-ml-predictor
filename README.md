# Codeforces Difficulty Predictor

[![CI](https://github.com/Nurisssss/codeforces-ml-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Nurisssss/codeforces-ml-predictor/actions/workflows/ci.yml)

Predicts the **Codeforces rating** (800–3500) of a problem from its statement, with an
honest range around it. It comes with a **website** and a **REST API** (FastAPI, Docker).

![The website: a problem typed into the form and its predicted rating](docs/screenshot.png)

Given the **round** (Div. 1 … Div. 4) and the **problem letter**, the model is off by
**~172 rating points** on average on recent contests it has never seen, and 78% of its
predictions are within ±200. That is **75% lower error** than always guessing the median.
From the statement alone, the error is 391.

## Results

**11,123 rated problems** with statements from 1,982 contests (2010–2026). The app rates
problems written today, so it is tested on **recent** contests: the test set is **61 whole
contests** from 2024 on (411 problems), never seen in training. Model selection uses 5-fold
cross-validation over the other recent contests; older contests are always training data,
weighted less the older they are. "Inputs" lists what a model needs besides the statement.

| Model | Inputs | CV MAE | Test MAE | Within ±200 |
|---|---|---:|---:|---:|
| **Blend: round + letter (50%) and the statement model (50%)** | letter, division | **166** | **172** | **78%** |
| Round + letter + statement features, gradient boosting | letter, division | 170 ± 13 | 166 | 77% |
| Round + letter only, gradient boosting | letter, division | 177 ± 13 | 173 | 78% |
| **Statement model** + letter | letter | **287 ± 20** | **279** | 56% |
| Problem letter only | letter | 378 ± 24 | 307 | 56% |
| **Statement model**: text score + topics + features + date | – | **383 ± 18** | **391** | 43% |
| Previous statement model: topics + features | – | 400 ± 19 | 405 | 41% |
| TF-IDF + random forest (first version of this repo) | – | 498 ± 9 | 483 | 30% |
| TF-IDF + ridge | – | 506 ± 18 | 502 | 26% |
| Always predict the median | – | 692 ± 12 | 690 | 18% |

MAE = mean absolute error in rating points. All 19 models: [`results/RESULTS.md`](results/RESULTS.md).

**The statement model** works in two stages. First, a ridge regression on the words of all
11k statements guesses the rating (the *text score*; for training problems the guess comes
from a model that never saw their contest). Then gradient boosting combines that score
with 100 text topics, the hand-made features below and the contest date. For a problem
typed into the website, the date is "today".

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
| nothing | 383 | 391 | 86% |
| round | 360 | 365 | 86% |
| tags | 361 | 366 | 85% |
| round + tags | 342 | 349 | 85% |
| letter | 287 | 279 | 87% |
| letter + tags | 278 | 262 | 85% |
| letter + round | 166 | 172 | 90% |
| letter + round + tags | **165** | **172** | 90% |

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
3. **More data helped only after the model changed.** Going from 1,959 to 11,123
   statements, I first trained the old model on everything: the statement-only error went
   *up*, from 402 to 415. Ratings drift over the years (a Div. 2 C from 2015 is not one
   from 2025), so old problems taught outdated levels. Three changes turned the extra data
   into gains:
   - the **contest date** as a feature, so the model can learn the drift
   - **recency weights**: a problem's weight halves every ~1.5 years
   - the **text score**: a linear model on all the words. It is the one part that keeps
     improving with more statements; trees on 100 topics did not.

   Compared on the same folds over all 2,102 recent problems, see the table below.
4. **Tags help most when the round is unknown.** Codeforces tags ("dp", "graphs") barely
   matter once the round and letter are known (CV 165 vs 166). Without the round, they
   help: 383 → 361 from the statement alone, 287 → 278 with the letter.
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
7. **A pretrained text model did not help, even with 11k statements.** I embedded every
   statement with pretrained sentence models (MiniLM, BGE-small, BGE-base) and added the
   result to the statement model. With 1,959 statements, cross-validation moved by at most
   ±4 points in every case; on its own, the embedding did worse than plain TF-IDF (CV 560
   vs 542). With all 11k statements, MiniLM again changed nothing (389.5 vs 389.5). These
   models capture what a problem is *about*, and two graph problems can be rated 1200 and
   3000 with nearly the same words. See [`results/EMBEDDINGS.md`](results/EMBEDDINGS.md).
8. **A 400-problem test set cannot tell 10 points apart.** In one run, the new
   statement-only model and the previous one scored 403 and 405 on the held-out test set,
   while 5-fold CV said 381 vs 400. To decide, I compared them on the same 5 folds over
   all 2,102 recent problems, each predicted by models that never saw its contest. That
   comparison also caught a regression: a first version without the text topics made the
   letter-only case *worse* (295 → 306). With the topics back, it improved (295 → 284).

### Previous setup vs current

Same 5 folds over all 2,102 recent problems ([`scripts/old_vs_new.py`](scripts/old_vs_new.py)):
the previous setup trains on 2024+ contests only with statement topics and features; the
current one trains on all 11k problems with the text score, topics, features and date.

| Known besides the statement | Previous | Current | Change |
|---|---:|---:|---:|
| nothing | 402 | **385** | −17 |
| letter | 295 | **284** | −10 |
| tags | 388 | **361** | −27 |
| letter + round | 169 | 168 | −1 |

Once the round and letter are known, the statement adds little, so more statements do not
move that case.

## The website

Run the app (see below) and open **http://localhost:8000**. Fill in the problem field by field:
- the round (Div. 1 … Div. 4, Educational, ICPC-style) and the letter: optional, but
  together they are by far the strongest hint
- time and memory limits, and whether the problem is interactive
- the legend, input format, output format and notes
- **the solution** (optional): the algorithms your intended solution uses, as Codeforces
  tags (`dp`, `graphs`, `binary search`, ...). For a problem you invented yourself, with no
  round and no letter, this is the best hint you can give: it brings the average error
  from 391 to 366, and with a letter from 279 to 262

Constraints can be typed in any common form: `1 ≤ n ≤ 2·10^5`, `n <= 2e5` or
`$1 \le n \le 2 \cdot 10^5$`. They are normalized to the form of real Codeforces statements
before the model sees them.

The result shows:
- the predicted rating and its rank colour (Pupil, Expert, Master, ...)
- an **80% range**, drawn on the rank scale
- the signals the model extracted: largest bound, limits, modulo, multiple tests and more
- which inputs the chosen model used. If a model without some input is more accurate, the
  input is skipped, and the page says so

**How the range is computed.** The model is cross-validated by contest, so every problem
gets a prediction from a model that never saw its contest. The spread of those errors,
measured separately for easy, medium and hard predictions, gives the range (split
conformal prediction). Checked on the 61 held-out contests, the 80% range contained the
true rating for **90%** of problems with the round + letter model, 87% with the letter
model and 86% with the text-only one.

## Quick start

```bash
pip install -r requirements.txt
python -m cfpredict.train          # all experiments + served models (~50 min on 4 cores)
python -m cfpredict.train --serve-only   # only the 8 served models (~5 min)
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
{"rating": 1300, "low": 1100, "high": 1500, "raw": 1329.3,
 "model": "letter+division+tags: blend 50% statement", "used_letter": true,
 "used_division": true, "used_tags": true, "expected_error": 171.7, "coverage": 0.9}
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
python scripts/scrape.py --limit 20000 --out problems.csv   # statements: run on your own computer
python scripts/add_metadata.py            # metadata of all rated problems (no statements)
python scripts/old_vs_new.py              # previous setup vs current on all recent problems
python scripts/more_data_experiment.py    # round + letter model vs amount of old data
python scripts/embedding_experiment.py    # pretrained embeddings (needs: pip install fastembed)
```

`add_metadata.py` uses only the official Codeforces API, so it works anywhere. The scraper
also downloads the problem pages. Those are behind Cloudflare's bot check, which blocks most
cloud servers, so run it on your own machine. It retries with backoff, waits 1.5 s between
requests and saves its progress, so an interrupted run resumes where it stopped. All 11k
statements took about 6 hours with `--delay 2`. Saving
never drops a statement that is already in the file, and after 20 failed pages in a row
(usually the Cloudflare check) it stops instead of running on for hours.

## Project structure

```
cfpredict/
  codeforces.py Codeforces API client; round type from the contest name (Div. 1 ... ICPC)
  text.py       parse a raw statement: header, limits, legend / input / output / examples / note
  data.py       load and clean the CSV; recent-contest test split, folds and recency weights
  features.py   statement → model input; hand-made features (letter, round, constraints, ...)
  text_features.py  text score (ridge on all words) and 100 topics, computed once per training set
  models.py     all compared models as sklearn pipelines
  train.py      cross-validation, held-out evaluation, results table, saving the best models
  scenarios.py  one specialist per combination of known inputs, and the router logic
  interval.py   prediction ranges from out-of-fold errors (split conformal)
  predict.py    Predictor: loads the bundle, picks the best model for the known inputs
app/main.py     FastAPI service
app/static/     the website (plain HTML, CSS and JavaScript, no build step)
scripts/        scraper, metadata download, experiments (old vs new, more data, embeddings)
problems.csv    11k rated problems with statements, round and tags
data/           metadata of all rated problems (no statements)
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

- Ratings of very hard problems (3000+) are rare, so they are predicted worst.
- Old contests are rated by the standards of their time. The model corrects for this with
  the date, but the oldest problems still teach it least.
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
| 2026-12 | 11k statements; text score + topics + date, recency weights; tested on recent contests* | **172 / 391** |

\* New test set: 61 recent contests instead of 57 contests from the 2024–2026 data, so the
last row is not directly comparable with the ones above. On the same folds, the change
lowered the error or kept it (letter + round) in every case (see "Previous setup vs
current").
