"""HTTP API for the rating predictor.

    uvicorn app.main:app --reload       # then open http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cfpredict import __version__
from cfpredict.codeforces import DIVISIONS, TAGS
from cfpredict.predict import Predictor

log = logging.getLogger("app")
STATIC_DIR = Path(__file__).parent / "static"

MAX_STATEMENT_CHARS = 50_000
MAX_BATCH = 50
INDEX_PATTERN = r"^[A-Za-z][0-9]?$"
Division = Literal[tuple(DIVISIONS)]  # type: ignore[valid-type]
Tag = Literal[tuple(TAGS)]  # type: ignore[valid-type]
TAGS_HELP = ("Algorithms the intended solution uses, as Codeforces tags (dp, graphs, ...). "
             "Optional; helps most when the letter is unknown.")
DIVISION_HELP = ("Round type: " + ", ".join(DIVISIONS) + ". Optional; with the letter it "
                 "gives the most accurate model (D in Div. 1 is far harder than D in Div. 4).")


class PredictRequest(BaseModel):
    statement: str = Field(
        min_length=50, max_length=MAX_STATEMENT_CHARS,
        description="Problem statement as copied from the problem page.",
    )
    index: str | None = Field(
        default=None, pattern=INDEX_PATTERN,
        description="Problem letter (A, B, ..., E2). Optional: read from the statement "
                    "header if present; without it a weaker text-only model is used.",
    )
    division: Division | None = Field(default=None, description=DIVISION_HELP)
    tags: list[Tag] = Field(default_factory=list, max_length=10, description=TAGS_HELP)


class PredictResponse(BaseModel):
    rating: int = Field(description="Predicted rating, rounded to a multiple of 100.")
    low: int = Field(description="Lower end of the 80% range.")
    high: int = Field(description="Upper end of the 80% range.")
    raw: float = Field(description="Unrounded model output.")
    model: str
    used_letter: bool
    used_division: bool
    used_tags: bool
    expected_error: float = Field(description="Mean absolute error on held-out contests.")
    coverage: float = Field(description="Share of held-out problems whose rating fell "
                                        "inside their range.")


class FormRequest(BaseModel):
    """A problem typed into the website form, field by field."""

    title: str = Field(default="", max_length=120)
    index: str | None = Field(default=None, pattern=INDEX_PATTERN)
    division: Division | None = Field(default=None, description=DIVISION_HELP)
    tags: list[Tag] = Field(default_factory=list, max_length=10, description=TAGS_HELP)
    time_limit_s: float = Field(ge=0.25, le=15, description="Time limit in seconds.")
    memory_mb: int = Field(ge=16, le=2048, description="Memory limit in megabytes.")
    legend: str = Field(min_length=30, max_length=20_000, description="The story / task.")
    input_spec: str = Field(min_length=10, max_length=10_000,
                            description="Input format with constraints, e.g. 1 ≤ n ≤ 2·10^5.")
    output_spec: str = Field(min_length=5, max_length=10_000)
    note: str = Field(default="", max_length=10_000)
    interactive: bool = False


class FormResponse(PredictResponse):
    signals: dict[str, float | None] = Field(description="Features the model extracted.")


class BatchRequest(BaseModel):
    items: list[PredictRequest] = Field(min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    predictions: list[PredictResponse]


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.environ.get("MODEL_PATH")
    try:
        app.state.predictor = Predictor.load(path) if path else Predictor.load()
        log.info("model loaded: %s", app.state.predictor.info["models"])
    except FileNotFoundError as exc:
        app.state.predictor = None  # serve /health so the problem is visible, not a crash
        log.error("%s", exc)
    yield


app = FastAPI(
    title="Codeforces Difficulty Predictor",
    version=__version__,
    description="Predicts the rating of a Codeforces problem from its statement.",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response


def _predictor(request: Request) -> Predictor:
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Run: python -m cfpredict.train"
        )
    return predictor


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model_loaded": request.app.state.predictor is not None,
            "version": __version__}


@app.get("/tags")
def tags() -> list[str]:
    """The Codeforces tags the API accepts."""
    return TAGS


@app.get("/model")
def model_info(request: Request) -> dict:
    return _predictor(request).info


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    p = _predictor(request).predict(body.statement, body.index, body.division, body.tags)
    return PredictResponse(**p.__dict__)


@app.post("/predict/form", response_model=FormResponse)
def predict_form(body: FormRequest, request: Request) -> FormResponse:
    p, signals = _predictor(request).predict_fields(**body.model_dump())
    return FormResponse(**p.__dict__, signals=signals)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(body: BatchRequest, request: Request) -> BatchResponse:
    preds = _predictor(request).predict_many(
        [item.statement for item in body.items], [item.index for item in body.items],
        [item.division for item in body.items], [item.tags for item in body.items],
    )
    return BatchResponse(predictions=[PredictResponse(**p.__dict__) for p in preds])
