"""Load the trained model bundle and rate statements.

    python -m cfpredict.predict statement.txt            # letter read from the header
    python -m cfpredict.predict statement.txt --index D  # or given explicitly
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from .codeforces import DIVISIONS
from .config import MAX_RATING, MIN_RATING, MODEL_PATH
from .features import MetaFeatures, from_fields, to_frame
from .interval import apply_interval
from .scenarios import known_inputs
from .text_features import with_context


@dataclass(frozen=True)
class Prediction:
    rating: int          # rounded to a multiple of 100, like real Codeforces ratings
    low: int             # 80% range: the true rating is in [low, high] for ~4 of 5 problems
    high: int
    raw: float           # the unrounded model output
    model: str           # which model produced it
    used_letter: bool    # whether the problem letter was known and used
    used_division: bool  # whether the round type (Div. 1 ... Div. 4) was known and used
    used_tags: bool      # whether the algorithm tags were known and used
    expected_error: float  # the model's MAE on held-out contests
    coverage: float      # share of held-out problems whose rating fell inside their range


class Predictor:
    """Wraps the saved specialists (one per combination of known inputs, see
    scenarios.py). For each request it uses, among the specialists whose inputs the request
    has, the one with the lowest cross-validated error: knowing more never hurts."""

    def __init__(self, bundle: dict):
        if not bundle.get("models"):
            raise ValueError("model bundle contains no models")
        self.bundle = bundle

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> Predictor:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; train first: python -m cfpredict.train")
        return cls(joblib.load(path))

    @property
    def info(self) -> dict:
        return {
            "version": self.bundle.get("version"),
            "trained_at": self.bundle.get("trained_at"),
            "n_train": self.bundle.get("n_train"),
            "models": {
                kind: {k: v for k, v in entry.items() if k != "estimator"}
                for kind, entry in self.bundle["models"].items()
            },
        }

    def predict_many(self, statements: list[str], indexes: list[str | None] | None = None,
                     divisions: list[str | None] | None = None,
                     tags: list | None = None) -> list[Prediction]:
        return self._predict_frame(to_frame(statements, indexes, divisions, tags))

    def predict_fields(self, **fields) -> tuple[Prediction, dict[str, float]]:
        """Rate a problem from the structured form; also returns the features the model
        saw, so the website can show them."""
        frame = from_fields(**fields)
        return self._predict_frame(frame)[0], signals(frame)

    def _model_for(self, known: frozenset[str]) -> str:
        usable = [key for key, entry in self.bundle["models"].items()
                  if set(entry.get("inputs", [])) <= known]
        if not usable:
            raise ValueError("model bundle has no statement-only model")
        return min(usable, key=lambda key: self.bundle["models"][key]["cv_mae"])

    def _predict_frame(self, frame) -> list[Prediction]:
        context = self.bundle.get("context")
        if context:   # text features and "today" for the models that use them
            frame = with_context(frame, context["text_features"], context["latest_contest"])
        keys = [self._model_for(known) for known in known_inputs(frame)]
        results: list[Prediction | None] = [None] * len(frame)
        for key in dict.fromkeys(keys):
            rows = [i for i, k in enumerate(keys) if k == key]
            entry = self.bundle["models"][key]
            used = set(entry.get("inputs", []))
            interval = entry.get("interval") or {}
            raw = entry["estimator"].predict(frame.iloc[rows])
            for pos, value in zip(rows, raw, strict=True):
                value = float(np.clip(value, MIN_RATING, MAX_RATING))
                low, high = apply_interval(interval, value, entry["test_mae"])
                results[pos] = Prediction(
                    rating=int(round(value, -2)), low=low, high=high,
                    raw=round(value, 1), model=entry["name"],
                    used_letter="letter" in used, used_division="division" in used,
                    used_tags="tags" in used, expected_error=entry["test_mae"],
                    coverage=interval.get("test_coverage", interval.get("coverage", 0.8)),
                )
        return results  # type: ignore[return-value]

    def predict(self, statement: str, index: str | None = None,
                division: str | None = None, tags: list[str] | str | None = None
                ) -> Prediction:
        return self.predict_many([statement], [index], [division], [tags])[0]


def signals(frame) -> dict[str, float]:
    """The hand-made features of the first row, by name (NaN -> None for JSON)."""
    meta = MetaFeatures(use_index=True)   # division and tags are shown as given
    values = meta.transform(frame)[0]
    out = {name: (None if np.isnan(v) else round(float(v), 3))
           for name, v in zip(meta.get_feature_names_out(), values, strict=True)}
    out["n_tags"] = float(len([t for t in frame["tags"].iloc[0].split(";") if t]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the rating of a Codeforces problem.")
    parser.add_argument("file", type=Path, help="text file with the problem statement")
    parser.add_argument("--index", help="problem letter, e.g. C or E2")
    parser.add_argument("--division", choices=DIVISIONS, help="round type, e.g. div2")
    parser.add_argument("--tags", help='algorithm tags separated by ";", e.g. "dp;graphs"')
    args = parser.parse_args()
    p = Predictor.load().predict(args.file.read_text(encoding="utf-8"), args.index,
                                 args.division, args.tags)
    used = [name for name, flag in (("letter", p.used_letter), ("division", p.used_division),
                                    ("tags", p.used_tags)) if flag]
    print(f"Predicted rating: {p.rating}  (likely {p.low}-{p.high}; "
          f"±{p.expected_error:.0f} on average; uses {' + '.join(used) or 'the text only'}; "
          f"model {p.model})")


if __name__ == "__main__":
    main()
