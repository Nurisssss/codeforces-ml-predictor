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

from .config import MAX_RATING, MIN_RATING, MODEL_PATH
from .features import letter_position, to_frame


@dataclass(frozen=True)
class Prediction:
    rating: int          # rounded to a multiple of 100, like real Codeforces ratings
    raw: float           # the unrounded model output
    model: str           # which model produced it
    used_letter: bool    # whether the problem letter was known and used
    expected_error: float  # the model's MAE on held-out contests


class Predictor:
    """Wraps the two saved models: the stronger one needs the problem letter, the
    fallback works from text alone."""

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

    def predict_many(self, statements: list[str], indexes: list[str | None] | None = None
                     ) -> list[Prediction]:
        frame = to_frame(statements, indexes)
        has_letter = frame["index"].map(lambda s: not np.isnan(letter_position(s))).to_numpy()
        results: list[Prediction | None] = [None] * len(frame)
        for kind, mask in (("with_letter", has_letter), ("text_only", ~has_letter)):
            if not mask.any():
                continue
            entry = self.bundle["models"].get(kind) or self.bundle["models"]["text_only"]
            raw = entry["estimator"].predict(frame[mask])
            for pos, value in zip(np.flatnonzero(mask), raw, strict=True):
                value = float(np.clip(value, MIN_RATING, MAX_RATING))
                results[pos] = Prediction(
                    rating=int(round(value, -2)), raw=round(value, 1), model=entry["name"],
                    used_letter=kind == "with_letter", expected_error=entry["test_mae"],
                )
        return results  # type: ignore[return-value]

    def predict(self, statement: str, index: str | None = None) -> Prediction:
        return self.predict_many([statement], [index])[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the rating of a Codeforces problem.")
    parser.add_argument("file", type=Path, help="text file with the problem statement")
    parser.add_argument("--index", help="problem letter, e.g. C or E2")
    args = parser.parse_args()
    p = Predictor.load().predict(args.file.read_text(encoding="utf-8"), args.index)
    letter = "with" if p.used_letter else "without"
    print(f"Predicted rating: {p.rating}  (±{p.expected_error:.0f} on average, "
          f"{letter} the problem letter, model {p.model})")


if __name__ == "__main__":
    main()
