"""Predict term-deposit subscription for ONE customer record (no `duration` needed).

Usage:
    python predict.py --file example_input.json
    python predict.py --json '{"age": 41, "job": "admin.", ...}'
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "model.joblib"
META_PATH = BASE / "models" / "metadata.json"


def validate(record: dict, meta: dict) -> pd.DataFrame:
    if not isinstance(record, dict):
        raise ValueError("Input must be a JSON object of feature: value pairs.")
    num, cat = meta["numeric_features"], meta["categorical_features"]
    required = num + cat
    missing = [c for c in required if c not in record]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    # 'duration' is post-call information: accepted but ignored
    extra = [k for k in record if k not in required]
    clean = {}
    for c in num:
        v = record[c]
        if v is None or isinstance(v, bool):
            raise ValueError(f"'{c}' must be a number, got {v!r}")
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"'{c}' must be numeric, got {record[c]!r}")
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError(f"'{c}' must be finite, got {record[c]!r}")
        clean[c] = v
    for c in cat:
        v = record[c]
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"'{c}' must be a non-empty string, got {v!r}")
        clean[c] = v.strip()  # unseen categories are fine: OneHotEncoder ignores them
    if extra:
        print(f"Note: ignoring fields not used by the model: {extra}", file=sys.stderr)
    return pd.DataFrame([clean], columns=required)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--file", help="path to a JSON file with one record")
    g.add_argument("--json", help="JSON string with one record")
    args = ap.parse_args()

    try:
        raw = Path(args.file).read_text() if args.file else args.json
        record = json.loads(raw)
        meta = json.loads(META_PATH.read_text())
        X = validate(record, meta)
    except (ValueError, OSError) as e:  # JSONDecodeError is a ValueError
        print(f"Invalid input: {e}", file=sys.stderr)
        sys.exit(1)

    model = joblib.load(MODEL_PATH)
    p_yes = float(model.predict_proba(X)[0, 1])
    th = meta["threshold"]
    print(json.dumps({
        "prediction": "yes" if p_yes >= th else "no",
        "probability_yes": round(p_yes, 4),
        "probability_no": round(1 - p_yes, 4),
        "decision_threshold": round(th, 3),
    }, indent=2))


if __name__ == "__main__":
    main()
