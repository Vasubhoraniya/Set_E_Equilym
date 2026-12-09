"""FastAPI service for the bank-marketing model (bonus).

Run:  uvicorn api:app --reload
Docs: http://127.0.0.1:8000/docs
"""
import json
from typing import Any, Dict

import joblib
from fastapi import Body, FastAPI, HTTPException

from predict import META_PATH, MODEL_PATH, validate  # same validation as the CLI

app = FastAPI(title="Bank Marketing Subscription API", version="1.0")
model = joblib.load(MODEL_PATH)
meta = json.loads(META_PATH.read_text())

EXAMPLE = {
    "age": 41, "job": "admin.", "marital": "married",
    "education": "university.degree", "default": "no", "housing": "yes",
    "loan": "no", "contact": "cellular", "month": "may", "day_of_week": "thu",
    "campaign": 2, "pdays": 999, "previous": 0, "poutcome": "nonexistent",
    "emp.var.rate": -1.8, "cons.price.idx": 92.893, "cons.conf.idx": -46.2,
    "euribor3m": 1.313, "nr.employed": 5099.1,
}


@app.get("/health")
def health():
    return {"status": "ok", "model": meta["selected_model"]}


@app.post("/predict")
def predict(record: Dict[str, Any] = Body(..., examples=[EXAMPLE])):
    """Score one customer. `duration` is not required (ignored if sent)."""
    try:
        X = validate(record, meta)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    p_yes = float(model.predict_proba(X)[0, 1])
    th = meta["threshold"]
    return {
        "prediction": "yes" if p_yes >= th else "no",
        "probability_yes": round(p_yes, 4),
        "probability_no": round(1 - p_yes, 4),
        "decision_threshold": round(th, 3),
    }
