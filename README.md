# Set E – Bank Marketing Subscription Prediction

Pre-call propensity model: will a customer subscribe to a term deposit (`y` = yes/no)?
Educational exercise; not a production credit/marketing system.

## AI assistance disclosure
This solution was produced with substantial help from an AI coding assistant (Claude Code),
which generated the code, figures and first draft of this report. The author is responsible for
reviewing, running and being able to explain every decision below.

## System requirements and setup
- Python 3.10+ (developed on 3.13), no GPU.
```bash
pip install -r requirements.txt
```

## Commands
```bash
python train.py                                   # trains, evaluates, saves models/ and figures/
python predict.py --file example_input.json       # predict for one customer
python predict.py --json '{"age": 41, "job": "admin.", ... }'
```
### Optional FastAPI endpoint (bonus)
```bash
python -m uvicorn api:app --reload        # then open http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @example_input.json
```
`GET /health` checks the service. `POST /predict` takes the same JSON as `predict.py` and returns the
same output; invalid input returns HTTP 422 with the reason. Validation is shared with `predict.py`.

`predict.py` needs the 19 fields in `example_input.json` (no `duration`). If `duration` is
supplied it is ignored with a note. Unseen categories do not crash (OneHotEncoder
`handle_unknown="ignore"`); missing fields, non-numeric numbers and bad JSON exit with a clear error.

## Dataset
UCI Bank Marketing, `bank-additional.csv` (4,119 rows, 20 inputs, semicolon-delimited):
https://archive.ics.uci.edu/dataset/222/bank+marketing
451 "yes" (10.9%) vs 3,668 "no" → imbalanced. No NaNs, no duplicate rows. `unknown` appears in
job (39), marital (11), education (167), default (803), housing (105), loan (105); kept as its own
category. `pdays=999` means "never contacted before" (3,959 rows) – a sentinel, not a real number of days.

## Method
- **Leakage:** `duration` (call length) is excluded. It is known only after the call and is
  determined by the outcome, so it cannot exist when planning a contact. (It has the highest
  correlation with the target, 0.42 – see `figures/numeric_correlation.png`.)
- **Split:** 80/20 stratified, `random_state=42` (3,295 train / 824 test). Test set used only for final evaluation.
- **Pipeline:** `ColumnTransformer` (StandardScaler on 9 numeric, OneHotEncoder on 10 categorical) + classifier; all fitted inside CV folds.
- **CV:** 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on training data.
- **Models:** Dummy (prior), Logistic Regression (`class_weight=balanced`), Random Forest (300 trees, `min_samples_leaf=5`, `class_weight=balanced_subsample`).

## Cross-validation results (train only, mean of 5 folds)
| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | Avg. precision | ROC-AUC |
|---|---|---|---|---|---|---|
| Dummy | 0.890 | 0.000 | 0.000 | 0.000 | 0.110 | 0.500 |
| Logistic Regression | 0.816 | 0.323 | 0.618 | 0.424 | 0.426 | 0.767 |
| **Random Forest** | 0.874 | 0.441 | 0.549 | 0.487 | **0.439** | 0.769 |

**Selection logic:** highest mean CV average precision (threshold-independent and appropriate for
~11% positives). Random Forest wins narrowly on AP and clearly on precision/F1; logistic regression
has higher recall at 0.5 but pays for it in precision. The gap in AP (0.439 vs 0.426) is small relative
to fold variance, so this is a modest preference, not a decisive one.

Class imbalance: the dummy gets 89% accuracy while finding zero subscribers, so accuracy is useless
for model comparison here; AP, recall and precision for "yes" are used instead.

## Final held-out test results (Random Forest)
Operating threshold **0.491** was chosen by maximising F1 on out-of-fold training predictions
(not on the test set).

| Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | Average precision |
|---|---|---|---|---|
| 0.882 | 0.465 | 0.522 | 0.492 | 0.443 (base rate 0.109) |

Confusion matrix (rows = actual, cols = predicted):

| | pred no | pred yes |
|---|---|---|
| actual no | 680 | 54 |
| actual yes | 43 | 47 |

Of 90 true subscribers, 47 were found (recall 0.52) among 101 customers flagged. Randomly
contacting 101 customers would find about 11. So the model's precision is ~4× the base rate, a useful but
modest signal (`figures/confusion_matrix.png`, `figures/pr_curve.png`).

### Why accuracy misleads here
Predicting "no" for everyone scores 89.1% accuracy on the test set but finds 0 of 90 subscribers: zero business value,
since the goal is to find people worth calling.

### Threshold vs outreach workload (test set, `models/threshold_workload.csv`)
| Threshold | Customers contacted | Share of list | Recall (yes) | Precision (yes) |
|---|---|---|---|---|
| 0.3 | 198 | 24.0% | 0.644 | 0.293 |
| 0.4 | 132 | 16.0% | 0.567 | 0.386 |
| 0.5 | 97 | 11.8% | 0.489 | 0.454 |
| 0.6 | 78 | 9.5% | 0.422 | 0.487 |
| 0.7 | 52 | 6.3% | 0.289 | 0.500 |
| 0.8 | 18 | 2.2% | 0.144 | 0.722 |

Lowering the threshold finds more subscribers but multiplies calls and wasted contacts; the right
point depends on cost per call vs value of a subscription.

## Findings from EDA (see `figures/`)
1. Subscription is strongly tied to the macro-economic context: `nr.employed` (−0.35), `euribor3m` (−0.30)
   and `emp.var.rate` (−0.28) correlate negatively with subscribing – customers subscribe more
   when rates/employment indices are low.
2. Prior-campaign history matters: `poutcome=success` and `previous>0` lift the rate sharply, and
   `pdays` (−0.33) is dominated by the 999 "never contacted" sentinel. Rates also vary by job and month.

## Special reasoning question
**Correlated feature vs a feature unavailable at prediction time.** A correlated feature is
legitimately predictive *and* can be observed before the decision (e.g. `euribor3m`,
`poutcome`). A feature unavailable at prediction time (like `duration`) may correlate strongly,
even more strongly, but only because it is a consequence of the outcome (a call that ends in a
"no" is short). Training on it inflates offline metrics and the model cannot be used in production because the
value does not exist when the call is being planned. Correlation is a statistical property; availability
is a deployment constraint, and leakage checks must ask "would I know this at scoring time?"

## Decisions and known limitations
- `unknown` kept as a category (e.g. `default=unknown` is itself informative).
- Test set has only 90 positives, so metrics are noisy (one customer ≈ 1.1 pts of recall); CV
  differences between models are small.
- Threshold tuned for F1 on OOF predictions; a business-cost-based threshold would be better.
- Macro-economic features are time-dependent snapshots; the model may degrade under different conditions,
  and random (not time-based) splitting may be optimistic.
- Only 4,119-row subset used; no hyperparameter search was done; probabilities from `class_weight`
  models are not calibrated.
- Not a fairness-audited system (age, marital status, job are used).
