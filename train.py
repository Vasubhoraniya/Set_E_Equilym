"""Set E - Bank Marketing subscription prediction: training script.

Run:  python train.py
Outputs: models/model.joblib, models/metadata.json, models/cv_results.csv,
         figures/*.png
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).parent
DATA = BASE / "data" / "bank-additional.csv"
FIG = BASE / "figures"
MODELS = BASE / "models"
SEED = 42

# ---------------------------------------------------------------- Task 1: EDA
df = pd.read_csv(DATA, sep=";")
print("Shape:", df.shape)
print(df.dtypes.to_string())
print("\nTarget counts:\n", df["y"].value_counts())
print("Target share:\n", df["y"].value_counts(normalize=True).round(3))
print("Missing (NaN) values:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

cat_cols_all = df.select_dtypes("object").columns.drop("y").tolist()
unknowns = {c: int((df[c] == "unknown").sum()) for c in cat_cols_all}
print("'unknown' counts:", {k: v for k, v in unknowns.items() if v})
print("pdays==999 (never contacted before):", int((df["pdays"] == 999).sum()))
print(df.describe().T.to_string())

df["target"] = (df["y"] == "yes").astype(int)

# class distribution
fig, ax = plt.subplots(figsize=(4, 3.5))
sns.countplot(x="y", data=df, ax=ax)
ax.set_title("Class distribution (y)")
fig.tight_layout(); fig.savefig(FIG / "class_distribution.png", dpi=120); plt.close(fig)

# subscription rate by job and by month
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
df.groupby("job")["target"].mean().sort_values().plot.barh(ax=axes[0])
axes[0].set_title("Subscription rate by job"); axes[0].set_xlabel("rate")
order = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
df.groupby("month")["target"].mean().reindex(order).plot.bar(ax=axes[1])
axes[1].set_title("Subscription rate by month"); axes[1].set_ylabel("rate")
fig.tight_layout(); fig.savefig(FIG / "subscription_rates.png", dpi=120); plt.close(fig)

# subscription rate by previous-campaign outcome and contact type
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
df.groupby("poutcome")["target"].mean().plot.bar(ax=axes[0])
axes[0].set_title("Rate by previous outcome")
df.groupby("contact")["target"].mean().plot.bar(ax=axes[1])
axes[1].set_title("Rate by contact type")
fig.tight_layout(); fig.savefig(FIG / "subscription_rates_2.png", dpi=120); plt.close(fig)

# numeric correlation with target (incl. duration, shown only to demonstrate leakage)
num_all = df.select_dtypes("number").columns.drop("target")
corr = df[list(num_all) + ["target"]].corr()["target"].drop("target").sort_values()
print("\nNumeric correlation with target:\n", corr.round(3).to_string())
fig, ax = plt.subplots(figsize=(6, 4.5))
corr.plot.barh(ax=ax); ax.set_title("Correlation with target (duration = leakage)")
fig.tight_layout(); fig.savefig(FIG / "numeric_correlation.png", dpi=120); plt.close(fig)

# --------------------------------------------- Task 2: preprocessing and split
# duration is only known AFTER the call ends, and the call outcome determines it
# (a 0-second call can never be a "yes"), so it cannot be used for pre-call
# propensity scoring. It is dropped before any modelling.
X = df.drop(columns=["y", "target", "duration"])
y = df["target"]
num_cols = X.select_dtypes("number").columns.tolist()
cat_cols = X.select_dtypes("object").columns.tolist()
print("\nNumeric features:", num_cols)
print("Categorical features:", cat_cols)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print("Train/test sizes:", len(X_train), len(X_test),
      "| yes-rate train/test:", round(y_train.mean(), 3), round(y_test.mean(), 3))


def make_pipe(clf):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([("pre", pre), ("clf", clf)])


# ------------------------------------------------------- Task 3: models and CV
models = {
    "dummy": make_pipe(DummyClassifier(strategy="prior")),
    "logreg": make_pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
    "random_forest": make_pipe(RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
        n_jobs=-1, random_state=SEED)),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "avg_precision": "average_precision", "roc_auc": "roc_auc"}
rows = []
for name, pipe in models.items():
    res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
    row = {"model": name}
    for k in scoring:
        row[k + "_mean"] = res[f"test_{k}"].mean()
        row[k + "_std"] = res[f"test_{k}"].std()
    rows.append(row)
cv_df = pd.DataFrame(rows).set_index("model")
cv_df.to_csv(MODELS / "cv_results.csv")
print("\nCross-validation (train only):\n",
      cv_df[[c for c in cv_df.columns if c.endswith("_mean")]].round(3).to_string())

# selection logic: highest mean CV average precision (threshold-independent,
# appropriate for ~11% positives)
best_name = cv_df["avg_precision_mean"].drop("dummy").idxmax()
print("Selected model:", best_name)
best = models[best_name]

# threshold chosen from out-of-fold predictions on TRAIN only (no test peeking):
# maximise F1 for class yes
oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
p, r, t = precision_recall_curve(y_train, oof)
f1s = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
threshold = float(t[np.argmax(f1s)])
print(f"Operating threshold from OOF F1 maximisation: {threshold:.3f}")

# ------------------------------------------------- Task 4: held-out evaluation
best.fit(X_train, y_train)
proba = best.predict_proba(X_test)[:, 1]
ap = average_precision_score(y_test, proba)


def report(th):
    pred = (proba >= th).astype(int)
    return {
        "threshold": round(th, 3),
        "accuracy": accuracy_score(y_test, pred),
        "precision_yes": precision_score(y_test, pred, zero_division=0),
        "recall_yes": recall_score(y_test, pred),
        "f1_yes": f1_score(y_test, pred),
        "contacted": int(pred.sum()),
        "tp": int(((pred == 1) & (y_test == 1)).sum()),
    }


final = report(threshold)
default = report(0.5)
print("\nTest @ chosen threshold:", {k: round(v, 3) for k, v in final.items()})
print("Test @ 0.5:", {k: round(v, 3) for k, v in default.items()})
print("Test average precision:", round(ap, 3), "| base rate:", round(y_test.mean(), 3))

pred = (proba >= threshold).astype(int)
cm = confusion_matrix(y_test, pred)
print("Confusion matrix [no, yes]:\n", cm)
print(classification_report(y_test, pred, target_names=["no", "yes"]))

# dummy "always no" for the accuracy-vs-utility argument
print("Always-'no' accuracy on test:", round(1 - y_test.mean(), 3), "(recall_yes = 0)")

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(cm, display_labels=["no", "yes"]).plot(ax=ax, colorbar=False)
ax.set_title(f"{best_name} @ threshold {threshold:.2f}")
fig.tight_layout(); fig.savefig(FIG / "confusion_matrix.png", dpi=120); plt.close(fig)

pt, rt, _ = precision_recall_curve(y_test, proba)
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(rt, pt); ax.axhline(y_test.mean(), ls="--", c="grey", label="base rate")
ax.set_xlabel("recall"); ax.set_ylabel("precision")
ax.set_title(f"PR curve (AP={ap:.3f})"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "pr_curve.png", dpi=120); plt.close(fig)

# threshold vs outreach workload table (test set, illustrative)
work = []
for th in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    rr = report(th)
    work.append({"threshold": th, "contacted": rr["contacted"],
                 "share_contacted": round(rr["contacted"] / len(y_test), 3),
                 "recall_yes": round(rr["recall_yes"], 3),
                 "precision_yes": round(rr["precision_yes"], 3)})
work_df = pd.DataFrame(work)
print("\nThreshold vs workload (test):\n", work_df.to_string(index=False))
work_df.to_csv(MODELS / "threshold_workload.csv", index=False)

# feature importance for interpretability
names = best.named_steps["pre"].get_feature_names_out()
clf = best.named_steps["clf"]
imp = clf.coef_[0] if hasattr(clf, "coef_") else clf.feature_importances_
top = pd.Series(imp, index=names).reindex(
    pd.Series(imp, index=names).abs().sort_values(ascending=False).index).head(12)
print("\nTop features:\n", top.round(3).to_string())

# ------------------------------------------------- Task 5: serialise
# refit on training data only (already fitted); test set stays held out
joblib.dump(best, MODELS / "model.joblib")
meta = {
    "selected_model": best_name,
    "threshold": threshold,
    "numeric_features": num_cols,
    "categorical_features": cat_cols,
    "excluded_features": ["duration"],
    "test_metrics": {k: float(v) for k, v in final.items()},
    "test_average_precision": float(ap),
}
(MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
print("\nSaved model + metadata to", MODELS)
