"""Offline educational audit of historical loan-status labels; no applicant scoring API."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]
AUDIT = ["Gender", "Married"]
TARGET = "Loan_Status"
SEED = 42
MIN_GROUP = 20

def validate(frame):
    required = ["Loan_ID", *FEATURES, *AUDIT, TARGET]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    data = frame[required].copy().reset_index(drop=True)
    if data["Loan_ID"].isna().any() or data["Loan_ID"].astype(str).str.strip().eq("").any() or data["Loan_ID"].duplicated().any():
        raise ValueError("Loan_ID must be present and unique.")
    if not data[TARGET].isin(["Y", "N"]).all():
        raise ValueError("Loan_Status must contain only Y or N.")
    for name in FEATURES:
        raw = data[name]
        col = pd.to_numeric(raw, errors="coerce").astype(float)
        if (raw.notna() & col.isna()).any() or np.isinf(col).any() or (col < 0).any():
            raise ValueError("Invalid numeric feature: " + name)
        if name == "Credit_History" and not col.dropna().isin([0, 1]).all():
            raise ValueError("Credit_History must be 0, 1 or missing.")
        if col.isna().all():
            raise ValueError("Entire feature is missing: " + name)
        data[name] = col
    if len(data) < 100 or data[TARGET].value_counts().min() < 20:
        raise ValueError("At least 100 records and 20 records per class required.")
    for name in AUDIT:
        data[name] = data[name].fillna("Missing").astype(str)
    return data

def pipeline(model):
    continuous = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    binary = SimpleImputer(strategy="most_frequent")
    prep = ColumnTransformer([("continuous", continuous, FEATURES[:-1]), ("credit", binary, FEATURES[-1:])])
    return Pipeline([("preprocess", prep), ("model", model)])

def metrics(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "average_precision": float(average_precision_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }

def fairness(groups, y, pred, min_group=MIN_GROUP):
    """Aggregate descriptive audit. Suppress rates for small groups/denominators."""
    rows = {}
    groups = np.asarray(groups)
    y, pred = np.asarray(y), np.asarray(pred)
    for group in sorted(set(groups)):
        mask = groups == group
        n = int(mask.sum())
        positives = mask & (y == 1)
        negatives = mask & (y == 0)
        pos_n, neg_n = int(positives.sum()), int(negatives.sum())
        rows[group] = {
            "n": n,
            "historical_positive_rate": float(y[mask].mean()) if n >= min_group else None,
            "predicted_positive_rate": float(pred[mask].mean()) if n >= min_group else None,
            "true_positive_rate": float(pred[positives].mean()) if n >= min_group and pos_n >= 10 else None,
            "false_positive_rate": float(pred[negatives].mean()) if n >= min_group and neg_n >= 10 else None,
        }
    gaps = {}
    for key in ["predicted_positive_rate", "true_positive_rate", "false_positive_rate"]:
        values = [r[key] for r in rows.values() if r[key] is not None]
        gaps[key + "_gap"] = max(values) - min(values) if len(values) >= 2 else None
    return {"groups": rows, "gaps": gaps, "min_group": min_group, "min_condition_denominator": 10}

def evaluate(frame, seed=SEED):
    data = validate(frame)
    X, y = data[FEATURES], data[TARGET].map({"Y": 1, "N": 0})
    train, holdout = train_test_split(np.arange(len(data)), test_size=0.25, stratify=y, random_state=seed)
    candidates = {
        "prior_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=1),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = {}
    for name, model in candidates.items():
        folds = cross_val_score(pipeline(model), X.iloc[train], y.iloc[train],
            cv=cv, scoring="roc_auc", n_jobs=1, error_score="raise")
        scores[name] = {"mean_roc_auc": float(folds.mean()), "std_roc_auc": float(folds.std()), "folds": folds.tolist()}
    winner = max(scores, key=lambda name: scores[name]["mean_roc_auc"])
    model = pipeline(candidates[winner]).fit(X.iloc[train], y.iloc[train])
    baseline = pipeline(DummyClassifier(strategy="prior")).fit(X.iloc[train], y.iloc[train])
    prob = model.predict_proba(X.iloc[holdout])[:, 1]
    pred = (prob >= 0.5).astype(int)
    truth = y.iloc[holdout].to_numpy()
    importance = permutation_importance(model, X.iloc[holdout], truth,
        scoring="roc_auc", n_repeats=10, random_state=seed, n_jobs=1)
    report = {
        "scope": "retrospective educational classification of historical labels; not creditworthiness",
        "seed": seed, "threshold": 0.5, "train_rows": len(train), "holdout_rows": len(holdout),
        "selected_model": winner, "cv": scores,
        "holdout": metrics(truth, prob),
        "baseline_holdout": metrics(truth, baseline.predict_proba(X.iloc[holdout])[:, 1]),
        "permutation_importance": {name: {"mean_auc_drop": float(mean), "std": float(std)}
            for name, mean, std in zip(FEATURES, importance.importances_mean, importance.importances_std)},
        "fairness": {name: fairness(data.iloc[holdout][name], truth, pred) for name in AUDIT},
    }
    return report, train, holdout

def run(csv_path, output, seed=SEED):
    raw = Path(csv_path).read_bytes()
    frame = pd.read_csv(BytesIO(raw))
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new output directory.")
    report, _, _ = evaluate(frame, seed)
    manifest = {
        "dataset_sha256": hashlib.sha256(raw).hexdigest(), "rows": len(frame),
        "predictors": FEATURES, "audit_only": AUDIT, "target": TARGET,
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "sklearn": sklearn.__version__,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="train.csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output, args.seed), indent=2, allow_nan=False))
