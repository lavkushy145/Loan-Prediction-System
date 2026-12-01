import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from loan_audit import FEATURES, AUDIT, TARGET, evaluate, fairness, validate, run

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def data():
    return pd.read_csv(ROOT / "train.csv")

def test_excluded_predictors():
    assert not set(FEATURES) & set(AUDIT + [TARGET, "Loan_ID", "Education", "Dependents", "Property_Area"])

def test_evaluation(data):
    report, tr, te = evaluate(data)
    assert len(tr) + len(te) == len(data)
    assert not set(tr) & set(te)
    assert report["selected_model"] == max(report["cv"], key=lambda k: report["cv"][k]["mean_roc_auc"])
    assert 0 <= report["holdout"]["roc_auc"] <= 1
    assert sum(map(sum, report["holdout"]["confusion_matrix"])) == len(te)
    assert set(report["permutation_importance"]) == set(FEATURES)

def test_holdout_predictors_do_not_change_selection(data):
    report, _, te = evaluate(data)
    modified = data.copy()
    modified.loc[te, "ApplicantIncome"] += 1000000
    replay, _, new_te = evaluate(modified)
    np.testing.assert_array_equal(te, new_te)
    assert report["cv"] == replay["cv"]
    assert report["selected_model"] == replay["selected_model"]

def test_audit_attribute_does_not_change_scores(data):
    original, _, _ = evaluate(data)
    modified = data.copy()
    modified["Gender"] = "Altered"
    modified["Married"] = "Altered"
    replay, _, _ = evaluate(modified)
    assert original["holdout"] == replay["holdout"]
    assert original["cv"] == replay["cv"]

def test_fairness_suppression():
    groups = ["A"] * 20 + ["B"] * 5
    y = [1] * 10 + [0] * 10 + [1] * 5
    pred = [1] * 20 + [0] * 5
    result = fairness(groups, y, pred)
    assert result["groups"]["A"]["true_positive_rate"] == 1
    assert result["groups"]["B"]["predicted_positive_rate"] is None
    assert result["gaps"]["predicted_positive_rate_gap"] is None

@pytest.mark.parametrize("problem", ["duplicate", "label", "credit", "negative", "missing"])
def test_validation(data, problem):
    if problem == "duplicate":
        data.loc[1, "Loan_ID"] = data.loc[0, "Loan_ID"]
    elif problem == "label":
        data.loc[0, TARGET] = "Unknown"
    elif problem == "credit":
        data.loc[0, "Credit_History"] = 3
    elif problem == "negative":
        data.loc[0, "LoanAmount"] = -1
    else:
        data = data.drop(columns=[TARGET])
    with pytest.raises(ValueError):
        validate(data)

def test_report_outputs(tmp_path):
    output = tmp_path / "run"
    run(ROOT / "train.csv", output)
    assert set(p.name for p in output.iterdir()) == {"report.json", "manifest.json"}
    assert json.loads((output / "manifest.json").read_text())["rows"] == 614
    with pytest.raises(FileExistsError):
        run(ROOT / "train.csv", output)
