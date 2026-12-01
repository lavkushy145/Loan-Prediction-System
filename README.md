# Loan Classification | Responsible AI & MLOps Audit

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Classification-F7931E?logo=scikitlearn&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-Audit_Dashboard-FF4B4B?logo=streamlit&logoColor=white)

An educational, offline retrospective audit of historical loan-status labels. Originally a semester-five PBL project, this revision demonstrates reproducible classification evaluation, global explainability, subgroup disparity analysis and continuous integration.

**Not a creditworthiness assessment, underwriting service or loan approval system. Do not use it to make decisions about real applicants.**

## Dataset and methodology

The existing `train.csv` contains 614 labelled records (422 Y, 192 N); `test.csv` contains 367 unlabelled records and is excluded from training, preprocessing and evaluation. The dataset's provenance, units, label semantics and reuse rights need independent verification. Historical approval labels are not observed repayment outcomes.

| Component | Implementation |
| --- | --- |
| Predictors | ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History |
| Audit-only attributes | Gender, Married |
| Excluded | Loan_ID, other demographic/context fields and the target |
| Target | Historical Loan_Status (Y/N) |
| Evaluation | Stratified 75/25 split; seed 42 |
| Model selection | Five-fold stratified training-only CV by ROC-AUC |
| Models | Prior baseline, balanced logistic regression, balanced random forest |
| Preprocessing | Fold-local median/mode imputation and scaling |
| Holdout metrics | Accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, average precision, Brier score and confusion matrix |
| Explainability | Global permutation importance, 10 repeats, held-out ROC-AUC drop |
| Fairness | Aggregate predicted positive rate, TPR, FPR and observed historical positive rate by audit group |

```mermaid
flowchart TD
  A[Historical labelled data] --> B[Schema validation]
  B --> C[Stratified split]
  C --> D[Training-only CV]
  D --> E[Select and refit classifier]
  C --> F[Holdout]
  E --> G[Aggregate evaluation]
  F --> G
  G --> H[Global permutation importance]
  G --> I[Group disparity audit]
  H --> J[JSON report and dashboard]
  I --> J
```

## Fairness and explainability limitations

- Removing demographic predictors is not sufficient to guarantee fairness; remaining variables may proxy protected attributes.
- Group rates are suppressed for groups with fewer than 20 holdout records. TPR/FPR additionally require at least 10 relevant observations. Gaps are calculated only when at least two rates are reportable.
- The audit is descriptive, has no statistical confidence intervals, and is not a legal or fairness certification. Small and intersectional groups cannot be reliably assessed here.
- Threshold 0.5 is fixed solely for retrospective metric computation; no threshold is optimized for actual lending.
- Permutation importance is a global model diagnostic, not causal evidence or an individual explanation.
- Brier score measures probability error against historical labels; it does not establish calibrated repayment risk.
- A holdout from previously studied historical data is not independent external validation. Unique record IDs do not establish unique borrowers.
- No trained model artifact, individual prediction endpoint or applicant scoring UI is produced. Only aggregate reports are exported.

## Run locally

Python 3.11 is the configured CI environment. Direct dependency versions are pinned.

```bash
git clone https://github.com/lavkushy145/Loan-Prediction-System.git
cd Loan-Prediction-System
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python loan_audit.py --output audit_runs/local
python -m streamlit run LP_streamlit.py
```

On Windows activate with `.venv\Scripts\activate`. Choose a new output directory for subsequent runs; the dashboard reads `audit_runs/local/report.json` by default.

## Experiment outputs

- `report.json`: aggregate CV, holdout, baseline, permutation importance and group audit metrics.
- `manifest.json`: input SHA-256, feature contract, dataset size and software versions.

No new metrics are hardcoded. GitHub Actions runs tests, the full labelled-data audit and a dashboard smoke test, then uploads the aggregate report files.

## Repository structure

- `loan_audit.py`: offline classification evaluation and report CLI.
- `LP_streamlit.py`: aggregate-only responsible ML dashboard.
- `tests/test_loan_audit.py`: evaluation, validation, attribute isolation and report tests.
- `.github/workflows/ci.yml`: automated quality workflow.
- `requirements*.txt`: runtime and testing dependencies.

The original notebook, CSVs and legacy pickle remain for historical reference. The revised code never deserializes the legacy pickle or requests a name, account number or applicant details. Do not run legacy scoring code on real applicants. SHAP/LIME, formal fairness mitigation, full dependency locking and production deployment are not implemented or claimed.
