"""Aggregate-only educational dashboard; no individual applicant inference."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Responsible ML Audit", layout="wide")
st.title("Loan Classification | Responsible ML Audit")
st.warning("Historical-label research only. Not a creditworthiness assessment or loan approval system.")
path = Path("audit_runs/local/report.json")
if not path.is_file():
    st.info("Generate the aggregate report: python loan_audit.py --output audit_runs/local")
    st.stop()
try:
    report = json.loads(path.read_text())
except (OSError, ValueError):
    st.error("Report unavailable or invalid.")
    st.stop()

st.caption(f"Training: {report['train_rows']} | Holdout: {report['holdout_rows']} | Seed: {report['seed']}")
st.write("Selected by training-only cross-validation:", report["selected_model"])
a, b, c = st.columns(3)
a.metric("ROC-AUC", f"{report['holdout']['roc_auc']:.3f}")
b.metric("Balanced accuracy", f"{report['holdout']['balanced_accuracy']:.3f}")
c.metric("Brier score", f"{report['holdout']['brier']:.3f}")
st.subheader("Model selection: training CV")
st.dataframe(pd.DataFrame(report["cv"]).T[["mean_roc_auc", "std_roc_auc"]])
st.subheader("Independent holdout")
st.dataframe(pd.DataFrame({
    "Selected": {k:v for k,v in report["holdout"].items() if k != "confusion_matrix"},
    "Baseline": {k:v for k,v in report["baseline_holdout"].items() if k != "confusion_matrix"},
}))
st.write("Confusion matrix (historical negative/positive labels)")
st.dataframe(pd.DataFrame(report["holdout"]["confusion_matrix"], index=["Actual N", "Actual Y"], columns=["Predicted N", "Predicted Y"]))
st.subheader("Global explainability")
st.bar_chart(pd.DataFrame(report["permutation_importance"]).T["mean_auc_drop"])
st.caption("Permutation importance measures changes in holdout ROC-AUC; it is not causal or an individual explanation.")
st.subheader("Group-wise fairness audit")
for attribute, audit in report["fairness"].items():
    st.markdown("**" + attribute + "**")
    st.dataframe(pd.DataFrame(audit["groups"]).T)
    st.write(audit["gaps"])
st.caption("Rates are suppressed for groups below 20 records or conditional denominators below 10. Gaps are descriptive, not proof of fairness. Historical labels may encode discrimination.")
