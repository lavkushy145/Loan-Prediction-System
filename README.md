# Loan Eligibility Prediction | Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

An academic semester-five project-based learning (PBL) prototype for binary loan eligibility classification using tabular data. It combines exploratory analysis, classifier comparison and a Streamlit interface.

**Research and educational demonstration only — not a real lending decision system.**

## Technical implementation

- Python, pandas and NumPy for tabular analysis.
- Matplotlib and Seaborn for exploratory visualization.
- scikit-learn classifiers, including Logistic Regression, Decision Tree, SVM, KNN, Naive Bayes, LDA and Random Forest in the analysis notebook.
- The notebook fits Logistic Regression and saves it using pickle; the Streamlit application loads the model artifact.
- Evaluation code includes accuracy, confusion matrix and classification report.

```mermaid
flowchart LR
    A[Training CSV] --> B[Analysis notebook]
    B --> C[Classifier evaluation]
    C --> D[Serialized logistic regression]
    D --> E[Streamlit demo]
```

## Project structure

```text
Loan-Prediction-System/
  LP_analysis.ipynb    # EDA, modeling and evaluation
  LP_streamlit.py      # Interactive inference demonstration
  Model/ML_Model.pkl   # Existing serialized model
  train.csv            # Training dataset
  test.csv             # Test dataset
  bank.jpg             # Interface asset
```

## Run locally

The original project documents Python 3.10.3. Use a separate environment with compatible package versions; exact versions are not recorded.

```bash
git clone https://github.com/lavkushy145/Loan-Prediction-System.git
cd Loan-Prediction-System
python -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy scikit-learn streamlit pillow matplotlib seaborn jupyter
python -m streamlit run LP_streamlit.py
```

On Windows use `.venv\Scripts\activate`. Run from the project root. The notebook contains a machine-specific working-directory path which must be removed or adapted before rerunning.

**Model artifact warning:** pickle can execute arbitrary code during deserialization. Load only trusted, verified artifacts; otherwise review and retrain the model locally. Package-version mismatches may prevent loading.

## Evaluation and responsible use

No new model metrics are reported here because the original experiment has not been independently rerun. Further work should validate preprocessing, feature order, category mapping, loan-term units and the meaning of the credit-history field before reporting results.

The prototype uses demographic attributes and requests account number and name. Do not enter real personal or financial information. Any real lending application would require separate fairness, privacy, security and regulatory review. The interface output is a model demonstration, not a bank approval or rejection.

## Engineering roadmap

- [ ] Replace machine-specific paths with repository-relative paths.
- [ ] Pin dependencies and implement a single preprocessing/model pipeline.
- [ ] Add stratified evaluation, precision, recall, F1 and calibration checks.
- [ ] Verify training/inference feature parity and remove unnecessary personal inputs.
- [ ] Add automated tests and a reproducible training command.
- [ ] Document dataset provenance and licensing.

## Original application screenshots

![Screenshot (44)](https://user-images.githubusercontent.com/111149835/209828599-a5b4bf79-628e-4f79-9647-19fe0bdc1681.png)

![Screenshot (45)](https://user-images.githubusercontent.com/111149835/209828668-ddda61c5-a60b-40fd-a07c-862e7c203901.png)
