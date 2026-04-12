# Diabetes Prediction ML

An end-to-end machine learning project for diabetes prediction using scikit-learn.

This repository presents a complete binary classification workflow for structured clinical data, including dataset preparation, preprocessing, model training, evaluation, model persistence, inference, and an optional Streamlit application for interactive prediction.

## Overview

The objective of this project is to predict whether a patient is likely to have diabetes based on routine clinical variables such as glucose level, BMI, age, insulin, pregnancies, and related health indicators.

This project demonstrates:

- supervised machine learning for binary classification
- tabular data preparation and preprocessing
- model training and comparison
- evaluation using standard classification metrics
- reproducible project structure
- portfolio-ready machine learning implementation

## Dataset requirements

This repository expects a CSV file located at:

```bash
data/diabetes.csv
```

The dataset should contain a binary target column named `Outcome`.

### Expected feature columns

- `Pregnancies`
- `Glucose`
- `BloodPressure`
- `SkinThickness`
- `Insulin`
- `BMI`
- `DiabetesPedigreeFunction`
- `Age`
- `Outcome`

### Expected target values

- `0` = no diabetes
- `1` = diabetes

### Notes

- Keep the target column name as `Outcome`
- Keep all feature columns numeric for this version of the project
- If your dataset uses different column names, update `src/config.py`

## Repository structure

```text
diabetes-prediction-ml/
├── data/
│   ├── README.md
│   └── diabetes.csv
├── docs/
│   └── project-walkthrough.md
├── models/
│   ├── model.joblib
│   └── metrics.json
├── notebooks/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── tests/
│   └── test_config.py
├── .gitignore
├── app.py
├── CONTRIBUTING.md
├── LICENSE
├── requirements.txt
└── README.md
```

## Workflow

### 1. Clone the repository

```bash
git clone https://github.com/AshishYadav165/diabetes-prediction-ml.git
cd diabetes-prediction-ml
```

### 2. Create a virtual environment

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add the dataset

Place the dataset file at:

```bash
data/diabetes.csv
```

### 5. Train the model

```bash
python -m src.train
```

This step will:

- load the dataset
- split the data into training and test sets
- build preprocessing pipelines
- train multiple models
- select the best model based on ROC-AUC
- save the trained model to `models/model.joblib`
- save evaluation metrics to `models/metrics.json`

### 6. Evaluate the model

```bash
python -m src.evaluate
```

### 7. Run a sample prediction

```bash
python -m src.predict
```

### 8. Launch the optional web app

```bash
streamlit run app.py
```

## Modeling approach

The training pipeline includes:

- missing value handling using median imputation
- feature scaling using `StandardScaler`
- model training with scikit-learn pipelines
- automatic comparison of multiple classification models

### Included baseline and candidate models

- Logistic Regression
- Random Forest
- Gradient Boosting

### Why these models were selected

- **Logistic Regression** provides a simple, interpretable baseline
- **Random Forest** captures non-linear relationships and interactions effectively
- **Gradient Boosting** often performs strongly on structured tabular datasets

## Evaluation metrics

The project reports the following metrics:

- **Accuracy**: overall proportion of correct predictions
- **Precision**: proportion of predicted positive cases that are actually positive
- **Recall**: proportion of actual positive cases that are correctly identified
- **F1-score**: harmonic mean of precision and recall
- **ROC-AUC**: ability of the model to separate the two classes across thresholds
- **Confusion matrix**: counts of true positives, true negatives, false positives, and false negatives

For healthcare-oriented screening use cases, recall is often especially important because missed positive cases can carry higher cost.

## Example commands

### Train

```bash
python -m src.train
```

### Evaluate

```bash
python -m src.evaluate
```

### Predict

```bash
python -m src.predict
```

### Run the app

```bash
streamlit run app.py
```

## Prediction input format

The prediction script uses a sample patient record with the following structure:

```python
sample = {
    "Pregnancies": 2,
    "Glucose": 138,
    "BloodPressure": 72,
    "SkinThickness": 35,
    "Insulin": 0,
    "BMI": 33.6,
    "DiabetesPedigreeFunction": 0.627,
    "Age": 47,
}
```

You can modify these values in `src/predict.py` or enter them through the Streamlit application.

## Common issues

### File not found: `data/diabetes.csv`

Make sure the dataset file is placed in the `data/` folder and named exactly `diabetes.csv`.

### `No module named sklearn`

Reinstall dependencies:

```bash
pip install -r requirements.txt
```

### Column mismatch error

Confirm that the dataset columns match the expected feature names defined in `src/config.py`.

### Model file not found during prediction

Run training first:

```bash
python -m src.train
```

## Responsible use

This project is intended for education and portfolio demonstration only. It is not a clinical diagnostic tool and should not be used for medical decision-making.

## Potential extensions

This project can be expanded with:

- hyperparameter tuning using `GridSearchCV` or `RandomizedSearchCV`
- SHAP-based model explainability
- probability threshold tuning for recall optimization
- model monitoring
- Docker support
- CI with GitHub Actions
- FastAPI deployment
- expanded unit tests for preprocessing and inference

## Project summary

This repository demonstrates an end-to-end machine learning workflow for diabetes prediction using Python and scikit-learn. It covers structured data preprocessing, model comparison, evaluation, model persistence, and interactive prediction through an optional Streamlit interface.

## Current model performance

The best-performing model in the current implementation was **Gradient Boosting**.

### Test set results

- **Accuracy:** 0.7532
- **Precision:** 0.6667
- **Recall:** 0.5926
- **F1-score:** 0.6275
- **ROC-AUC:** 0.8393

### Confusion matrix

```text
[[84, 16],
 [22, 32]]
```

These results indicate reasonable discrimination performance for a starter tabular classification project. ROC-AUC was the strongest metric, while recall suggests there is still room to improve sensitivity for positive diabetes cases.
