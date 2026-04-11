# diabetes-prediction-ml

A complete machine learning portfolio project for diabetes prediction using scikit-learn.

This repository is designed to be understandable for beginners, useful for hiring managers, and practical enough to run end to end. It covers the full workflow: problem framing, environment setup, data expectations, preprocessing, training, evaluation, model saving, inference, optional Streamlit app, testing, and project presentation.

## 1. Project goal

The purpose of this project is to predict whether a patient is likely to have diabetes based on clinical features such as glucose level, BMI, age, insulin, pregnancies, and related health indicators.

This project helps demonstrate:
- supervised machine learning for binary classification
- data cleaning and preprocessing
- class imbalance awareness
- model training and comparison
- evaluation using healthcare-relevant metrics
- reproducible project structure
- deployment readiness for a portfolio

## 2. What this project teaches

By completing this project, you will learn how to:
- structure a real machine learning repository
- prepare a tabular healthcare dataset for modeling
- split data correctly into train and test sets
- build preprocessing and modeling pipelines with scikit-learn
- compare baseline and stronger models
- interpret accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix
- save a trained model and reuse it for predictions
- communicate project value clearly on GitHub

## 3. Recommended dataset format

This repository expects a CSV file such as `data/diabetes.csv` with one binary target column named `Outcome`.

Typical feature columns may include:
- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age
- Outcome

Expected target values:
- `0` = no diabetes
- `1` = diabetes

Important:
- Keep the target column name as `Outcome`
- Keep all feature columns numeric for this starter version
- If your dataset has different column names, update `src/config.py`

## 4. Repository structure

```text
 diabetes-prediction-ml/
 ├── data/
 │   ├── README.md
 │   └── diabetes.csv                 # add your dataset here
 ├── docs/
 │   └── project-walkthrough.md
 ├── models/
 │   ├── model.joblib                # generated after training
 │   └── metrics.json                # generated after training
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

## 5. End-to-end workflow

### Step 1: Clone the repository

```bash
git clone https://github.com/AshishYadav165/diabetes-prediction-ml.git
cd diabetes-prediction-ml
```

### Step 2: Create a virtual environment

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

### Step 3: Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Add your dataset

Place your CSV file here:

```text
data/diabetes.csv
```

### Step 5: Train the model

```bash
python -m src.train
```

This will:
- load the dataset
- split data into train and test sets
- build preprocessing pipelines
- train multiple models
- select the best model based on ROC-AUC
- save the trained model to `models/model.joblib`
- save evaluation metrics to `models/metrics.json`

### Step 6: Evaluate the model

```bash
python -m src.evaluate
```

This prints the saved metrics in a cleaner format.

### Step 7: Run a sample prediction

```bash
python -m src.predict
```

### Step 8: Launch the optional web app

```bash
streamlit run app.py
```

## 6. How the pipeline works

The training pipeline includes:
- missing value handling using median imputation
- feature scaling using `StandardScaler`
- model training using scikit-learn pipelines
- automatic comparison of several classification models

Included starter models:
- Logistic Regression
- Random Forest
- Gradient Boosting

Why these models:
- Logistic Regression is simple, interpretable, and a strong baseline
- Random Forest captures non-linear relationships well
- Gradient Boosting often performs strongly on structured tabular data

## 7. Metrics you should understand

### Accuracy
How often the model predicts correctly overall.

### Precision
Of all positive predictions, how many were actually positive.

### Recall
Of all actual positive cases, how many the model correctly found.

### F1-score
A balance between precision and recall.

### ROC-AUC
Measures how well the model separates the two classes across thresholds.

### Confusion matrix
Shows true positives, true negatives, false positives, and false negatives.

For healthcare-related screening problems, recall is often especially important because missing a positive case can be costly.

## 8. Example commands

Train:

```bash
python -m src.train
```

Evaluate:

```bash
python -m src.evaluate
```

Predict:

```bash
python -m src.predict
```

App:

```bash
streamlit run app.py
```

## 9. Expected input format for predictions

The prediction script uses one sample patient record like this:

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

You can modify the values inside `src/predict.py` or enter them through the Streamlit app.

## 10. What to include in your GitHub portfolio description

Use language like this:

> Built an end-to-end machine learning pipeline for diabetes risk prediction using scikit-learn. Designed a reproducible workflow covering data ingestion, preprocessing, model comparison, evaluation, model persistence, and an optional Streamlit interface for interactive prediction.

## 11. Suggested README screenshots

To strengthen the portfolio value, add screenshots of:
- terminal output after training
- metrics saved in JSON
- Streamlit app home page
- sample prediction result

Store them in a future `assets/` folder and link them in the README.

## 12. Common issues and fixes

### Problem: `FileNotFoundError: data/diabetes.csv`
Fix: Make sure your CSV file is placed in the `data/` folder and named correctly.

### Problem: `No module named sklearn`
Fix: Install dependencies again using `pip install -r requirements.txt`.

### Problem: Column mismatch error
Fix: Verify that your CSV columns match the feature list in `src/config.py`.

### Problem: Model file not found during prediction
Fix: Run training first using `python -m src.train`.

## 13. Responsible use note

This project is for education and portfolio demonstration only. It is not a clinical diagnostic tool and should not be used for medical decision-making.

## 14. Next improvements

Once the core project is working, you can extend it with:
- hyperparameter tuning using `GridSearchCV` or `RandomizedSearchCV`
- SHAP explanations
- threshold tuning for better recall
- model monitoring
- Docker support
- CI using GitHub Actions
- FastAPI deployment
- unit tests for preprocessing and inference

## 15. How to push your updated repo to GitHub

```bash
git add .
git commit -m "Complete diabetes prediction ML project"
git push origin main
```

## 16. Final checklist

Before publishing, make sure all of these are done:
- dataset placed in `data/diabetes.csv`
- code runs without errors
- model saves correctly
- prediction script works
- README is updated
- screenshots added if possible
- `.gitignore` excludes environment files and model artifacts if needed
- no sensitive data included

## 17. Resume-ready project summary

Diabetes Prediction ML Project: Built a binary classification workflow in Python using scikit-learn to predict diabetes risk from clinical variables. Implemented data preprocessing, model comparison, performance evaluation, model serialization, and an interactive prediction interface to demonstrate practical machine learning development for healthcare-oriented tabular data.
