# Diabetes Prediction ML

An end-to-end machine learning project for diabetes prediction using scikit-learn.

This repository demonstrates a complete binary classification workflow for structured clinical data, including data preparation, preprocessing, model training, evaluation, model persistence, inference, testing, and an optional Streamlit application.

## Project goal

The goal of this project is to predict whether a patient is likely to have diabetes based on clinical variables such as glucose level, BMI, age, insulin, pregnancies, and related health indicators.

This project demonstrates:

- supervised machine learning for binary classification
- data cleaning and preprocessing
- model training and comparison
- evaluation using relevant classification metrics
- reproducible project structure
- portfolio-ready machine learning development

## Recommended dataset format

This repository expects a CSV file at:

```bash
data/diabetes.csv

The dataset should include one binary target column named Outcome.

Typical feature columns:

Pregnancies
Glucose
BloodPressure
SkinThickness
Insulin
BMI
DiabetesPedigreeFunction
Age
Outcome

Expected target values:

0 = no diabetes
1 = diabetes

Important notes:

keep the target column name as Outcome
keep all feature columns numeric for this starter version
if your dataset uses different column names, update src/config.py
Repository structure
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
End-to-end workflow
1. Clone the repository
git clone https://github.com/AshishYadav165/diabetes-prediction-ml.git
cd diabetes-prediction-ml
2. Create a virtual environment

On macOS or Linux:

python3 -m venv .venv
source .venv/bin/activate

On Windows:

python -m venv .venv
.venv\Scripts\activate
3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
4. Add your dataset

Place your CSV file here:

data/diabetes.csv
5. Train the model
python -m src.train

This step will:

load the dataset
split data into training and test sets
build preprocessing pipelines
train multiple models
select the best model based on ROC-AUC
save the trained model to models/model.joblib
save evaluation metrics to models/metrics.json
6. Evaluate the model
python -m src.evaluate
7. Run a sample prediction
python -m src.predict
8. Launch the optional web app
streamlit run app.py
How the pipeline works

The training pipeline includes:

missing value handling using median imputation
feature scaling using StandardScaler
model training using scikit-learn pipelines
automatic comparison of several classification models

Included starter models:

Logistic Regression
Random Forest
Gradient Boosting

Why these models were selected:

Logistic Regression provides a simple and interpretable baseline
Random Forest captures non-linear relationships effectively
Gradient Boosting often performs well on structured tabular data
Metrics

Accuracy
How often the model predicts correctly overall.

Precision
Of all positive predictions, how many were actually positive.

Recall
Of all actual positive cases, how many the model correctly identified.

F1-score
A balance between precision and recall.

ROC-AUC
Measures how well the model separates the two classes across thresholds.

Confusion matrix
Shows true positives, true negatives, false positives, and false negatives.

For healthcare-related screening problems, recall is often especially important because missing a positive case can be costly.

Example commands

Train:

python -m src.train

Evaluate:

python -m src.evaluate

Predict:

python -m src.predict

Run the app:

streamlit run app.py
Expected input format for predictions

The prediction script uses a sample patient record like this:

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

You can modify these values in src/predict.py or enter them through the Streamlit app.

Common issues and fixes

Problem: FileNotFoundError: data/diabetes.csv
Fix: Make sure your CSV file is placed in the data/ folder and named correctly.

Problem: No module named sklearn
Fix: Reinstall dependencies using:

pip install -r requirements.txt

Problem: Column mismatch error
Fix: Verify that your CSV columns match the feature list in src/config.py.

Problem: Model file not found during prediction
Fix: Run training first using:

python -m src.train
Responsible use note

This project is intended for education and portfolio demonstration only. It is not a clinical diagnostic tool and should not be used for medical decision-making.

Next improvements

Once the core project is working, it can be extended with:

hyperparameter tuning using GridSearchCV or RandomizedSearchCV
SHAP explanations
threshold tuning for improved recall
model monitoring
Docker support
CI with GitHub Actions
FastAPI deployment
expanded unit tests for preprocessing and inference
Project summary

This project demonstrates an end-to-end machine learning workflow for diabetes prediction using Python and scikit-learn. It includes structured data preprocessing, model comparison, evaluation, model persistence, and an optional Streamlit interface for interactive prediction.

Model performance

The best-performing model in this project was Gradient Boosting.

Evaluation results on the test set:

Accuracy: 0.7532
Precision: 0.6667
Recall: 0.5926
F1-score: 0.6275
ROC-AUC: 0.8393

Confusion matrix:

[[84, 16],
 [22, 32]]

These results show reasonable discrimination performance for a starter tabular classification project. ROC-AUC was the strongest metric, while recall indicates there is still room to improve sensitivity for positive diabetes cases.