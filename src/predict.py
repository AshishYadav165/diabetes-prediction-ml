import joblib
import pandas as pd

from .config import FEATURE_COLUMNS, MODEL_PATH


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python -m src.train` first.")

    model = joblib.load(MODEL_PATH)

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

    X_new = pd.DataFrame([sample], columns=FEATURE_COLUMNS)
    prediction = int(model.predict(X_new)[0])
    probability = float(model.predict_proba(X_new)[0][1])

    print("Sample input:")
    print(X_new.to_string(index=False))
    print(f"Predicted class: {prediction}")
    print(f"Predicted probability of diabetes: {probability:.4f}")


if __name__ == "__main__":
    main()
