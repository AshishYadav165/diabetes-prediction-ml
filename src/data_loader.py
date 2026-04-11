import pandas as pd

from .config import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN


def load_data() -> pd.DataFrame:
    """Load dataset from the expected path."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Add your CSV file to data/diabetes.csv"
        )
    df = pd.read_csv(DATA_PATH)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[required].copy()
