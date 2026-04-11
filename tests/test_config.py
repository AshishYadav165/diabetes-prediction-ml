from src.config import FEATURE_COLUMNS, TARGET_COLUMN


def test_target_column_name() -> None:
    assert TARGET_COLUMN == "Outcome"


def test_feature_column_count() -> None:
    assert len(FEATURE_COLUMNS) == 8
