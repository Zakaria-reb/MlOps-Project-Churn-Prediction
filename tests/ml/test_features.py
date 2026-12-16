from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.features import build_pipeline, get_feature_names
from src.preprocess import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL


def test_pipelines_do_not_share_preprocessor():
    p1 = build_pipeline(LogisticRegression())
    p2 = build_pipeline(RandomForestClassifier())
    assert p1.named_steps["preprocessor"] is not p2.named_steps["preprocessor"]


def test_target_and_id_never_used_as_features():
    features = set(NUMERIC_COLS + CATEGORICAL_COLS + get_feature_names())
    assert TARGET_COL not in features
    assert "customerID" not in features
