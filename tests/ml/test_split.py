import pandas as pd
import pytest

from src.preprocess import TARGET_COL, split_data, split_three_way


@pytest.fixture
def df():
    n = 1000
    return pd.DataFrame({
        "tenure": range(n),
        "MonthlyCharges": [20.0 + (i % 50) for i in range(n)],
        TARGET_COL: [1 if i % 4 == 0 else 0 for i in range(n)],  # 25 % de churn
    })


def test_no_overlap_and_full_coverage(df):
    train, test, ct = split_three_way(df, 0.2, 0.15, 42)
    idx = [set(x.index) for x in (train, test, ct)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    assert len(train) + len(test) + len(ct) == len(df)


def test_stratified_churn_rate(df):
    for part in split_three_way(df, 0.2, 0.15, 42):
        assert abs(part[TARGET_COL].mean() - df[TARGET_COL].mean()) < 0.02


def test_deterministic(df):
    a = split_three_way(df, 0.2, 0.15, 42)
    b = split_three_way(df, 0.2, 0.15, 42)
    for x, y in zip(a, b):
        assert list(x.index) == list(y.index)


def test_test_set_identical_to_baseline_split(df):
    _, X_test, _, _ = split_data(df, test_size=0.2, random_state=42)
    _, test, _ = split_three_way(df, 0.2, 0.15, 42)
    assert set(X_test.index) == set(test.index)


def test_ct_reserve_zero_gives_empty_lot(df):
    train, test, ct = split_three_way(df, 0.2, 0.0, 42)
    assert len(ct) == 0 and len(train) + len(test) == len(df)
