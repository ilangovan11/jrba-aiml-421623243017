"""Focused Task 2 checks for the churn modelling workflow."""
import pandas as pd
from sklearn.linear_model import LogisticRegression

from prep import clean_customers, load_raw
from train import (
    DATA_PATH,
    FEATURES,
    TARGET,
    build_pipeline,
    evaluate,
    group_report,
    split_data,
)


def _clean():
    return clean_customers(load_raw(DATA_PATH))


def test_split_is_stratified_and_has_expected_sizes():
    df = _clean()
    X_train, X_test, y_train, y_test = split_data(df)
    assert len(X_train) == 450
    assert len(X_test) == 150
    assert X_train.columns.tolist() == FEATURES
    assert y_train.name == TARGET
    assert abs(y_train.mean() - y_test.mean()) < 0.02


def test_pipeline_fits_and_predicts_with_missing_numeric_values():
    df = _clean()
    X_train, X_test, y_train, _ = split_data(df)
    pipe = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
    pipe.fit(X_train, y_train)
    predictions = pipe.predict(X_test)
    assert len(predictions) == len(X_test)
    assert set(predictions).issubset({0, 1})


def test_evaluate_returns_required_metrics_and_confusion_shape():
    df = _clean()
    X_train, X_test, y_train, y_test = split_data(df)
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(X_train, y_train)
    result = evaluate(pipe, X_test, y_test)
    assert set(result) == {"accuracy", "precision", "recall", "f1", "confusion"}
    assert len(result["confusion"]) == 2
    assert all(len(row) == 2 for row in result["confusion"])
    assert all(isinstance(result[k], float) for k in ("accuracy", "precision", "recall", "f1"))


def test_group_report_is_alphabetical_and_handles_no_actual_churners():
    y_true = pd.Series([0, 0, 1, 1, 0], index=[10, 11, 12, 13, 14])
    y_pred = [0, 1, 1, 0, 0]
    groups = pd.Series(["Urban", "Rural", "Urban", "Rural", "Rural"], index=y_true.index)
    report = group_report(y_true, y_pred, groups)
    assert report.index.tolist() == ["Rural", "Urban"]
    assert report.loc["Rural", "recall"] == 0.0
    assert report.loc["Urban", "recall"] == 1.0
