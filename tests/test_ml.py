import pytest
import ml_utils


def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(
        ["Yes", " no ", "YES", "No"]
    ) == [1, 0, 1, 0]


def test_encode_labels_rejects_unknown_answer():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])

def test_split_and_scale_fits_scaler_on_training_data_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    a, b, c, d, scaler = ml_utils.split_and_scale(X, y)

    assert len(a) == 30
    assert len(b) == 10
    assert sum(d) == 3

    # Training data transformed by its own fitted scaler must have mean zero.
    assert all(abs(value) < 1e-9 for value in a.mean(axis=0))

def test_threshold_equal_to_boundary_counts_as_churn():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]

def test_confusion_counts_orders_tn_fp_fn_tp():
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_pred = [0, 1, 1, 1, 0, 0, 1, 1]

    assert ml_utils.confusion_counts(y_true, y_pred) == (1, 3, 2, 2)

def test_precision_recall_handles_zero_denominators():
    assert ml_utils.precision_recall([0, 1], [0, 0]) == (0.0, 0.0)
    assert ml_utils.precision_recall([0, 0], [0, 0]) == (0.0, 0.0)


def test_precision_recall_calculates_normal_values():
    assert ml_utils.precision_recall(
        [1, 1, 0, 0],
        [1, 0, 1, 0]
    ) == (0.5, 0.5)

def test_f1_uses_harmonic_mean():
    assert ml_utils.f1(0.75, 0.5) == 0.6


def test_f1_handles_zero_values():
    assert ml_utils.f1(0.0, 0.0) == 0.0
    assert ml_utils.f1(0.0, 0.8) == 0.0