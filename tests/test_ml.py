import pytest
import ml_utils


def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(
        ["Yes", " no ", "YES", "No"]
    ) == [1, 0, 1, 0]


def test_encode_labels_rejects_unknown_answer():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])