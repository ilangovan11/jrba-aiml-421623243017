import pandas as pd
import pytest

import prep


def test_clean_customers_returns_600_rows():
    raw = prep.load_raw("data/customers.csv")
    clean = prep.clean_customers(raw)

    assert len(clean) == 600
    assert list(clean.columns) == prep.EXPECTED_COLUMNS


def test_clean_customers_does_not_modify_raw_data():
    raw = prep.load_raw("data/customers.csv")
    original = raw.copy(deep=True)

    prep.clean_customers(raw)

    pd.testing.assert_frame_equal(raw, original)


def test_load_raw_preserves_empty_values_as_strings(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "customer_id,area\nC001,North\nC002,\n",
        encoding="utf-8"
    )

    result = prep.load_raw(csv_file)

    assert result.loc[1, "area"] == ""
    assert isinstance(result.loc[1, "area"], str)


def test_clean_customers_rejects_missing_required_column():
    raw = pd.DataFrame({"customer_id": ["C001"]})

    with pytest.raises(ValueError, match="Missing required columns"):
        prep.clean_customers(raw)