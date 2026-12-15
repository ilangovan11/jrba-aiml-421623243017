"""Clean Malligai Fibernet customer data and generate EDA charts."""
# AI-assisted implementation: validated against the assessment check-yourself values.
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

EXPECTED_COLUMNS = [
    "customer_id", "area", "area_type", "plan", "monthly_fee",
    "tenure_months", "avg_speed_mbps", "outages_last_3m",
    "support_calls_last_3m", "late_payments_last_6m", "payment_mode",
    "final_bill_raised", "churned",
]


def load_raw(path):
    """Read every CSV value as text, preserving empty strings."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _clean_with_audit(raw):
    """Apply R1-R8 and return the cleaned copy plus row-removal counts."""
    missing = [c for c in EXPECTED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    clean = raw.copy(deep=True)

    # R1: trim whitespace from every value.
    for column in clean.columns:
        clean[column] = clean[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    # R2: title-case plan and area_type.
    clean["plan"] = clean["plan"].str.title()
    clean["area_type"] = clean["area_type"].str.title()

    # R3: remove Rs and commas, then convert monthly fees to whole numbers.
    fee = clean["monthly_fee"].str.replace(r"(?i)rs\s*", "", regex=True)
    fee = fee.str.replace(",", "", regex=False)
    clean["monthly_fee"] = pd.to_numeric(fee, errors="raise").astype("int64")

    removed = {}

    # R4: encode known churn outcomes; discard unknown outcomes.
    churn = clean["churned"].str.casefold()
    valid = churn.isin(["yes", "no"])
    removed["R4"] = int((~valid).sum())
    clean = clean.loc[valid].copy()
    clean["churned"] = churn.loc[valid].map({"yes": 1, "no": 0}).astype("int64")

    # R5: keep the first row for each customer_id.
    duplicate = clean["customer_id"].duplicated(keep="first")
    removed["R5"] = int(duplicate.sum())
    clean = clean.loc[~duplicate].copy()

    # R6: tenure must be a whole number of at least one month.
    tenure = pd.to_numeric(clean["tenure_months"], errors="coerce")
    valid_tenure = tenure.notna() & (tenure >= 1) & (tenure % 1 == 0)
    removed["R6"] = int((~valid_tenure).sum())
    clean = clean.loc[valid_tenure].copy()
    clean["tenure_months"] = tenure.loc[valid_tenure].astype("int64")

    # R7: convert speed to numeric; missing values remain NaN.
    clean["avg_speed_mbps"] = pd.to_numeric(clean["avg_speed_mbps"], errors="coerce")

    # R8: count fields become integers; preserve original column order.
    count_columns = ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]
    for column in count_columns:
        clean[column] = pd.to_numeric(clean[column], errors="raise").astype("int64")

    return clean.loc[:, EXPECTED_COLUMNS].reset_index(drop=True), removed


def clean_customers(raw):
    """Return a new cleaned DataFrame without modifying raw."""
    clean, _ = _clean_with_audit(raw)
    return clean


def churn_rate_by(df, column):
    """Churn percentage per category, rounded to one decimal and sorted."""
    rates = df.groupby(column, dropna=False)["churned"].mean().mul(100).round(1)
    return rates.sort_index()


def _save_eda(clean, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    churn_rate_by(clean, "payment_mode").plot(kind="bar", ax=axes[0])
    axes[0].set(title="Churn rate by payment mode", xlabel="Payment mode", ylabel="Churn rate (%)")
    axes[0].tick_params(axis="x", rotation=0)
    churn_rate_by(clean, "support_calls_last_3m").plot(kind="bar", ax=axes[1])
    axes[1].set(title="Churn rate by support calls", xlabel="Support calls in last 3 months", ylabel="Churn rate (%)")
    axes[1].tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_extra_chart(clean, path):
    """Save an additional report chart: churn rate by subscription plan."""
    rates = churn_rate_by(clean, "plan")
    ax = rates.plot(kind="bar", figsize=(7, 4))
    ax.set(title="Churn rate by subscription plan", xlabel="Plan", ylabel="Churn rate (%)")
    ax.tick_params(axis="x", rotation=0)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    source = Path(args[0]) if args else Path("data/customers.csv")
    raw = load_raw(source)
    clean, _ = _clean_with_audit(raw)
    out = Path("out")
    out.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out / "customers_clean.csv", index=False)
    _save_eda(clean, out / "eda.png")
    _save_extra_chart(clean, out / "churn_by_plan.png")
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {int(clean['avg_speed_mbps'].isna().sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
