"""Train, compare, and audit customer-churn classifiers for Malligai Fibernet."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from prep import clean_customers, load_raw

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"
DATA_PATH = Path("data/customers.csv")
OUT_DIR = Path("out")


def split_data(df: pd.DataFrame, features=FEATURES):
    """Make the required reproducible, stratified 75/25 train/test split."""
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42,
    )


def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL) -> Pipeline:
    """Build preprocessing + estimator as one leakage-safe sklearn Pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = OneHotEncoder(handle_unknown="ignore")
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(numeric)),
            ("categorical", categorical_pipeline, list(categorical)),
        ]
    )
    return Pipeline(
        steps=[("preprocessor", preprocessor), ("model", model)]
    )


def evaluate(pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Return class-1 metrics and a [[TN, FP], [FN, TP]] confusion matrix."""
    predictions = pipe.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "precision": round(
            precision_score(y_test, predictions, pos_label=1, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, predictions, pos_label=1, zero_division=0), 3
        ),
        "f1": round(f1_score(y_test, predictions, pos_label=1, zero_division=0), 3),
        "confusion": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
    }


def group_report(
    y_true: pd.Series, y_pred, groups: pd.Series
) -> pd.DataFrame:
    """Summarize outcomes by group, sorted alphabetically by group label."""
    audit = pd.DataFrame(
        {
            "actual": pd.Series(y_true, index=y_true.index).astype(int),
            "predicted": pd.Series(y_pred, index=y_true.index).astype(int),
            "group": pd.Series(groups, index=y_true.index),
        }
    )
    rows = []
    for group_name, frame in audit.groupby("group", sort=True, dropna=False):
        actual_positive = int((frame["actual"] == 1).sum())
        true_positive = int(
            ((frame["actual"] == 1) & (frame["predicted"] == 1)).sum()
        )
        rows.append(
            {
                "group": group_name,
                "customers": int(len(frame)),
                "actual_churn_pct": round(frame["actual"].mean() * 100, 1),
                "predicted_churn_pct": round(
                    frame["predicted"].mean() * 100, 1
                ),
                "recall": round(
                    true_positive / actual_positive if actual_positive else 0.0, 3
                ),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def _operational_cost(result: dict) -> dict:
    """Estimate calls + missed-churn loss using the assessment's stated costs."""
    tn, fp, fn, tp = result["confusion"][0][0], result["confusion"][0][1], result["confusion"][1][0], result["confusion"][1][1]
    calls = fp + tp
    call_cost = calls * 50
    missed_customer_loss = fn * 8388
    return {
        "predicted_retention_calls": calls,
        "retention_call_cost_inr": call_cost,
        "missed_churn_customer_loss_inr": missed_customer_loss,
        "estimated_total_cost_inr": call_cost + missed_customer_loss,
    }


def _write_model_card(results: dict, cv_summary: dict, fairness: pd.DataFrame, costs: dict, recommended: str) -> None:
    rows = []
    for name, result in results.items():
        rows.append(
            f"| {name} | {result['accuracy']:.3f} | {result['precision']:.3f} | "
            f"{result['recall']:.3f} | {result['f1']:.3f} | "
            f"{result['confusion'][0]} / {result['confusion'][1]} |"
        )
    fairness_rows = [
        f"| {idx} | {int(row.customers)} | {row.actual_churn_pct:.1f}% | "
        f"{row.predicted_churn_pct:.1f}% | {row.recall:.3f} |"
        for idx, row in fairness.iterrows()
    ]
    card = f"""# 1. What the model does

This project compares classifiers that estimate whether a Malligai Fibernet customer will churn (class 1). The output is intended to help a human retention team prioritize review and outreach. It is a prediction from historical patterns, not an explanation of why a customer may leave and not an automatic decision about service, price, or eligibility.

# 2. Data

The model uses the cleaned customer dataset produced by Task 1. It has {600} records and the target `churned`. Predictors are tenure, monthly fee, average speed, recent outages, support calls, late payments, plan, and payment mode. Customer ID, area, and area type are excluded from model features. `final_bill_raised` is excluded from the valid feature set and appears only in a deliberately separate leakage demonstration. The split is stratified (75% training / 25% test, random_state=42). Imputation, scaling, and one-hot encoding are fitted inside each training pipeline.

# 3. Results

| Model | Accuracy | Precision | Recall | F1 | Confusion matrix [[TN, FP], [FN, TP]] |
|---|---:|---:|---:|---:|---|
{chr(10).join(rows)}

Balanced logistic regression five-fold training CV F1: **{cv_summary['mean']:.3f} ± {cv_summary['std']:.3f}**. Under the assessment's simplified cost assumptions, the lowest estimated test-set cost among the four non-leakage models is **{recommended}** (₹50 per predicted retention call; ₹8,388 for each missed churner). Cost estimates are not a revenue forecast.

# 4. Fairness check

Area type is not used as a predictor, in line with the stated policy. It is used only to inspect test-set outcomes:

| Area type group | Customers | Actual churn | Predicted churn | Recall |
|---|---:|---:|---:|---:|
{chr(10).join(fairness_rows)}

Differences between group metrics are signals for human review, not proof of unfair treatment or a causal effect. The test groups may be small and the results are subject to sampling uncertainty.

# 5. Limitations and safe use

The dataset is observational and may omit important reasons for churn. The model can make false-positive and false-negative predictions, and performance may change as customer behaviour changes. The leakage experiment is not suitable for deployment because `final_bill_raised` can be recorded after or as part of the churn process; using it would make evaluation unrealistically easy and the information may not exist at prediction time. Do not use this model to deny service, change prices, rank customers by geography, or make decisions without human review. Validate on newer data, monitor performance and group-level errors, and obtain appropriate approval before operational use.
"""
    (Path("MODEL_CARD.md")).write_text(card, encoding="utf-8")


def main() -> int:
    raw = load_raw(DATA_PATH)
    df = clean_customers(raw)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = split_data(df)
    model_specs = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }

    fitted = {}
    results = {}
    for name, estimator in model_specs.items():
        pipe = build_pipeline(estimator)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)
        print(f"{name}: {json.dumps(results[name], sort_keys=True)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    balanced_pipeline = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced")
    )
    cv_scores = cross_val_score(
        balanced_pipeline, X_train, y_train, cv=cv, scoring="f1"
    )
    cv_summary = {
        "mean": round(float(cv_scores.mean()), 3),
        "std": round(float(cv_scores.std()), 3),
        "fold_scores": [round(float(score), 3) for score in cv_scores],
    }
    print(
        "logistic_balanced 5-fold training CV F1: "
        f"{cv_summary['mean']:.3f} ± {cv_summary['std']:.3f}"
    )

    leak_features = FEATURES + ["final_bill_raised"]
    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"],
    )
    X_train_leak = X_train.join(df.loc[X_train.index, "final_bill_raised"])
    X_test_leak = X_test.join(df.loc[X_test.index, "final_bill_raised"])
    leak_pipe.fit(X_train_leak, y_train)
    results["leakage_logistic"] = evaluate(leak_pipe, X_test_leak, y_test)
    print(f"leakage_logistic: {json.dumps(results['leakage_logistic'], sort_keys=True)}")

    balanced_predictions = fitted["logistic_balanced"].predict(X_test)
    fairness = group_report(
        y_test,
        balanced_predictions,
        df.loc[X_test.index, "area_type"],
    )
    print("\nArea type group report (logistic_balanced):")
    print(fairness.to_string())

    costs = {
        name: _operational_cost(results[name])
        for name in model_specs
    }
    recommended = min(costs, key=lambda name: costs[name]["estimated_total_cost_inr"])
    print("\nEstimated operational costs (₹50 per predicted call; ₹8,388 per missed churner):")
    for name, values in costs.items():
        print(f"{name}: {json.dumps(values, sort_keys=True)}")
    print(f"Cost-based candidate for human review: {recommended}")

    # Assessment format: the five runs are the top-level, model-name keys.
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_model_card(results, cv_summary, fairness, costs, recommended)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
