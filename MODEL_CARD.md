# 1. What the model does

This project compares classifiers that estimate whether a Malligai Fibernet customer will churn (class 1). The output is intended to help a human retention team prioritize review and outreach. It is a prediction from historical patterns, not an explanation of why a customer may leave and not an automatic decision about service, price, or eligibility.

# 2. Data

The model uses the cleaned customer dataset produced by Task 1. It has 600 records and the target `churned`. Predictors are tenure, monthly fee, average speed, recent outages, support calls, late payments, plan, and payment mode. Customer ID, area, and area type are excluded from model features. `final_bill_raised` is excluded from the valid feature set and appears only in a deliberately separate leakage demonstration. The split is stratified (75% training / 25% test, random_state=42). Imputation, scaling, and one-hot encoding are fitted inside each training pipeline.

# 3. Results

| Model | Accuracy | Precision | Recall | F1 | Confusion matrix [[TN, FP], [FN, TP]] |
|---|---:|---:|---:|---:|---|
| baseline | 0.733 | 0.000 | 0.000 | 0.000 | [110, 0] / [40, 0] |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 | [105, 5] / [25, 15] |
| logistic_balanced | 0.680 | 0.429 | 0.600 | 0.500 | [78, 32] / [16, 24] |
| tree | 0.747 | 0.571 | 0.200 | 0.296 | [104, 6] / [32, 8] |
| leakage_logistic | 0.993 | 1.000 | 0.975 | 0.987 | [110, 0] / [1, 39] |

Balanced logistic regression five-fold training CV F1: **0.527 ± 0.055**. Under the assessment's simplified cost assumptions, the lowest estimated test-set cost among the four non-leakage models is **logistic_balanced** (₹50 per predicted retention call; ₹8,388 for each missed churner). Cost estimates are not a revenue forecast.

# 4. Fairness check

Area type is not used as a predictor, in line with the stated policy. It is used only to inspect test-set outcomes:

| Area type group | Customers | Actual churn | Predicted churn | Recall |
|---|---:|---:|---:|---:|
| Rural | 68 | 26.5% | 36.8% | 0.500 |
| Urban | 82 | 26.8% | 37.8% | 0.682 |

Differences between group metrics are signals for human review, not proof of unfair treatment or a causal effect. The test groups may be small and the results are subject to sampling uncertainty.

# 5. Limitations and safe use

The dataset is observational and may omit important reasons for churn. The model can make false-positive and false-negative predictions, and performance may change as customer behaviour changes. The leakage experiment is not suitable for deployment because `final_bill_raised` can be recorded after or as part of the churn process; using it would make evaluation unrealistically easy and the information may not exist at prediction time. Do not use this model to deny service, change prices, rank customers by geography, or make decisions without human review. Validate on newer data, monitor performance and group-level errors, and obtain appropriate approval before operational use.
