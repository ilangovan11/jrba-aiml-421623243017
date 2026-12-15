# ml_utils.py - Malligai Fibernet ML helper functions (written by the previous developer)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LABELS = {"yes": 1, "no": 0}


def encode_labels(values):
    """Turn answers into 1 / 0, ignoring case and surrounding spaces."""
    return [LABELS[v.strip().lower()] for v in values]


def split_and_scale(X, y, test_size=0.25, seed=42):
    """Split first (stratified), then fit the scaler on the TRAINING rows only."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    return (
        scaler.transform(X_train),
        scaler.transform(X_test),
        y_train,
        y_test,
        scaler,
    )


def apply_threshold(probabilities, threshold=0.5):
    """Return 1 when probability is at least the threshold, otherwise 0."""
    return [1 if p >= threshold else 0 for p in probabilities]


def confusion_counts(y_true, y_pred):
    """Return confusion matrix counts in TN, FP, FN, TP order."""
    tn = fp = fn = tp = 0

    for actual, predicted in zip(y_true, y_pred):
        if actual == 1 and predicted == 1:
            tp += 1
        elif actual == 0 and predicted == 0:
            tn += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 1 and predicted == 0:
            fn += 1

    return tn, fp, fn, tp


def precision_recall(y_true, y_pred):
    """Calculate precision and recall, returning 0.0 for zero denominators."""
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    return round(precision, 3), round(recall, 3)


def f1(precision, recall):
    """Calculate F1 using the harmonic mean of precision and recall."""
    if precision + recall == 0:
        return 0.0

    return round(
        (2 * precision * recall) / (precision + recall),
        3
    )
