"""TF-IDF support-ticket classifier for the JRBA assessment."""
# AI-assisted implementation: checked against the assessment's specified
# preprocessing, model, confidence fallback, and dataset check-yourself values.
import sys
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


def clean_text(text):
    """Lowercase, keep ASCII letters/digits/spaces, and normalize whitespace."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_text_model():
    """Return the exact TF-IDF + Multinomial Naive Bayes pipeline required."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


def train_and_evaluate(df):
    """Stratify a 75:25 split, train only on training rows, and return metrics."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25,
        stratify=df["category"], random_state=42,
    )
    model = build_text_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "macro_f1": round(f1_score(y_test, predictions, average="macro"), 3),
    }
    return model, metrics, X_test, y_test


def top_words(model, category, n=5):
    """Return top n unigrams/bigrams by category log probability, ties A-Z."""
    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]
    class_index = list(nb.classes_).index(category)
    terms = tfidf.get_feature_names_out()
    ranked = sorted(
        zip(terms, nb.feature_log_prob_[class_index]),
        key=lambda item: (-item[1], item[0]),
    )
    return [term for term, _ in ranked[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    """Predict a category or route low-confidence tickets to a human."""
    probabilities = model.predict_proba([text])[0]
    best_index = int(probabilities.argmax())
    probability = float(probabilities[best_index])
    category = str(model.classes_[best_index])
    if probability < min_confidence:
        category = "needs_human"
    return category, round(probability, 2)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    df = pd.read_csv("data/tickets.csv")
    model = build_text_model()
    model.fit(df["text"], df["category"])
    category, probability = predict_ticket(model, " ".join(args))
    if category == "needs_human":
        print(f"needs_human ({probability:.2f}) - send to a support agent")
    else:
        print(f"{category} ({probability:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
