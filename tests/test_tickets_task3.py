import pandas as pd
import pytest

import tickets


@pytest.fixture(scope="module")
def ticket_data():
    return pd.read_csv("data/tickets.csv")


def test_clean_text_examples():
    assert tickets.clean_text(" NET not working!!! Since 9AM... ") == "net not working since 9am"
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"


def test_clean_text_tamil_script_becomes_empty():
    assert tickets.clean_text("இணையம் வேலை செய்யவில்லை") == ""


def test_pipeline_configuration():
    model = tickets.build_text_model()
    assert list(model.named_steps) == ["tfidf", "nb"]
    assert model.named_steps["tfidf"].ngram_range == (1, 2)
    assert model.named_steps["nb"].alpha == 0.1


def test_train_and_evaluate_check_yourself(ticket_data):
    model, metrics, X_test, y_test = tickets.train_and_evaluate(ticket_data)
    assert len(X_test) == len(y_test) == 60
    assert metrics == {"accuracy": 0.967, "macro_f1": 0.963}
    assert set(model.classes_) == set(tickets.CATEGORIES)


def test_top_words_check_yourself(ticket_data):
    model, _, _, _ = tickets.train_and_evaluate(ticket_data)
    assert tickets.top_words(model, "no_connection", 3) == ["internet", "no", "no internet"]
    assert tickets.top_words(model, "billing") == ["bill", "for", "but", "payment", "month"]


def test_predict_known_tickets_and_human_fallback(ticket_data):
    model = tickets.build_text_model().fit(ticket_data["text"], ticket_data["category"])
    assert tickets.predict_ticket(model, "Net not working since morning") == ("no_connection", 1.0)
    assert tickets.predict_ticket(model, "bill amount double this month") == ("billing", 1.0)
    assert tickets.predict_ticket(model, "hello")[0] == "needs_human"
    assert tickets.predict_ticket(model, "தமிழ் மட்டும்")[0] == "needs_human"


def test_main_no_text_prints_usage(capsys):
    assert tickets.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert 'Usage: python tickets.py "<ticket text>"' in captured.err
