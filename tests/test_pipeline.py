"""End-to-end checks on a small temporary dataset. Run: python -m pytest -q"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import db
import explain
import generate_data
import train_model


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("churn")
    patch = pytest.MonkeyPatch()
    patch.setattr(config, "DB_PATH", tmp / "test.db")
    patch.setattr(config, "MODEL_PATH", tmp / "model.joblib")
    patch.setitem(train_model.PARAMS, "n_estimators", 30)
    patch.setitem(train_model.PARAMS, "min_samples_leaf", 30)
    generate_data.save(generate_data.generate(n_customers=3000, seed=1))
    train_model.main()
    yield
    patch.undo()


def test_features_ignore_everything_from_the_cutoff_onwards(project):
    """Delete all activity on/after the cutoff: features must not change."""
    cutoff = config.TEST_MONTH
    conn = db.connect()
    try:
        before = db.build_features(conn, cutoff)
        conn.execute("DELETE FROM deliveries WHERE delivered_date >= ?", (cutoff,))
        conn.execute("DELETE FROM deliveries WHERE order_id IN "
                     "(SELECT order_id FROM orders WHERE order_date >= ?)", (cutoff,))
        conn.execute("DELETE FROM orders WHERE order_date >= ?", (cutoff,))
        conn.execute("DELETE FROM complaints WHERE created_date >= ?", (cutoff,))
        conn.execute("UPDATE complaints SET resolved_date = NULL WHERE resolved_date >= ?", (cutoff,))
        after = db.build_features(conn, cutoff)
    finally:
        conn.rollback()
        conn.close()
    pd.testing.assert_frame_equal(before, after)


def test_one_row_per_active_customer(project):
    with db.connect() as conn:
        frame = db.build_features(conn, config.TEST_MONTH)
    assert frame.customer_id.is_unique
    assert 2900 <= len(frame) <= 3100
    assert 0.05 < frame.churned.mean() < 0.09
    assert not frame[explain.FEATURE_NAMES].isna().any().any()


def test_contributions_add_up_to_probability(project):
    import joblib
    model = joblib.load(config.MODEL_PATH)["model"]
    with db.connect() as conn:
        X = db.build_features(conn, config.TEST_MONTH)[explain.FEATURE_NAMES].head(200)
    contrib, base = explain.contributions(model, X)
    np.testing.assert_allclose(base + contrib.sum(axis=1), model.predict_proba(X)[:, 1], atol=1e-8)


def test_lift_calculation():
    y = np.zeros(1000, dtype=int)
    y[:100] = 1
    result = train_model.lift_report(y, np.linspace(1, 0, 1000), top_n=100, draws=2000)
    assert result["top_churners"] == 100
    assert result["lift"] == pytest.approx(10, rel=0.1)


def test_api_search_filter_and_csv(project):
    from app import app
    client = app.test_client()
    assert client.get("/").status_code == 200
    summary = client.get("/api/summary").get_json()
    assert sum(summary["risk_counts"].values()) == summary["total_customers"]

    top = client.get("/api/customers?page_size=500").get_json()
    assert top["total"] == 500
    probabilities = [r["probability"] for r in top["rows"]]
    assert probabilities == sorted(probabilities, reverse=True)

    wanted = top["rows"][0]["customer_id"]
    found = client.get(f"/api/customers?q={wanted.lower()}").get_json()
    assert [r["customer_id"] for r in found["rows"]] == [wanted]

    low = client.get("/api/customers?scope=all&risk=Low").get_json()
    assert low["rows"] and all(r["risk_level"] == "Low" for r in low["rows"])

    response = client.get("/api/customers.csv")
    assert "attachment" in response.headers["Content-Disposition"]
    csv = pd.read_csv(io.BytesIO(response.data))
    assert len(csv) == 500 and "Why they might leave" in csv.columns
    assert "Suggested action" in csv.columns and "Subscription cancelled?" in csv.columns
    forecast = pd.read_csv(io.BytesIO(client.get("/api/customers.csv?period=forecast").data))
    assert "Subscription cancelled?" not in forecast.columns
    upcoming = client.get("/api/customers?period=forecast").get_json()["rows"]
    assert all("churned" not in r and r["action"] for r in upcoming)
    assert client.get("/api/customers?risk=Bogus").status_code == 400


def test_every_reason_is_recognised_and_actions_follow_the_rules():
    from app import parse_reasons, suggested_action
    for name, (_, _, text) in explain.FEATURES.items():
        assert [f for f, _, _ in parse_reasons(text.format(v=3))] == [name]
    late = "Late deliveries in the last 4 weeks: 2"
    assert suggested_action(late, "High") == "Improve delivery service"
    assert suggested_action("Complained 3 days ago", "Medium") == "Resolve customer complaint"
    assert suggested_action("Skipped 3 of the last 4 weeks", "High") == \
        "Contact and offer a personalized discount"
    assert suggested_action("Skipped 1 of the last 4 weeks", "High") == "No specific suggestion"
    assert suggested_action(late, "Low") == "No action needed now"
