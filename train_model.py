"""Train the Random Forest, evaluate it on a later unseen month, save predictions."""
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

import config
import db
import explain

PARAMS = dict(n_estimators=200, max_depth=12, min_samples_leaf=100,
              max_features="sqrt", n_jobs=-1, random_state=config.SEED)


def fit(frame):
    # No class re-weighting: predicted probabilities stay on the real churn scale.
    model = RandomForestClassifier(**PARAMS)
    model.fit(frame[explain.FEATURE_NAMES], frame["churned"].astype(int))
    return model


def predict(model, frame):
    return model.predict_proba(frame[explain.FEATURE_NAMES])[:, 1]


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def risk_level(p):
    return np.select([p >= config.HIGH_RISK, p >= config.MEDIUM_RISK],
                     ["High", "Medium"], default="Low")


def lift_report(y, p, seed=config.SEED, top_n=config.TOP_N, draws=config.RANDOM_DRAWS):
    """Top-N by probability versus the average of many random samples of N."""
    rng = np.random.default_rng(seed)
    top = np.argsort(-p, kind="stable")[:top_n]
    top_churners = int(y[top].sum())
    random_counts = np.array(
        [y[rng.choice(len(y), len(top), replace=False)].sum() for _ in range(draws)])
    average = float(random_counts.mean())
    return {
        "top_n": len(top),
        "top_churners": top_churners,
        "random_average": average,
        "random_p05": float(np.percentile(random_counts, 5)),
        "random_p95": float(np.percentile(random_counts, 95)),
        "random_draws": draws,
        "lift": top_churners / average if average else 0.0,
        "share_of_churners_reached": top_churners / max(int(y.sum()), 1),
    }


def score(model, frame, typical):
    out = frame[["customer_id", "prediction_month", "churned"]].copy()
    out["probability"] = predict(model, frame)
    out["risk_level"] = risk_level(out["probability"])
    X = frame[explain.FEATURE_NAMES]
    contrib, _ = explain.contributions(model, X)
    out["reasons"] = explain.reasons(X, contrib, typical)
    out = out.sort_values(["probability", "customer_id"], ascending=[False, True])
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def main():
    with db.connect() as conn:
        print("Building features with SQL...")
        history = pd.concat(
            [db.build_features(conn, m) for m in config.LABELLED_MONTHS], ignore_index=True)
        forecast = db.build_features(conn, config.FORECAST_MONTH, has_outcome=False)

        month = history["prediction_month"]
        early = history[month < config.VALIDATION_MONTH]
        validation = history[month == config.VALIDATION_MONTH]
        train = history[month < config.TEST_MONTH]
        test = history[month == config.TEST_MONTH].reset_index(drop=True)
        assert train["prediction_month"].max() < test["prediction_month"].min()

        print(f"Choosing threshold on {config.VALIDATION_MONTH[:7]}...")
        threshold = best_f1_threshold(validation["churned"], predict(fit(early), validation))

        print(f"Training on {len(train):,} rows, testing on {len(test):,} rows...")
        model = fit(train)
        y = test["churned"].to_numpy().astype(int)
        p = predict(model, test)
        flagged = (p >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, flagged).ravel()

        # Simple rule to beat: rank by recent skips, then late boxes and complaints.
        rule = (test["skipped_4w"] * 100 + test["late_4w"] * 10 + test["complaints_4w"]).to_numpy()

        report = {
            "trained_on": date.today().isoformat(),
            "train_months": sorted(train["prediction_month"].str[:7].unique().tolist()),
            "test_month": config.TEST_MONTH[:7],
            "forecast_month": config.FORECAST_MONTH[:7],
            "validation_month": config.VALIDATION_MONTH[:7],
            "threshold": threshold,
            "high_risk_cutoff": config.HIGH_RISK,
            "medium_risk_cutoff": config.MEDIUM_RISK,
            "test_churn_rate": float(y.mean()),
            "test_churners": int(y.sum()),
            "metrics": {
                "precision": precision_score(y, flagged, zero_division=0),
                "recall": recall_score(y, flagged),
                "f1": f1_score(y, flagged),
                "roc_auc": roc_auc_score(y, p),
            },
            "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
            "lift": lift_report(y, p),
            "rule_lift": lift_report(y, rule)["lift"],
            "feature_importance": sorted(
                zip(explain.FEATURE_NAMES, model.feature_importances_.tolist()),
                key=lambda item: -item[1]),
        }

        print("Scoring customers and writing reasons...")
        typical = train[explain.FEATURE_NAMES].median().to_dict()
        predictions = pd.concat([score(model, test, typical).assign(period="test"),
                                 score(model, forecast, typical).assign(period="forecast")])
        predictions.to_sql("predictions", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX idx_predictions ON predictions(period, rank)")
        pd.DataFrame({"report": [json.dumps(report)]}).to_sql(
            "model_report", conn, if_exists="replace", index=False)

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": explain.FEATURE_NAMES}, config.MODEL_PATH, compress=3)

    m, lift = report["metrics"], report["lift"]
    print(f"\nTest month {report['test_month']}: {report['test_churners']:,} churners "
          f"({report['test_churn_rate']:.1%})")
    print(f"Precision {m['precision']:.3f}  Recall {m['recall']:.3f}  F1 {m['f1']:.3f}  "
          f"ROC-AUC {m['roc_auc']:.3f}  (threshold {threshold:.3f})")
    print(f"Top {lift['top_n']}: {lift['top_churners']} churners | random average: "
          f"{lift['random_average']:.1f} | lift {lift['lift']:.2f} "
          f"({'meets' if lift['lift'] >= 3 else 'MISSES'} the 3.0 target) | "
          f"simple rule lift {report['rule_lift']:.2f}")


if __name__ == "__main__":
    main()
