"""Flask backend: serves the dashboard, a small JSON API and CSV downloads."""
import json
import os
import re
import sqlite3

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

import config
import db
import explain

app = Flask(__name__)
NOT_READY = "No results yet. Run: python generate_data.py  then  python train_model.py"


class NotReady(Exception):
    pass


# ---------------------------------------------------------------------------
# Business-friendly views of the saved predictions. Nothing here changes the
# model or its scores: it only reads the reason text already stored.
# ---------------------------------------------------------------------------
CATEGORIES = {
    "late": "Late deliveries",
    "delay": "Late deliveries",
    "complaints": "Complaints",
    "unresolved": "Complaints",
    "skips": "Skipped weeks or fewer orders",
    "tenure": "New customer",
}
ACTIONS = {
    "Late deliveries": "Improve delivery service",
    "Complaints": "Resolve customer complaint",
    "Skipped weeks or fewer orders": "Contact and offer a personalized discount",
}
# When is a reason serious enough to act on? Unlisted features always count.
ACT_WHEN = {
    "skipped_4w": lambda v: v >= 2,
    "skipped_12w": lambda v: v >= 4,
    "orders_4w": lambda v: v <= 2,
    "orders_12w": lambda v: v <= 8,
    "order_frequency": lambda v: v <= 66,       # percent of weeks
    "days_since_order": lambda v: v >= 14,
    "late_4w": lambda v: v >= 1,
    "late_12w": lambda v: v >= 1,
    "avg_delay_hours_12w": lambda v: v > 2,     # "late" means over 2 hours
    "max_delay_hours_4w": lambda v: v > 2,
}
# One pattern per reason sentence, built from the templates in explain.py.
PATTERNS = [
    (name, CATEGORIES.get(group),
     re.compile(r"([\d.]+)%?".join(map(re.escape, re.split(r"\{v[^}]*\}%?", text)))))
    for name, (group, _, text) in explain.FEATURES.items()
]


def parse_reasons(reasons):
    """Yield (feature, category, value) for each sentence in a reasons string."""
    for sentence in reasons.split("; "):
        for name, category, pattern in PATTERNS:
            match = pattern.fullmatch(sentence)
            if match:
                value = float(match.group(1)) if pattern.groups else None
                yield name, category, value
                break


def suggested_action(reasons, risk_level):
    if risk_level == "Low":
        return "No action needed now"
    actions = []
    for name, category, value in parse_reasons(reasons):
        action = ACTIONS.get(category)
        if action and action not in actions and ACT_WHEN.get(name, lambda v: True)(value):
            actions.append(action)
    return "; ".join(actions) or "No specific suggestion"


def reason_summary(all_reasons):
    """How many customers have each kind of reason (a customer can have several)."""
    counts = dict.fromkeys(CATEGORIES.values(), 0)
    for reasons in all_reasons:
        for category in {c for _, c, _ in parse_reasons(reasons) if c}:
            counts[category] += 1
    total = len(all_reasons)
    return [{"reason": reason, "customers": n, "share": n / total}
            for reason, n in sorted(counts.items(), key=lambda item: -item[1]) if n]


def load_report(conn):
    try:
        return json.loads(conn.execute("SELECT report FROM model_report").fetchone()[0])
    except (sqlite3.OperationalError, TypeError):
        raise NotReady


def filters():
    """Build a parameterised WHERE clause from the query string."""
    period = request.args.get("period", "test")
    scope = request.args.get("scope", "top")
    risk = request.args.get("risk", "")
    search = request.args.get("q", "").strip()
    if period not in ("test", "forecast") or scope not in ("top", "all") \
            or risk not in ("", "High", "Medium", "Low"):
        raise ValueError("Invalid filter value")
    where, params = ["period = ?"], [period]
    if scope == "top":
        where.append("rank <= ?")
        params.append(config.TOP_N)
    if risk:
        where.append("risk_level = ?")
        params.append(risk)
    if search:
        where.append("instr(upper(customer_id), upper(?)) > 0")
        params.append(search)
    return " AND ".join(where), params, period, scope


@app.errorhandler(NotReady)
def not_ready(_):
    return jsonify(error=NOT_READY), 503


@app.errorhandler(ValueError)
def bad_request(error):
    return jsonify(error=str(error)), 400


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/summary")
def summary():
    period = request.args.get("period", "test")
    if period not in ("test", "forecast"):
        raise ValueError("Invalid period")
    with db.connect() as conn:
        report = load_report(conn)
        counts = dict(conn.execute(
            "SELECT risk_level, COUNT(*) FROM predictions WHERE period = ? GROUP BY risk_level",
            (period,)).fetchall())
        contact = [row[0] for row in conn.execute(
            "SELECT reasons FROM predictions WHERE period = ? AND rank <= ?",
            (period, config.TOP_N))]
    return jsonify(report=report, total_customers=sum(counts.values()),
                   risk_counts={k: counts.get(k, 0) for k in ("High", "Medium", "Low")},
                   contact_first=len(contact), reason_summary=reason_summary(contact))


@app.get("/api/customers")
def customers():
    where, params, _, _ = filters()
    page = max(request.args.get("page", 1, type=int), 1)
    size = min(max(request.args.get("page_size", 50, type=int), 1), 500)
    with db.connect() as conn:
        load_report(conn)
        total = conn.execute(f"SELECT COUNT(*) FROM predictions WHERE {where}", params).fetchone()[0]
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT rank, customer_id, probability, risk_level, reasons, churned "
            f"FROM predictions WHERE {where} ORDER BY rank LIMIT ? OFFSET ?",
            params + [size, (page - 1) * size]).fetchall()
    result = [dict(r) for r in rows]
    for row in result:
        row["action"] = suggested_action(row["reasons"], row["risk_level"])
        if request.args.get("period") == "forecast":
            del row["churned"]       # outcomes are unknown for the upcoming month
    return jsonify(total=total, page=page, page_size=size, rows=result)


@app.get("/api/customers.csv")
def customers_csv():
    where, params, period, scope = filters()
    with db.connect() as conn:
        report = load_report(conn)
        frame = pd.read_sql_query(
            "SELECT rank, customer_id, probability AS churn_probability, risk_level, "
            "reasons AS main_reasons, churned AS actually_cancelled "
            f"FROM predictions WHERE {where} ORDER BY rank", conn, params=params)
    frame["churn_probability"] = frame["churn_probability"].round(4)
    frame.insert(5, "suggested_action", [
        suggested_action(reasons, level)
        for reasons, level in zip(frame["main_reasons"], frame["risk_level"])])
    if period == "test":
        frame["actually_cancelled"] = frame["actually_cancelled"].map({1: "Yes", 0: "No"})
    else:
        frame = frame.drop(columns="actually_cancelled")
    frame = frame.rename(columns={
        "rank": "Priority", "customer_id": "Customer ID",
        "churn_probability": "Cancellation risk", "risk_level": "Risk level",
        "main_reasons": "Why they might leave", "suggested_action": "Suggested action",
        "actually_cancelled": "Subscription cancelled?"})
    month = report["test_month" if period == "test" else "forecast_month"]
    name = f"churn_{month}_{'top500' if scope == 'top' else 'all'}.csv"
    return Response(frame.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


if __name__ == "__main__":
    # Local use only: there is no login, so do not expose this to a network.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
