# Meal-box churn prediction

Ranks customers by their probability of cancelling next month, so discounts can
go to the people most at risk instead of to everyone. Runs locally with SQLite,
pandas, scikit-learn and Flask. No paid APIs, no internet needed after install.

## Run it

Requires Python 3.10+ (tested on 3.13). From this folder:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py            # creates data/churn.db (a few seconds)
python train_model.py              # features, training, scoring (about 1 minute)
python app.py                      # open http://127.0.0.1:5000
python -m pytest -q                # optional checks
```

Set `PORT=5050` if port 5000 is busy (macOS AirPlay often uses it).

## Dashboard

- **Previous month** (the test month) shows what really happened; **Upcoming month**
  (the forecast) has no outcomes yet.
- **Suggested actions** are simple rules applied to the reasons, in `app.py`:
  late deliveries, complaints, and frequent skipped weeks. They are starting
  points, not proven fixes. Low-risk customers get no action.
- **Why customers may leave** counts reasons among the 500 to contact first.
- **Model Insights** (collapsed) holds accuracy, lift and threshold details.
![Dashboard](<ss/Screenshot 2026-12-28 102543.png>)

## Files

| File | Purpose |
|---|---|
| `generate_data.py` | Synthetic customers, orders, deliveries, complaints |
| `sql/schema.sql`, `sql/indexes.sql` | Tables and indexes |
| `sql/queries.sql` | SQL joins and feature engineering |
| `db.py` | Database connection and query loading |
| `train_model.py` | Training, evaluation, lift, scoring |
| `explain.py` | Per-customer reasons |
| `app.py` | Flask backend and CSV export |
| `templates/`, `static/` | HTML, CSS, JavaScript |
| `config.py` | Months, risk cut-offs, sizes |

## Results on the synthetic data (test month Nov 2026)

| Measure | Value |
|---|---|
| Customers / cancellations | 25,000 / 1,699 (6.8%) |
| Precision / Recall / F1 | 0.278 / 0.360 / 0.313 |
| ROC-AUC | 0.761 |
| Cancellations in model's top 500 | 209 |
| Average in random 500 (1,000 draws) | 34.2 |
| **Lift** | **6.12** (target 3) |
| Lift of a simple "most skips" rule | 4.74 |

## Read before using on real customers

- **These numbers do not predict real performance.** The data is synthetic and
  churn was built to depend on skips, late boxes and complaints. Re-measure on
  your own history.
- **The top 500 is a small slice.** It contains about 12% of all cancellations.
  Choose the list size from discount cost and customer value.
- **High risk is not the same as saved by a discount.** Hold back a random part
  of the targeted list from the discount and compare cancellation rates.
- The app has no login and listens on your computer only. Add authentication and
  a production server before sharing it.

## Using real data

Load your data into the four tables in `sql/schema.sql` (dates as `YYYY-MM-DD`;
`delay_hours` over 2 counts as late), then set the months and `DATA_END` in
`config.py`. Skip `generate_data.py`, which **erases those tables**, and run
`train_model.py`. Create the indexes once with `sql/indexes.sql`.
