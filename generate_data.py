"""Generate synthetic customers, weekly orders, deliveries and complaints.

The simulation moves month by month. Whether a customer cancels in a month
depends on what happened to them BEFORE that month (skips, late boxes,
complaints), plus hidden traits and randomness the model cannot see.
"""
import argparse

import numpy as np
import pandas as pd

import config
import db


DAY = np.timedelta64(1, "D")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def calibrate(score, target):
    """Find the intercept that makes the average churn probability equal target."""
    lo, hi = -20.0, 20.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sigmoid(score + mid).mean() < target else (lo, mid)
    return mid


def generate(n_customers=config.N_CUSTOMERS, seed=config.SEED):
    rng = np.random.default_rng(seed)
    weeks = np.arange(np.datetime64(config.FIRST_WEEK), np.datetime64(config.DATA_END), np.timedelta64(7, "D"))
    months = np.arange(np.datetime64(config.FIRST_WEEK, "M"), np.datetime64(config.DATA_END, "M"))
    n_weeks = len(weeks)
    cap = int(n_customers * (1 + len(months) * config.MONTHLY_CHURN * 1.5))

    # Customer attributes and hidden traits
    signup = np.full(cap, np.datetime64("NaT", "D"))
    cancel = np.full(cap, np.datetime64("NaT", "D"))
    signup[:n_customers] = np.datetime64(config.FIRST_WEEK) - rng.integers(1, 720, n_customers) * DAY
    meals = rng.choice([2, 3, 4, 5], cap, p=[0.3, 0.35, 0.25, 0.1])
    zone = rng.choice(["North", "South", "East", "West", "Central"], cap)
    skip_habit = rng.beta(1.5, 10, cap)          # natural tendency to skip
    address_risk = rng.beta(1.2, 16, cap)        # how often their box runs late
    disengaged = np.zeros(cap, dtype=bool)       # hidden: losing interest

    skipped = np.zeros((n_weeks, cap), dtype=bool)
    late = np.zeros((n_weeks, cap), dtype=bool)
    complained = np.zeros((n_weeks, cap), dtype=bool)
    unresolved = np.zeros(cap)                   # recent unresolved complaints

    order_frames, delivery_frames, complaint_frames = [], [], []
    n_total, next_order_id = n_customers, 1

    for month in months:
        start = month.astype("datetime64[D]")
        end = (month + np.timedelta64(1, "M")).astype("datetime64[D]")
        active = np.flatnonzero((signup[:n_total] < start) & np.isnat(cancel[:n_total]))
        week_ids = np.flatnonzero((weeks >= start) & (weeks < end))

        # --- 1. Who cancels this month? Decided from earlier behaviour only. ---
        first = week_ids[0]
        recent = slice(max(first - 4, 0), first)
        older = slice(max(first - 12, 0), first)
        skips = skipped[recent][:, active].sum(axis=0)
        lates = late[recent][:, active].sum(axis=0)
        comps = complained[recent][:, active].sum(axis=0)
        long_lates = late[older][:, active].sum(axis=0)
        tenure = (start - signup[active]) // DAY
        score = (
            0.75 * skips + 0.55 * lates + 0.90 * comps + 0.15 * long_lates
            + 0.90 * unresolved[active]
            + 0.60 * ((lates >= 2) & (comps >= 1))
            + 0.70 * (tenure < 90)
            + 1.30 * disengaged[active]
            + rng.normal(0, 0.6, len(active))     # unobservable reasons
        )
        target = config.MONTHLY_CHURN * rng.uniform(0.95, 1.05)
        leaving = active[rng.random(len(active)) < sigmoid(score + calibrate(score, target))]
        days_in_month = (end - start) // DAY
        cancel[leaving] = start + rng.integers(0, days_in_month, len(leaving)) * DAY

        # --- 2. Hidden engagement changes over time ---
        calm = active[~disengaged[active]]
        lost = active[disengaged[active]]
        disengaged[calm[rng.random(len(calm)) < 0.05]] = True
        disengaged[lost[rng.random(len(lost)) < 0.25]] = False
        unresolved[active] *= 0.4

        # --- 3. Weekly orders, deliveries and complaints ---
        for w in week_ids:
            day = weeks[w]
            ids = active[np.isnat(cancel[active]) | (cancel[active] > day)]
            p_skip = np.clip(skip_habit[ids] + 0.30 * disengaged[ids]
                             + 0.05 * late[max(w - 3, 0):w][:, ids].sum(axis=0), 0, 0.9)
            skip = rng.random(len(ids)) < p_skip
            skipped[w, ids] = skip

            order_ids = np.arange(next_order_id, next_order_id + len(ids))
            next_order_id += len(ids)
            order_frames.append(pd.DataFrame({
                "order_id": order_ids, "cust": ids, "order_date": day,
                "status": np.where(skip, "skipped", "ordered"),
                "amount": np.where(skip, 0.0, meals[ids] * 8.5),
            }))

            got = ids[~skip]
            bad_week = 0.10 if rng.random() < 0.08 else 0.0   # operational problems
            is_late = rng.random(len(got)) < np.clip(address_risk[got] + bad_week, 0, 0.9)
            late[w, got] = is_late
            delay = np.where(is_late, 2 + rng.gamma(2, 3, len(got)), rng.uniform(0, 1.5, len(got)))
            delivery_frames.append(pd.DataFrame({
                "order_id": order_ids[~skip],
                "delivered_date": day + (2 + (delay // 24).astype(int)) * DAY,
                "delay_hours": delay.round(2),
            }))

            angry = got[rng.random(len(got)) < np.where(is_late, 0.22, 0.012)]
            complained[w, angry] = True
            created = day + (2 + rng.integers(0, 3, len(angry))) * DAY
            fix_days = rng.geometric(0.3, len(angry))
            fixed = rng.random(len(angry)) < 0.85
            unresolved[angry[~fixed]] += 1
            resolved = created + fix_days * DAY
            resolved[~fixed | (resolved >= np.datetime64(config.DATA_END))] = np.datetime64("NaT", "D")
            complaint_frames.append(pd.DataFrame({
                "cust": angry, "created_date": created, "resolved_date": resolved,
                "category": np.where(late[w, angry], "Late delivery",
                                     rng.choice(["Food quality", "Missing item", "Billing"],
                                                len(angry))),
            }))

        # --- 4. New sign-ups replace leavers so the base stays about the same size ---
        n_new = len(leaving)
        if n_total + n_new > cap:
            raise RuntimeError("Customer capacity exceeded")
        signup[n_total:n_total + n_new] = start + rng.integers(0, days_in_month, n_new) * DAY
        n_total += n_new

    ids = np.array([f"CUST-{i + 1:06d}" for i in range(n_total)])
    customers = pd.DataFrame({
        "customer_id": ids, "signup_date": signup[:n_total], "meals_per_box": meals[:n_total],
        "city_zone": zone[:n_total], "cancel_date": cancel[:n_total],
    })
    orders = pd.concat(order_frames, ignore_index=True)
    orders.insert(1, "customer_id", ids[orders.pop("cust").to_numpy()])
    deliveries = pd.concat(delivery_frames, ignore_index=True)
    deliveries.insert(0, "delivery_id", np.arange(1, len(deliveries) + 1))
    complaints = pd.concat(complaint_frames, ignore_index=True)
    complaints = complaints[complaints.created_date < pd.Timestamp(config.DATA_END)]
    complaints.insert(0, "customer_id", ids[complaints.pop("cust").to_numpy()])
    complaints.insert(0, "complaint_id", np.arange(1, len(complaints) + 1))
    return {"customers": customers, "orders": orders,
            "deliveries": deliveries, "complaints": complaints}


def save(tables):
    with db.connect() as conn:
        db.run_script(conn, "schema.sql")
        for name, frame in tables.items():
            frame = frame.copy()
            for col in frame.columns:
                if col.endswith("_date"):   # store dates as ISO text, missing as NULL
                    text = pd.to_datetime(frame[col]).dt.strftime("%Y-%m-%d")
                    frame[col] = text.astype(object).where(text.notna(), None)
            frame.to_sql(name, conn, if_exists="append", index=False, chunksize=50_000)
        db.run_script(conn, "indexes.sql")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customers", type=int, default=config.N_CUSTOMERS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()
    tables = generate(args.customers, args.seed)
    save(tables)
    for name, frame in tables.items():
        print(f"{name:11s} {len(frame):>10,} rows")
    print(f"Saved to {config.DB_PATH}")


if __name__ == "__main__":
    main()
