DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS deliveries;
DROP TABLE IF EXISTS complaints;
DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS model_report;

CREATE TABLE customers (
    customer_id   TEXT PRIMARY KEY,
    signup_date   TEXT NOT NULL,
    meals_per_box INTEGER NOT NULL,
    city_zone     TEXT NOT NULL,
    cancel_date   TEXT              -- NULL while still subscribed
);

-- One row per subscribed customer per week.
CREATE TABLE orders (
    order_id    INTEGER PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    order_date  TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('ordered', 'skipped')),
    amount      REAL NOT NULL
);

CREATE TABLE deliveries (
    delivery_id    INTEGER PRIMARY KEY,
    order_id       INTEGER NOT NULL UNIQUE REFERENCES orders(order_id),
    delivered_date TEXT NOT NULL,
    delay_hours    REAL NOT NULL
);

CREATE TABLE complaints (
    complaint_id  INTEGER PRIMARY KEY,
    customer_id   TEXT NOT NULL REFERENCES customers(customer_id),
    created_date  TEXT NOT NULL,
    resolved_date TEXT,
    category      TEXT NOT NULL
);
