-- name: features
-- One row per customer who was subscribed at the start of the prediction month.
-- LEAKAGE RULE: every activity row used must be dated strictly before :cutoff.
-- Only the final "churned" column looks at the prediction month (it is the label).
WITH population AS (
    SELECT customer_id, signup_date, meals_per_box, cancel_date
    FROM customers
    WHERE signup_date < :cutoff
      AND (cancel_date IS NULL OR cancel_date >= :cutoff)
),
order_activity AS (          -- orders LEFT JOIN deliveries, last 12 weeks
    SELECT
        o.customer_id,
        COUNT(*) AS weeks_12w,
        SUM(o.order_date >= date(:cutoff, '-28 days')) AS weeks_4w,
        SUM(o.status = 'ordered') AS orders_12w,
        SUM(o.status = 'ordered' AND o.order_date >= date(:cutoff, '-28 days')) AS orders_4w,
        SUM(o.status = 'skipped') AS skipped_12w,
        SUM(o.status = 'skipped' AND o.order_date >= date(:cutoff, '-28 days')) AS skipped_4w,
        COUNT(d.delivery_id) AS deliveries_12w,
        SUM(COALESCE(d.delay_hours, 0) > 2) AS late_12w,
        SUM(COALESCE(d.delay_hours, 0) > 2
            AND o.order_date >= date(:cutoff, '-28 days')) AS late_4w,
        AVG(d.delay_hours) AS avg_delay_hours_12w,
        MAX(CASE WHEN o.order_date >= date(:cutoff, '-28 days')
                 THEN d.delay_hours END) AS max_delay_hours_4w,
        MAX(CASE WHEN o.status = 'ordered' THEN o.order_date END) AS last_order_date
    FROM orders o
    LEFT JOIN deliveries d
           ON d.order_id = o.order_id
          AND d.delivered_date < :cutoff
    WHERE o.order_date >= date(:cutoff, '-84 days')
      AND o.order_date < :cutoff
    GROUP BY o.customer_id
),
complaint_activity AS (      -- aggregated separately so joins never duplicate rows
    SELECT
        customer_id,
        COUNT(*) AS complaints_12w,
        SUM(created_date >= date(:cutoff, '-28 days')) AS complaints_4w,
        -- "unresolved" means unresolved as of the cutoff, not as of today
        SUM(resolved_date IS NULL OR resolved_date >= :cutoff) AS unresolved_complaints,
        MAX(created_date) AS last_complaint_date
    FROM complaints
    WHERE created_date >= date(:cutoff, '-84 days')
      AND created_date < :cutoff
    GROUP BY customer_id
)
SELECT
    p.customer_id,
    :cutoff AS prediction_month,
    julianday(:cutoff) - julianday(p.signup_date) AS tenure_days,
    p.meals_per_box,
    COALESCE(a.orders_4w, 0) AS orders_4w,
    COALESCE(a.orders_12w, 0) AS orders_12w,
    COALESCE(1.0 * a.orders_12w / a.weeks_12w, 0) AS order_frequency,
    COALESCE(1.0 * a.orders_4w / NULLIF(a.weeks_4w, 0), 0)
      - COALESCE(1.0 * a.orders_12w / a.weeks_12w, 0) AS order_trend,
    COALESCE(a.skipped_4w, 0) AS skipped_4w,
    COALESCE(a.skipped_12w, 0) AS skipped_12w,
    COALESCE(a.late_4w, 0) AS late_4w,
    COALESCE(a.late_12w, 0) AS late_12w,
    COALESCE(1.0 * a.late_12w / NULLIF(a.deliveries_12w, 0), 0) AS late_rate_12w,
    COALESCE(a.avg_delay_hours_12w, 0) AS avg_delay_hours_12w,
    COALESCE(a.max_delay_hours_4w, 0) AS max_delay_hours_4w,
    COALESCE(c.complaints_4w, 0) AS complaints_4w,
    COALESCE(c.complaints_12w, 0) AS complaints_12w,
    COALESCE(c.unresolved_complaints, 0) AS unresolved_complaints,
    COALESCE(julianday(:cutoff) - julianday(c.last_complaint_date), 999) AS days_since_complaint,
    COALESCE(julianday(:cutoff) - julianday(a.last_order_date), 999) AS days_since_order,
    CASE
        WHEN :has_outcome = 0 THEN NULL
        WHEN p.cancel_date >= :cutoff
         AND p.cancel_date < date(:cutoff, '+1 month') THEN 1
        ELSE 0
    END AS churned
FROM population p
LEFT JOIN order_activity a ON a.customer_id = p.customer_id
LEFT JOIN complaint_activity c ON c.customer_id = p.customer_id
ORDER BY p.customer_id;
