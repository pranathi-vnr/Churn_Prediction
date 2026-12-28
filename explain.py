"""Turn Random Forest predictions into plain-language reasons.

For each customer we follow their path down every tree. Each split changes the
churn probability, and that change is credited to the feature used by the split
(the Saabas tree-path method). For every customer:

    base rate + sum(feature contributions) == predicted probability
"""
import numpy as np
import pandas as pd
from scipy import sparse


def contributions(model, X):
    """Return (contribution matrix [rows x features], base value)."""
    values = X.to_numpy(dtype=np.float32)
    total = np.zeros(values.shape)
    base = 0.0
    positive = list(model.classes_).index(1)
    for estimator in model.estimators_:
        tree = estimator.tree_
        counts = tree.value[:, 0, :]
        proba = counts[:, positive] / counts.sum(axis=1)
        parents = np.flatnonzero(tree.children_left != -1)
        children = np.concatenate([tree.children_left[parents], tree.children_right[parents]])
        parents = np.concatenate([parents, parents])
        change = sparse.csr_matrix(
            (proba[children] - proba[parents], (children, tree.feature[parents])),
            shape=(tree.node_count, values.shape[1]),
        )
        total += (estimator.decision_path(values) @ change).toarray()
        base += proba[0]
    n = len(model.estimators_)
    return total / n, base / n


# feature -> (reason group, risky direction, text). +1 means higher is riskier.
FEATURES = {
    "skipped_4w":            ("skips", 1, "Skipped {v:.0f} of the last 4 weeks"),
    "skipped_12w":           ("skips", 1, "Skipped {v:.0f} of the last 12 weeks"),
    "orders_4w":             ("skips", -1, "Boxes received in the last 4 weeks: {v:.0f}"),
    "orders_12w":            ("skips", -1, "Boxes received in the last 12 weeks: {v:.0f}"),
    "order_frequency":       ("skips", -1, "Orders in only {v:.0%} of weeks"),
    "order_trend":           ("skips", -1, "Order rate has dropped recently"),
    "days_since_order":      ("skips", 1, "No order for {v:.0f} days"),
    "late_4w":               ("late", 1, "Late deliveries in the last 4 weeks: {v:.0f}"),
    "late_12w":              ("late", 1, "Late deliveries in the last 12 weeks: {v:.0f}"),
    "late_rate_12w":         ("late", 1, "{v:.0%} of recent deliveries were late"),
    "avg_delay_hours_12w":   ("delay", 1, "Average delivery delay of {v:.1f} hours"),
    "max_delay_hours_4w":    ("delay", 1, "A delivery was {v:.0f} hours late this past month"),
    "complaints_4w":         ("complaints", 1, "Complaints in the last 4 weeks: {v:.0f}"),
    "complaints_12w":        ("complaints", 1, "Complaints in the last 12 weeks: {v:.0f}"),
    "days_since_complaint":  ("complaints", -1, "Complained {v:.0f} days ago"),
    "unresolved_complaints": ("unresolved", 1, "Unresolved complaints: {v:.0f}"),
    "tenure_days":           ("tenure", -1, "Newer customer ({v:.0f} days)"),
    "meals_per_box":         ("plan", 0, "Plan size: {v:.0f} meals per box"),
}
FEATURE_NAMES = list(FEATURES)
NO_REASON = "No strong individual warning sign"


def reasons(X, contrib, typical, max_reasons=3, min_effect=0.01):
    """Top risk-raising reasons per row.

    A feature is only quoted if the customer's value is actually worse than the
    typical (median) training customer, so the text never reads backwards.
    """
    names = list(X.columns)
    values = X.to_numpy(dtype=float)
    direction = np.array([FEATURES[n][1] for n in names])
    worse = (values - np.array([typical[n] for n in names])) * direction > 0
    # "Plan size" has no risky direction, so it is never quoted.
    usable = np.where(worse & (contrib > 0), contrib, 0.0)

    groups = pd.Index(sorted({FEATURES[n][0] for n in names}))
    member = np.zeros((len(names), len(groups)))
    member[np.arange(len(names)), [groups.get_loc(FEATURES[n][0]) for n in names]] = 1
    group_total = usable @ member

    output = []
    for row in range(len(values)):
        found = []
        for g in np.argsort(-group_total[row])[:max_reasons]:
            if group_total[row, g] < min_effect:
                break
            best = int(np.argmax(usable[row] * member[:, g]))
            found.append(FEATURES[names[best]][2].format(v=values[row, best]))
        output.append("; ".join(found) or NO_REASON)
    return output
