"""SQLite helpers and loading of the named queries in sql/."""
import sqlite3

import pandas as pd

import config


def connect():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(config.DB_PATH)


def run_script(conn, filename):
    conn.executescript((config.SQL_DIR / filename).read_text())


def load_query(name):
    for block in (config.SQL_DIR / "queries.sql").read_text().split("-- name:")[1:]:
        title, _, sql = block.partition("\n")
        if title.strip() == name:
            return sql
    raise KeyError(f"No query named {name!r}")


def build_features(conn, cutoff, has_outcome=True):
    """Features for one prediction month, using only data dated before `cutoff`."""
    params = {"cutoff": cutoff, "has_outcome": int(has_outcome)}
    return pd.read_sql_query(load_query("features"), conn, params=params)
