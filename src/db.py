# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# database tables: listings, predictions (sqlite by default, postgres in docker)

import os
from datetime import datetime

import pandas as pd
from sqlalchemy import JSON, BigInteger, Column, DateTime, Float, Integer, MetaData, String, Table, create_engine

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///data/kolesa.db")

# if the database server is dead, we wait only 2 seconds
limits = {"connect_timeout": 2, "tcp_user_timeout": 2000} if DATABASE_URL.startswith("postgresql") else {}
engine = create_engine(DATABASE_URL, connect_args=limits, pool_pre_ping=True)
metadata = MetaData()

listings = Table(
    "listings", metadata,
    Column("ad_id", BigInteger, primary_key=True),
    Column("model", String(60)),
    Column("source", String(40)),
    Column("snap_year", Integer),
    Column("year", Integer),
    Column("price", BigInteger),
    Column("city", String(200)),
    Column("body", String(60)),
    Column("engine_l", Float),
    Column("fuel", String(60)),
    Column("mileage", BigInteger),
    Column("gearbox", String(60)),
    Column("drive", String(60)),
    Column("wheel", String(20)),
    Column("color", String(60)),
    Column("customs", String(20)),
)

predictions = Table(
    "predictions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime),
    Column("model", String(60)),
    Column("year", Integer),
    Column("price", BigInteger),
    Column("mileage", BigInteger),
    Column("q10", Float),
    Column("q50", Float),
    Column("q90", Float),
    Column("fair_price", Float),
    Column("risk_score", Float),
    Column("risk_level", String(10)),
    Column("model_version", String(60)),
    Column("details", JSON),
)


def init_db():
    metadata.create_all(engine)


def save_table(df, table):
    # full reload of the table, simple and enough for one snapshot
    init_db()
    names = [c.name for c in table.columns if c.name in df.columns]
    df = df[names].astype(object).where(df[names].notna(), None)
    rows = df.to_dict("records")
    with engine.begin() as conn:
        conn.execute(table.delete())
        for i in range(0, len(rows), 1000):
            conn.execute(table.insert(), rows[i:i + 1000])


def log_prediction(row):
    init_db()
    row = dict(row)
    row["created_at"] = datetime.now()
    with engine.begin() as conn:
        conn.execute(predictions.insert(), row)


def read_table(table):
    with engine.connect() as conn:
        return pd.read_sql(table.select(), conn)


def read_last_predictions(limit=1000):
    init_db()
    query = predictions.select().order_by(predictions.c.id.desc()).limit(limit)
    with engine.connect() as conn:
        return pd.read_sql(query, conn)


def db_is_ok():
    with engine.connect() as conn:
        conn.execute(predictions.select().limit(1))
    return True
