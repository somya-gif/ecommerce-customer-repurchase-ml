"""Publish one complete notebook run to a dedicated MySQL database."""
import json
import os
from getpass import getpass

import pandas as pd
from sqlalchemy import URL, create_engine, inspect, text

from .reporting import ARTIFACTS, DATA

# Preserve business identifiers even when every value in a chunk looks numeric.
IDENTIFIERS = {"customer_id": str, "order_id": str, "product_id": str}
TABLES = (
    "fact_sales", "fact_credits", "customers", "calendar", "sales_orders",
    "daily_sales", "monthly_retention", "cohort_retention", "clv_segments",
    "clv_train_snapshots", "clv_validation_snapshots", "clv_test_predictions",
    "clv_customer_predictions",
)


def datasets():
    for name in TABLES:
        chunks = pd.read_csv(DATA / f"{name}.csv", dtype=IDENTIFIERS, chunksize=20000)
        for frame in chunks:
            if name == "customers" and frame.index.start == 0:
                frame = pd.concat([frame, pd.DataFrame([{"customer_id": "UNKNOWN", "country": "Unknown"}])])
            yield name, frame

    report = json.loads((ARTIFACTS / "clv_metrics.json").read_text())
    cutoff, = report["splits"]["test"]
    metrics = report["test"]
    yield "clv_model_performance", pd.DataFrame([{
        "snapshot_date": cutoff, **metrics, "selected_log_target": report["selected_log_target"]
    }])
    benchmarks = {"Two-stage CLV": {"mae": metrics["clv_mae"], "rmse": metrics["clv_rmse"]},
                  **report["baselines"]}
    yield "clv_baselines", pd.DataFrame([
        {"snapshot_date": cutoff, "model": model, **errors} for model, errors in benchmarks.items()
    ])
    yield "data_quality", pd.DataFrame([json.loads((ARTIFACTS / "data_quality.json").read_text())])


def publish(engine=None):
    """Stage and validate all rows, then switch all reporting tables in one atomic rename."""
    own_engine = engine is None
    if own_engine:
        url = URL.create("mysql+pymysql", username=os.getenv("MYSQL_USER") or input("MySQL username: "),
                         password=os.environ["MYSQL_PASSWORD"] if "MYSQL_PASSWORD" in os.environ else getpass("MySQL password: "),
                         host=os.getenv("MYSQL_HOST", "127.0.0.1"), port=int(os.getenv("MYSQL_PORT", "3306")),
                         database=os.getenv("MYSQL_DATABASE", "retention_lens"))
        engine = create_engine(url)
    try:
        with engine.connect() as conn:
            lock = conn.scalar(text("SELECT GET_LOCK(CONCAT(DATABASE(), '.publish'), 10)"))
            if lock != 1:
                raise RuntimeError("Another publication is in progress.")
            try:
                counts = {}
                existing = set(inspect(conn).get_table_names())
                for name, frame in datasets():
                    stage = f"rl_stage_{name}"
                    if name not in counts:
                        conn.exec_driver_sql(f"DROP TABLE IF EXISTS `{stage}`")
                    frame.to_sql(stage, conn, if_exists="append", index=False, chunksize=1000)
                    counts[name] = counts.get(name, 0) + len(frame)
                moves = []
                for name, expected in counts.items():
                    if conn.exec_driver_sql(f"SELECT COUNT(*) FROM `rl_stage_{name}`").scalar_one() != expected:
                        raise ValueError(f"Incomplete load of {name}")
                    if name in existing:
                        conn.exec_driver_sql(f"DROP TABLE IF EXISTS `rl_old_{name}`")
                        moves.append(f"`{name}` TO `rl_old_{name}`")
                    moves.append(f"`rl_stage_{name}` TO `{name}`")
                conn.commit()
                conn.exec_driver_sql("RENAME TABLE " + ", ".join(moves))
                for name in counts.keys() & existing:
                    conn.exec_driver_sql(f"DROP TABLE `rl_old_{name}`")
                return pd.Series(counts, name="published_rows")
            finally:
                conn.execute(text("SELECT RELEASE_LOCK(CONCAT(DATABASE(), '.publish'))"))
    finally:
        if own_engine:
            engine.dispose()
