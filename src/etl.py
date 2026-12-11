"""Build the UCI pipeline outputs and refresh the PostgreSQL reporting schema."""

import argparse
import json

import psycopg
from psycopg import sql

from . import pipeline


CSV_TABLES = (
    'calendar',
    'customers',
    'clv_segments',
    'sales_orders',
    'daily_sales',
    'cohort_retention',
    'monthly_retention',
    'clv_customer_predictions',
)
METRIC_COLUMNS = (
    'customers', 'roc_auc', 'average_precision', 'brier', 'conditional_mae',
    'clv_mae', 'clv_rmse', 'clv_r2', 'clv_wape', 'aggregate_bias',
)


def qualified_table(table):
    return sql.Identifier('retention', table)


def load_csv(cursor, table):
    statement = sql.SQL('COPY {} FROM STDIN WITH (FORMAT CSV, HEADER MATCH)').format(
        qualified_table(table)
    )
    with (pipeline.DATA / f'{table}.csv').open('rb') as source, cursor.copy(statement) as copy:
        while block := source.read(256 * 1024):
            copy.write(block)


def refresh(connection):
    report = json.loads((pipeline.ARTIFACTS / 'clv_metrics.json').read_text(encoding='utf-8'))
    test_date, = report['splits']['test']
    schema = (pipeline.ROOT / 'sql/schema.sql').read_text(encoding='utf-8')
    tables = CSV_TABLES + ('clv_model_performance', 'clv_baselines')

    with connection.transaction(), connection.cursor() as cursor:
        cursor.execute('SELECT pg_advisory_xact_lock(721180)')
        cursor.execute(schema)
        cursor.execute(sql.SQL('TRUNCATE {}').format(
            sql.SQL(', ').join(qualified_table(table) for table in tables)
        ))
        for table in CSV_TABLES:
            load_csv(cursor, table)
            if table == 'customers':
                cursor.execute("""
                    INSERT INTO retention.customers (customer_id, country)
                    VALUES ('UNKNOWN', 'Unknown')
                """)
        performance_columns = ('snapshot_date', *METRIC_COLUMNS, 'selected_log_target')
        cursor.execute(sql.SQL('INSERT INTO retention.clv_model_performance ({}) VALUES ({})').format(
            sql.SQL(', ').join(map(sql.Identifier, performance_columns)),
            sql.SQL(', ').join(sql.Placeholder() for _ in performance_columns),
        ), (test_date, *(report['test'][column] for column in METRIC_COLUMNS),
            report['selected_log_target']))
        cursor.executemany("""
            INSERT INTO retention.clv_baselines (snapshot_date, model, mae, rmse)
            VALUES (%s, %s, %s, %s)
        """, [
            (test_date, 'Two-stage CLV', report['test']['clv_mae'], report['test']['clv_rmse']),
            *[(test_date, model, metrics['mae'], metrics['rmse'])
              for model, metrics in report['baselines'].items()],
        ])

        cursor.execute("""
            SELECT
                (SELECT count(*) FROM retention.sales_orders),
                (SELECT count(*) FROM retention.clv_customer_predictions)
        """)
        orders, customers = cursor.fetchone()
        if not orders or not customers:
            raise ValueError('The warehouse refresh requires sales orders and customer predictions.')
    return orders, customers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--load-only', action='store_true', help='Reuse existing pipeline outputs')
    args = parser.parse_args()
    # libpq reads connection settings from PGHOST, PGPORT, PGDATABASE and PGUSER.
    # Use a local password file or a credential provided to the current process.
    with psycopg.connect(connect_timeout=10, autocommit=True) as connection:
        with connection.cursor() as cursor:
            cursor.execute('SELECT pg_advisory_lock(721181)')
        if not args.load_only:
            pipeline.main()
        orders, customers = refresh(connection)
    print(f'Loaded {orders:,} orders and {customers:,} customer predictions into PostgreSQL.')


if __name__ == '__main__':
    main()
