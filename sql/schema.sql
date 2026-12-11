CREATE SCHEMA IF NOT EXISTS retention;

CREATE TABLE IF NOT EXISTS retention.calendar (
    date date PRIMARY KEY,
    month text NOT NULL,
    year integer NOT NULL
);

CREATE TABLE IF NOT EXISTS retention.customers (
    customer_id text PRIMARY KEY,
    first_observed_purchase timestamp,
    country text NOT NULL,
    cohort text
);

CREATE TABLE IF NOT EXISTS retention.clv_segments (
    snapshot_date date NOT NULL REFERENCES retention.calendar,
    segment_id smallint PRIMARY KEY,
    customer_count integer NOT NULL CHECK (customer_count > 0),
    median_recency_days double precision NOT NULL,
    median_orders_180d double precision NOT NULL,
    median_revenue_180d double precision NOT NULL,
    mean_purchase_probability_180d double precision NOT NULL,
    mean_predicted_clv_180d double precision NOT NULL,
    total_predicted_clv_180d double precision NOT NULL
);

CREATE TABLE IF NOT EXISTS retention.sales_orders (
    order_id text PRIMARY KEY,
    customer_id text NOT NULL REFERENCES retention.customers,
    order_date timestamp NOT NULL,
    revenue numeric(18, 4) NOT NULL,
    units numeric(18, 4) NOT NULL,
    country text NOT NULL,
    is_repeat_order smallint NOT NULL CHECK (is_repeat_order IN (0, 1)),
    date date NOT NULL REFERENCES retention.calendar,
    month text NOT NULL
);

CREATE TABLE IF NOT EXISTS retention.daily_sales (
    date date PRIMARY KEY REFERENCES retention.calendar,
    gross_sales numeric(18, 4) NOT NULL,
    orders numeric(18, 4) NOT NULL,
    units numeric(18, 4) NOT NULL,
    credits numeric(18, 4) NOT NULL,
    net_invoiced_sales numeric(18, 4) NOT NULL,
    month text NOT NULL
);

CREATE TABLE IF NOT EXISTS retention.cohort_retention (
    cohort text NOT NULL,
    month text NOT NULL,
    month_index integer NOT NULL CHECK (month_index >= 0),
    active_customers integer NOT NULL,
    cohort_size integer NOT NULL CHECK (cohort_size > 0),
    retention_rate double precision NOT NULL CHECK (retention_rate BETWEEN 0 AND 1),
    PRIMARY KEY (cohort, month_index)
);

CREATE TABLE IF NOT EXISTS retention.monthly_retention (
    month text PRIMARY KEY,
    active_customers integer NOT NULL,
    new_observed_customers integer NOT NULL,
    returning_customers integer NOT NULL,
    previous_month_customers integer NOT NULL,
    retained_from_previous_month integer NOT NULL,
    monthly_retention_rate double precision,
    returning_customer_share double precision NOT NULL
);

CREATE TABLE IF NOT EXISTS retention.clv_customer_predictions (
    customer_id text NOT NULL REFERENCES retention.customers,
    orders_lifetime integer NOT NULL,
    revenue_lifetime double precision NOT NULL,
    average_order_value double precision NOT NULL,
    country text NOT NULL,
    recency_days double precision NOT NULL,
    tenure_days double precision NOT NULL,
    mean_gap_days double precision NOT NULL,
    active_months integer NOT NULL,
    orders_30d integer NOT NULL,
    orders_90d integer NOT NULL,
    revenue_90d double precision NOT NULL,
    is_uk smallint NOT NULL,
    snapshot_date date NOT NULL REFERENCES retention.calendar,
    orders_180d integer NOT NULL,
    revenue_180d double precision NOT NULL,
    purchase_probability_180d double precision NOT NULL CHECK (purchase_probability_180d BETWEEN 0 AND 1),
    conditional_spending_180d double precision NOT NULL CHECK (conditional_spending_180d >= 0),
    predicted_clv_180d double precision NOT NULL CHECK (predicted_clv_180d >= 0),
    segment_id smallint NOT NULL REFERENCES retention.clv_segments,
    model_version text NOT NULL,
    PRIMARY KEY (customer_id, snapshot_date)
);

CREATE TABLE IF NOT EXISTS retention.clv_model_performance (
    snapshot_date date PRIMARY KEY REFERENCES retention.calendar,
    customers integer NOT NULL,
    roc_auc double precision,
    average_precision double precision,
    brier double precision NOT NULL,
    conditional_mae double precision,
    clv_mae double precision NOT NULL,
    clv_rmse double precision NOT NULL,
    clv_r2 double precision,
    clv_wape double precision,
    aggregate_bias double precision,
    selected_log_target boolean NOT NULL
);

CREATE TABLE IF NOT EXISTS retention.clv_baselines (
    snapshot_date date NOT NULL REFERENCES retention.calendar,
    model text NOT NULL,
    mae double precision NOT NULL,
    rmse double precision NOT NULL,
    PRIMARY KEY (snapshot_date, model)
);

CREATE INDEX IF NOT EXISTS sales_orders_customer_idx ON retention.sales_orders (customer_id);
CREATE INDEX IF NOT EXISTS sales_orders_date_idx ON retention.sales_orders (date);
CREATE INDEX IF NOT EXISTS clv_predictions_segment_idx ON retention.clv_customer_predictions (segment_id);
