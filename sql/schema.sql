-- 1) Customer demographic information
CREATE TABLE customers (
    customer_id     VARCHAR(20) PRIMARY KEY,
    gender          VARCHAR(10) NOT NULL,
    senior_citizen  BOOLEAN     NOT NULL,
    partner         BOOLEAN     NOT NULL,
    dependents      BOOLEAN     NOT NULL
);

-- 2) Subscription and billing information (one subscription per customer)
CREATE TABLE subscriptions (
    customer_id        VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id),
    tenure_months      INTEGER       NOT NULL,
    contract           VARCHAR(20)   NOT NULL,
    paperless_billing  BOOLEAN       NOT NULL,
    payment_method     VARCHAR(40)   NOT NULL,
    monthly_charges    NUMERIC(8,2)  NOT NULL,
    total_charges      NUMERIC(10,2)          -- can be NULL for brand-new customers
);

-- 3) Services the customer uses
CREATE TABLE services (
    customer_id        VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id),
    phone_service      VARCHAR(25) NOT NULL,
    multiple_lines     VARCHAR(25) NOT NULL,
    internet_service   VARCHAR(25) NOT NULL,
    online_security    VARCHAR(25) NOT NULL,
    online_backup      VARCHAR(25) NOT NULL,
    device_protection  VARCHAR(25) NOT NULL,
    tech_support       VARCHAR(25) NOT NULL,
    streaming_tv       VARCHAR(25) NOT NULL,
    streaming_movies   VARCHAR(25) NOT NULL
);

-- 4) Ground truth: did the customer churn? (the target the model learns)
CREATE TABLE churn_labels (
    customer_id  VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id),
    churned      BOOLEAN NOT NULL
);

-- 5) One row per training run, with its evaluation metrics
CREATE TABLE model_runs (
    run_id       SERIAL PRIMARY KEY,
    model_name   VARCHAR(50) NOT NULL,
    trained_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    train_size   INTEGER,
    test_size    INTEGER,
    accuracy     NUMERIC(5,4),
    precision_   NUMERIC(5,4),
    recall       NUMERIC(5,4),
    f1_score     NUMERIC(5,4),
    query_ms     NUMERIC(10,2),   -- time taken to fetch the data from the DB
    params       JSONB
);

-- 6) Model predictions (results written BACK to the database)
CREATE TABLE predictions (
    prediction_id      SERIAL PRIMARY KEY,
    run_id             INTEGER     NOT NULL REFERENCES model_runs(run_id),
    customer_id        VARCHAR(20) NOT NULL REFERENCES customers(customer_id),
    churn_probability  NUMERIC(5,4) NOT NULL,
    predicted_churn    BOOLEAN     NOT NULL,
    risk_level         VARCHAR(10) NOT NULL,   -- Low / Medium / High
    predicted_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (run_id, customer_id)
);

-- Indexes: speed up frequently queried columns
CREATE INDEX idx_predictions_customer   ON predictions(customer_id);
CREATE INDEX idx_predictions_risk       ON predictions(risk_level);
CREATE INDEX idx_subscriptions_contract ON subscriptions(contract);
