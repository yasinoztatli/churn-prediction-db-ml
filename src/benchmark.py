"""
Compares the RELATIONAL table structure with a JSON DOCUMENT structure (JSONB)
in terms of query time and model performance.
"""
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).parent))
from db import get_engine
from train import QUERY as RELATIONAL_QUERY, build_pipeline, preprocess

REPEATS = 10

# Build a document-style copy of the data: one JSON document per customer
CREATE_JSON_TABLE = """
DROP TABLE IF EXISTS customer_documents;
CREATE TABLE customer_documents (
    customer_id VARCHAR(20) PRIMARY KEY,
    doc         JSONB NOT NULL
);
INSERT INTO customer_documents (customer_id, doc)
SELECT c.customer_id,
       jsonb_build_object(
         'gender', c.gender, 'senior_citizen', c.senior_citizen,
         'partner', c.partner, 'dependents', c.dependents,
         'subscription', jsonb_build_object(
             'tenure_months', s.tenure_months, 'contract', s.contract,
             'paperless_billing', s.paperless_billing,
             'payment_method', s.payment_method,
             'monthly_charges', s.monthly_charges,
             'total_charges', s.total_charges),
         'services', jsonb_build_object(
             'phone_service', v.phone_service, 'multiple_lines', v.multiple_lines,
             'internet_service', v.internet_service,
             'online_security', v.online_security,
             'online_backup', v.online_backup,
             'device_protection', v.device_protection,
             'tech_support', v.tech_support, 'streaming_tv', v.streaming_tv,
             'streaming_movies', v.streaming_movies),
         'churned', l.churned)
FROM customers c
JOIN subscriptions s ON s.customer_id = c.customer_id
JOIN services      v ON v.customer_id = c.customer_id
JOIN churn_labels  l ON l.customer_id = c.customer_id;
"""

# Same columns as the relational query, but extracted from the JSON documents
JSON_QUERY = """
SELECT customer_id,
       doc->>'gender' AS gender,
       (doc->>'senior_citizen')::boolean AS senior_citizen,
       (doc->>'partner')::boolean AS partner,
       (doc->>'dependents')::boolean AS dependents,
       (doc->'subscription'->>'tenure_months')::int AS tenure_months,
       doc->'subscription'->>'contract' AS contract,
       (doc->'subscription'->>'paperless_billing')::boolean AS paperless_billing,
       doc->'subscription'->>'payment_method' AS payment_method,
       (doc->'subscription'->>'monthly_charges')::numeric AS monthly_charges,
       (doc->'subscription'->>'total_charges')::numeric AS total_charges,
       doc->'services'->>'phone_service' AS phone_service,
       doc->'services'->>'multiple_lines' AS multiple_lines,
       doc->'services'->>'internet_service' AS internet_service,
       doc->'services'->>'online_security' AS online_security,
       doc->'services'->>'online_backup' AS online_backup,
       doc->'services'->>'device_protection' AS device_protection,
       doc->'services'->>'tech_support' AS tech_support,
       doc->'services'->>'streaming_tv' AS streaming_tv,
       doc->'services'->>'streaming_movies' AS streaming_movies,
       (doc->>'churned')::boolean AS churned
FROM customer_documents;
"""

# Filter query: month-to-month customers (relational column has a B-tree index)
FILTER_RELATIONAL = "SELECT COUNT(*) FROM subscriptions WHERE contract = 'Month-to-month';"
FILTER_JSON = ("SELECT COUNT(*) FROM customer_documents "
               "WHERE doc @> '{\"subscription\": {\"contract\": \"Month-to-month\"}}';")


def median_ms(engine, sql):
    """Run a query several times and return the median time in milliseconds."""
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        pd.read_sql(sql, engine)
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def train_and_score(engine, sql):
    """Train the same Logistic Regression model on data fetched with `sql`."""
    # Sort by customer_id so both structures get exactly the same train/test split
    df = pd.read_sql(sql, engine).sort_values("customer_id").reset_index(drop=True)
    X, y = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    start = time.perf_counter()
    pipe = build_pipeline(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    train_ms = (time.perf_counter() - start) * 1000
    y_pred = pipe.predict(X_test)
    return accuracy_score(y_test, y_pred), f1_score(y_test, y_pred), train_ms


def main():
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text(CREATE_JSON_TABLE))
    print("Created 'customer_documents' table (JSONB, one document per customer)")

    rows = []
    for structure, fetch_sql in [("Relational (4-table JOIN)", RELATIONAL_QUERY),
                                 ("Document (JSONB)", JSON_QUERY)]:
        fetch = median_ms(engine, fetch_sql)
        acc, f1, train_ms = train_and_score(engine, fetch_sql)
        rows.append({"structure": structure, "fetch_ms": round(fetch, 1),
                     "train_ms": round(train_ms, 1),
                     "accuracy": round(acc, 4), "f1": round(f1, 4)})

    filter_rel = median_ms(engine, FILTER_RELATIONAL)
    filter_json_no_index = median_ms(engine, FILTER_JSON)
    with engine.begin() as conn:
        conn.execute(text("CREATE INDEX idx_docs_gin ON customer_documents USING GIN (doc);"))
        conn.execute(text("ANALYZE customer_documents;"))
    filter_json_gin = median_ms(engine, FILTER_JSON)

    with engine.connect() as conn:
        size = conn.execute(text("""
            SELECT pg_size_pretty(pg_total_relation_size('customers')
                 + pg_total_relation_size('subscriptions')
                 + pg_total_relation_size('services')
                 + pg_total_relation_size('churn_labels')),
                   pg_size_pretty(pg_total_relation_size('customer_documents'))
        """)).one()

    print(f"\n1) Fetching data for the model (median of {REPEATS} runs)")
    print(pd.DataFrame(rows).to_string(index=False))

    print(f"\n2) Filter query: count month-to-month customers (median of {REPEATS} runs)")
    print(f"  Relational (B-tree index): {filter_rel:.2f} ms")
    print(f"  JSONB (no index):          {filter_json_no_index:.2f} ms")
    print(f"  JSONB (GIN index):         {filter_json_gin:.2f} ms")

    print("\n3) Storage size (data + indexes)")
    print(f"  Relational tables: {size[0]}")
    print(f"  JSONB table:       {size[1]}")


if __name__ == "__main__":
    main()
