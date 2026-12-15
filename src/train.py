"""
Fetches data directly from PostgreSQL, trains ML models,
and writes the metrics and predictions BACK to the database.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).parent))
from db import get_engine

MODEL_DIR = Path(__file__).parent.parent / "models"

# 1) SQL query: join the 4 tables into one row per customer
QUERY = """
SELECT c.customer_id, c.gender, c.senior_citizen, c.partner, c.dependents,
       s.tenure_months, s.contract, s.paperless_billing, s.payment_method,
       s.monthly_charges, s.total_charges,
       v.phone_service, v.multiple_lines, v.internet_service,
       v.online_security, v.online_backup, v.device_protection,
       v.tech_support, v.streaming_tv, v.streaming_movies,
       l.churned
FROM customers c
JOIN subscriptions s ON s.customer_id = c.customer_id
JOIN services      v ON v.customer_id = c.customer_id
JOIN churn_labels  l ON l.customer_id = c.customer_id;
"""

NUMERIC_COLS = ["tenure_months", "monthly_charges", "total_charges"]
BOOL_COLS = ["senior_citizen", "partner", "dependents", "paperless_billing"]
CATEGORICAL_COLS = ["gender", "contract", "payment_method", "phone_service",
                    "multiple_lines", "internet_service", "online_security",
                    "online_backup", "device_protection", "tech_support",
                    "streaming_tv", "streaming_movies"]


def fetch_data(engine):
    """Read the training data straight from the database (no CSV)."""
    start = time.perf_counter()
    df = pd.read_sql(QUERY, engine)
    query_ms = (time.perf_counter() - start) * 1000
    print(f"Fetched {len(df)} rows from PostgreSQL in {query_ms:.1f} ms")
    return df, query_ms


def preprocess(df):
    """Clean the data and split it into features (X) and target (y)."""
    df = df.copy()
    # NULL total_charges = new customers (tenure 0) -> they have paid nothing yet
    df["total_charges"] = df["total_charges"].fillna(0).astype(float)
    df["monthly_charges"] = df["monthly_charges"].astype(float)
    df[BOOL_COLS] = df[BOOL_COLS].astype(int)
    X = df[NUMERIC_COLS + BOOL_COLS + CATEGORICAL_COLS]
    y = df["churned"].astype(int)
    return X, y


def build_pipeline(model):
    """Normalization (StandardScaler) + one-hot encoding + the model."""
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("bool", "passthrough", BOOL_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])
    return Pipeline([("prep", preprocessor), ("model", model)])


def risk_level(prob):
    if prob >= 0.7:
        return "High"
    if prob >= 0.4:
        return "Medium"
    return "Low"


def main():
    engine = get_engine()
    df, query_ms = fetch_data(engine)
    X, y = preprocess(df)

    # 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42),
    }

    results = []
    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        }
        print(f"\n{name}")
        for k, v in metrics.items():
            print(f"  {k:<10} {v:.4f}")
        print("  confusion matrix [[TN FP] [FN TP]]:",
              confusion_matrix(y_test, y_pred).tolist())

        # Save this training run to the model_runs table
        with engine.begin() as conn:
            run_id = conn.execute(text("""
                INSERT INTO model_runs (model_name, train_size, test_size,
                    accuracy, precision_, recall, f1_score, query_ms, params)
                VALUES (:name, :train, :test, :acc, :prec, :rec, :f1,
                        :qms, CAST(:params AS JSONB))
                RETURNING run_id
            """), {
                "name": name, "train": len(X_train), "test": len(X_test),
                "acc": metrics["accuracy"], "prec": metrics["precision"],
                "rec": metrics["recall"], "f1": metrics["f1"],
                "qms": query_ms,
                "params": json.dumps(model.get_params(), default=str),
            }).scalar_one()
        results.append((metrics["f1"], name, run_id, pipe))

    # Pick the best model by F1-score
    best_f1, best_name, best_run_id, best_pipe = max(results, key=lambda r: r[0])
    print(f"\nBest model: {best_name} (F1 = {best_f1:.4f}, run_id = {best_run_id})")

    # Predict for every customer and write the results BACK to the database
    probs = best_pipe.predict_proba(X)[:, 1]
    predictions = pd.DataFrame({
        "run_id": best_run_id,
        "customer_id": df["customer_id"],
        "churn_probability": probs.round(4),
        "predicted_churn": probs >= 0.5,
        "risk_level": [risk_level(p) for p in probs],
    })
    with engine.begin() as conn:
        predictions.to_sql("predictions", conn, if_exists="append", index=False)
    print(f"{len(predictions)} predictions written to the 'predictions' table.")

    # Save the trained model so the web app can make live predictions
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipe, MODEL_DIR / "churn_model.joblib")
    print("Model saved to models/churn_model.joblib")


if __name__ == "__main__":
    main()
