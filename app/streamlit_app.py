"""
Web dashboard: reads the model results directly from PostgreSQL and displays them.
Run with:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from db import get_engine

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")


@st.cache_resource
def engine():
    return get_engine()


def query(sql, **params):
    return pd.read_sql(text(sql), engine(), params=params)


st.title("Customer Churn Prediction")
st.caption("All data on this page is read live from PostgreSQL.")

# Latest run that produced predictions
run = query("""
    SELECT * FROM model_runs
    WHERE run_id = (SELECT MAX(run_id) FROM predictions)
""")
if run.empty:
    st.warning("No predictions yet. Run `python src/train.py` first.")
    st.stop()
run = run.iloc[0]
run_id = int(run["run_id"])

# 1) Model performance
st.header("Model performance")
st.write(f"Best model: **{run['model_name']}** (run #{run_id}, "
         f"trained {run['trained_at']:%Y-%m-%d %H:%M})")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{run['accuracy']:.3f}")
c2.metric("Precision", f"{run['precision_']:.3f}")
c3.metric("Recall", f"{run['recall']:.3f}")
c4.metric("F1-score", f"{run['f1_score']:.3f}")

st.subheader("All models (latest run of each)")
st.dataframe(query("""
    SELECT DISTINCT ON (model_name)
           model_name, run_id, accuracy, precision_ AS precision,
           recall, f1_score, query_ms, trained_at
    FROM model_runs
    ORDER BY model_name, run_id DESC
"""), hide_index=True)

# 2) Risk distribution
st.header("Risk distribution")
risk = query("""
    SELECT risk_level, COUNT(*) AS customers
    FROM predictions WHERE run_id = :r
    GROUP BY risk_level
""", r=run_id).set_index("risk_level").reindex(["Low", "Medium", "High"])
st.bar_chart(risk)

# 3) Customers by risk level
st.header("Customers by risk level")
level = st.selectbox("Risk level", ["High", "Medium", "Low"])
st.dataframe(query("""
    SELECT p.customer_id, p.churn_probability, p.risk_level,
           s.contract, s.tenure_months, s.monthly_charges,
           l.churned AS actually_churned
    FROM predictions p
    JOIN subscriptions s ON s.customer_id = p.customer_id
    JOIN churn_labels  l ON l.customer_id = p.customer_id
    WHERE p.run_id = :r AND p.risk_level = :lvl
    ORDER BY p.churn_probability DESC
    LIMIT 100
""", r=run_id, lvl=level), hide_index=True)

# 4) Look up a single customer
st.header("Customer lookup")
cid = st.text_input("Customer ID (e.g. 7590-VHVEG)")
if cid:
    result = query("""
        SELECT c.customer_id, c.gender, s.contract, s.tenure_months,
               s.monthly_charges, p.churn_probability, p.risk_level,
               p.predicted_churn, l.churned AS actually_churned
        FROM customers c
        JOIN subscriptions s ON s.customer_id = c.customer_id
        JOIN churn_labels  l ON l.customer_id = c.customer_id
        JOIN predictions   p ON p.customer_id = c.customer_id AND p.run_id = :r
        WHERE c.customer_id = :cid
    """, r=run_id, cid=cid.strip())
    if result.empty:
        st.error("Customer not found.")
    else:
        st.dataframe(result, hide_index=True)
