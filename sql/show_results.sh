#!/bin/bash
# Shows the model results that were written back to PostgreSQL.
# Run from the project folder:  bash sql/show_results.sh

docker exec churn_db psql -U churn_user -d churn_db \
  -c "SELECT run_id, model_name, accuracy, f1_score FROM model_runs ORDER BY run_id;" \
  -c "SELECT customer_id, churn_probability, risk_level FROM predictions ORDER BY churn_probability DESC LIMIT 5;" \
  -c "SELECT risk_level, COUNT(*) AS customers FROM predictions GROUP BY risk_level ORDER BY customers DESC;"
