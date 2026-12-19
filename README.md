# Customer Churn Prediction: Database & Machine Learning Integration

This project integrates a **PostgreSQL** database with a **machine learning** model to predict which telecom customers are likely to cancel their subscription (churn).

The data flows in **both directions**:
1. Customer data is read **directly from PostgreSQL** with SQL (no CSV files are used by the model).
2. The model's predictions and evaluation metrics are **written back to PostgreSQL**.
3. A Streamlit web dashboard reads the results **from the database** and displays them.

## Architecture

~~~
 ┌─────────────────┐  SQL (JOIN)   ┌──────────────────────┐
 │   PostgreSQL 16 │ ────────────▶ │  Python ML pipeline  │
 │    (Docker)     │               │  (scikit-learn)      │
 │                 │ ◀──────────── │                      │
 └─────────────────┘  predictions  └──────────────────────┘
          │            + metrics
          │ SQL
          ▼
 ┌─────────────────┐
 │    Streamlit    │  ◀── user (web browser)
 │    dashboard    │
 └─────────────────┘
~~~

All components run on a single machine. Python connects to PostgreSQL over TCP (port 5432) using SQLAlchemy + psycopg.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle): 7,043 customers, 21 attributes, binary target `Churn`.

## Database design

| Table | Description |
|---|---|
| `customers` | Demographic information (gender, senior citizen, partner, dependents) |
| `subscriptions` | Contract type, tenure, payment method, charges |
| `services` | Phone, internet, streaming and support services |
| `churn_labels` | Ground truth: whether the customer churned |
| `model_runs` | One row per training run with its metrics |
| `predictions` | Churn probability and risk level per customer (model output) |

All tables are linked by `customer_id`. See [`sql/schema.sql`](sql/schema.sql).

## Tech stack

| Component | Version |
|---|---|
| PostgreSQL (Docker image) | 16 |
| Python | 3.12 |
| pandas, scikit-learn, SQLAlchemy, psycopg, Streamlit | see `requirements.txt` |

## How to run

**Requirements:** Docker Desktop and Python 3.12.

~~~bash
# 1. Start PostgreSQL (tables are created automatically from sql/schema.sql)
docker compose up -d

# 2. Create a virtual environment and install dependencies
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Load the dataset into the database (one-time import)
python src/load_data.py

# 4. Train the models and write predictions back to the database
python src/train.py

# 5. Compare relational vs. JSON document structure
python src/benchmark.py

# 6. Show the results stored in the database (optional)
bash sql/show_results.sh

# 7. Open the web dashboard
streamlit run app/streamlit_app.py
~~~

## Results

80% of the data was used for training and 20% for testing.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| **Logistic Regression** | **0.8006** | 0.6467 | **0.5481** | **0.5933** |
| Random Forest | 0.7991 | **0.6502** | 0.5267 | 0.5820 |

Logistic Regression was selected as the best model (highest F1-score). Its predictions for all 7,043 customers are stored in the `predictions` table.

### Relational vs. document (JSONB) structure

| Metric | Relational (4-table JOIN) | Document (JSONB) |
|---|---|---|
| Fetch time for the model | 22.8 ms | 25.7 ms |
| Filter query (month-to-month) | 0.80 ms | 1.40 ms (1.46 ms with GIN index) |
| Storage size | 3,480 kB | 5,600 kB |
| Model accuracy / F1 | 0.7913 / 0.5689 | 0.7913 / 0.5689 |

The data structure does not affect model accuracy, but the relational design was faster and used about 40% less storage.

## Project structure

~~~
├── docker-compose.yml       # PostgreSQL container
├── requirements.txt
├── telco_churn.csv          # raw dataset (imported once)
├── sql/
│   ├── schema.sql           # table definitions and indexes
│   └── show_results.sh      # queries the stored model results
├── src/
│   ├── db.py                # database connection
│   ├── load_data.py         # CSV -> PostgreSQL
│   ├── train.py             # PostgreSQL -> model -> PostgreSQL
│   └── benchmark.py         # relational vs. JSONB comparison
└── app/streamlit_app.py     # web dashboard (reads from PostgreSQL)
~~~

## Links

- Medium article: [Customer Churn Prediction: Integrating PostgreSQL with Machine Learning](https://medium.com/@yasinoztatli19/customer-churn-prediction-integrating-postgresql-with-machine-learning-2a4de8dd5aea)
- Demo video: [YouTube](https://youtu.be/4KxuaZE6_xo)
