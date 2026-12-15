"""Database connection settings. All other modules get their connection from here."""
from sqlalchemy import create_engine

DB_URL = "postgresql+psycopg://churn_user:churn_pass@localhost:5432/churn_db"


def get_engine():
    return create_engine(DB_URL)
