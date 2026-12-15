"""
Reads the CSV file ONCE and loads it into the PostgreSQL tables.
From this point on, the model always reads its data from the database.
"""
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).parent))
from db import get_engine

CSV_PATH = Path(__file__).parent.parent / "telco_churn.csv"


def yes_no_to_bool(series):
    """Convert 'Yes' -> True, 'No' -> False."""
    return series.map({"Yes": True, "No": False})


def main():
    df = pd.read_csv(CSV_PATH)
    print(f"CSV loaded: {len(df)} rows")

    # Cleaning: TotalCharges contains blank strings (" ") for some rows.
    # Convert to numeric; blanks become NaN and are stored as NULL.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    customers = pd.DataFrame({
        "customer_id": df["customerID"],
        "gender": df["gender"],
        "senior_citizen": df["SeniorCitizen"].astype(bool),
        "partner": yes_no_to_bool(df["Partner"]),
        "dependents": yes_no_to_bool(df["Dependents"]),
    })

    subscriptions = pd.DataFrame({
        "customer_id": df["customerID"],
        "tenure_months": df["tenure"],
        "contract": df["Contract"],
        "paperless_billing": yes_no_to_bool(df["PaperlessBilling"]),
        "payment_method": df["PaymentMethod"],
        "monthly_charges": df["MonthlyCharges"],
        "total_charges": df["TotalCharges"],
    })

    services = pd.DataFrame({
        "customer_id": df["customerID"],
        "phone_service": df["PhoneService"],
        "multiple_lines": df["MultipleLines"],
        "internet_service": df["InternetService"],
        "online_security": df["OnlineSecurity"],
        "online_backup": df["OnlineBackup"],
        "device_protection": df["DeviceProtection"],
        "tech_support": df["TechSupport"],
        "streaming_tv": df["StreamingTV"],
        "streaming_movies": df["StreamingMovies"],
    })

    churn_labels = pd.DataFrame({
        "customer_id": df["customerID"],
        "churned": yes_no_to_bool(df["Churn"]),
    })

    engine = get_engine()
    with engine.begin() as conn:
        # Clear old data so the script can be safely re-run
        conn.execute(text(
            "TRUNCATE predictions, model_runs, churn_labels, services, "
            "subscriptions, customers RESTART IDENTITY CASCADE"
        ))
        for name, table in [
            ("customers", customers),
            ("subscriptions", subscriptions),
            ("services", services),
            ("churn_labels", churn_labels),
        ]:
            table.to_sql(name, conn, if_exists="append", index=False)
            print(f"  {name}: {len(table)} rows inserted")

    print("Data successfully loaded into the database.")


if __name__ == "__main__":
    main()
