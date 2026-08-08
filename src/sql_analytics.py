import duckdb
import pandas as pd
import os

def run_sql_analytics(df_obs, future_targets, sql_dir="sql"):
    """
    Executes analytical ANSI SQL queries via DuckDB to compute customer RFM features
    and merges ground-truth 90-day targets (future spend and churn).
    """
    print("\n--- 2. Executing Analytical SQL RFM Queries via DuckDB ---")

    # SQL Query 1: Customer RFM Aggregations
    with open(os.path.join(sql_dir, "01_rfm_customer_summary.sql"), "r") as f:
        sql_rfm = f.read()
    df_rfm = duckdb.query(sql_rfm).df()

    # SQL Query 2: Cohort Spending Brackets
    with open(os.path.join(sql_dir, "02_cohort_spending.sql"), "r") as f:
        sql_cohort = f.read()
    df_cohort = duckdb.query(sql_cohort).df()
    print("\n[SQL Query 2] Customer Spending Brackets Summary:")
    print(df_cohort)

    # Merge SQL RFM features with 90-Day Future Targets
    df_customer_features = pd.merge(df_rfm, future_targets, on='Customer ID', how='left')
    df_customer_features['future_spend_90d'] = df_customer_features['future_spend_90d'].fillna(0.0)
    df_customer_features['churn_90d'] = (df_customer_features['future_spend_90d'] == 0.0).astype(int)

    print(f"\nSQL RFM Feature Extraction Complete for {len(df_customer_features):,} Customers.")
    print(f"Active Customers (Churn = 0): {(df_customer_features['churn_90d'] == 0).sum():,} ({(df_customer_features['churn_90d'] == 0).mean()*100:.1f}%)")
    print(f"Churned Customers (Churn = 1): {(df_customer_features['churn_90d'] == 1).sum():,} ({(df_customer_features['churn_90d'] == 1).mean()*100:.1f}%)")

    return df_customer_features

if __name__ == "__main__":
    from data_ingestion import load_and_preprocess_data
    df_obs, future_targets = load_and_preprocess_data()
    run_sql_analytics(df_obs, future_targets)
