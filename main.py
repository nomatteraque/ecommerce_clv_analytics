import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from data_ingestion import load_and_preprocess_data
from sql_analytics import run_sql_analytics
from spark_pipeline import run_spark_pipeline
from train_pytorch_model import train_and_save_pytorch_model

def main():
    print("=========================================================")
    print("E-COMMERCE CUSTOMER LIFETIME VALUE & CHURN PIPELINE")
    print("=========================================================")

    # 1. Data Ingestion & 90-Day Time-Splitting
    df_obs, future_targets = load_and_preprocess_data()

    # 2. DuckDB Analytical SQL RFM Queries
    df_customer_features = run_sql_analytics(df_obs, future_targets)

    # 3. PySpark Big Data Processing & Parquet Export
    df_final = run_spark_pipeline(df_customer_features)

    # 4. Multi-Task PyTorch Model Training & Persistence
    model, auc, mae, r2 = train_and_save_pytorch_model(df_final)

    print("\n=========================================================")
    print("E-COMMERCE PIPELINE EXECUTED SUCCESSFULLY!")
    print(f"Final Model Churn ROC-AUC: {auc:.4f}")
    print(f"Final Model Future Spend MAE: EUR {mae:.2f} (R2: {r2:.4f})")
    print("=========================================================")

if __name__ == "__main__":
    main()
