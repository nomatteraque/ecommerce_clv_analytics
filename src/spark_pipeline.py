import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, round as spark_round

def run_spark_pipeline(df_customer_features, output_parquet_path="data/processed/customer_clv_features.parquet"):
    """
    Initializes PySpark session, computes Customer Health Index and VIP customer flags,
    and exports compressed Parquet Data Lake file.
    """
    print("\n--- 3. Running PySpark Big Data Pipeline ---")

    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = SparkSession.builder \
        .appName("EcommerceCLVAnalytics") \
        .master("local[2]") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
        .getOrCreate()

    spark_df = spark.createDataFrame(df_customer_features)

    spark_processed = spark_df.withColumn(
        "customer_health_index",
        spark_round(col("monetary_spend") / (col("recency_days") + 1.0), 2)
    ).withColumn(
        "is_vip_customer",
        when(col("monetary_spend") > 2000.0, 1).otherwise(0)
    )

    print("PySpark DataFrame Processed. VIP Customer Summary:")
    spark_processed.groupBy("is_vip_customer", "churn_90d").count().show()

    df_final = spark_processed.toPandas()
    os.makedirs(os.path.dirname(output_parquet_path), exist_ok=True)
    df_final.to_parquet(output_parquet_path, index=False)

    print(f"Exported PySpark Data Lake dataset to {output_parquet_path}")
    return df_final

if __name__ == "__main__":
    import pandas as pd
    from data_ingestion import load_and_preprocess_data
    from sql_analytics import run_sql_analytics
    df_obs, future_targets = load_and_preprocess_data()
    df_customer_features = run_sql_analytics(df_obs, future_targets)
    run_spark_pipeline(df_customer_features)
