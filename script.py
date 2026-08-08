import pandas as pd
import numpy as np

csv_path = "data/raw/online_retail_II.csv"

print("--- Loading UK Online Retail Dataset ---")
df = pd.read_csv(csv_path, encoding="ISO-8859-1")

print(f"Total Transaction Rows: {len(df):,}")
print(f"Total Columns: {len(df.columns)}")
print("\n--- Column Names & Data Types ---")
print(df.dtypes)

print("\n--- First 5 Rows ---")
print(df.head())

df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
print(f"\nDate Range: From {df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}")
print(f"Unique Customers: {df['Customer ID'].nunique():,}")
print(f"Missing Customer IDs: {df['Customer ID'].isna().sum():,}")

df_clean = df[
    (df['Customer ID'].notna()) & 
    (df['Quantity'] > 0) & 
    (df['Price'] > 0)  
].copy()

df_clean['Customer ID'] = df_clean['Customer ID'].astype(int)
df_clean['TotalSpend'] = df_clean['Quantity'] * df_clean['Price']

print(f"\nCleaned Customer Transactions: {len(df_clean):,}")
print(f"Cleaned Unique Customers: {df_clean['Customer ID'].nunique():,}")

cutoff_date = pd.to_datetime('2011-09-01')
df_obs = df_clean[df_clean['InvoiceDate'] < cutoff_date].copy()
df_future = df_clean[df_clean['InvoiceDate'] >= cutoff_date].copy()

print(f"\nObservation Window (Dec 2009 - Aug 2011) Rows: {len(df_obs):,}")
print(f"Future Test Window (Sep 2011 - Dec 2011) Rows: {len(df_future):,}")

future_targets = df_future.groupby('Customer ID')['TotalSpend'].sum().reset_index()
future_targets.columns = ['Customer ID', 'future_spend_90d']

print(f"\nUnique Customers Active in Future Window: {len(future_targets):,}")
print(future_targets.head())

import duckdb

sql_rfm = """
    SELECT 
        "Customer ID",
        DATE_DIFF('day', MAX(InvoiceDate), CAST('2011-09-01' AS TIMESTAMP)) AS recency_days,
        COUNT(DISTINCT Invoice) AS frequency_orders,
        ROUND(SUM(TotalSpend), 2) AS monetary_spend,
        ROUND(SUM(TotalSpend) / COUNT(DISTINCT Invoice), 2) AS avg_basket_value
    FROM df_obs
    GROUP BY "Customer ID"
    ORDER BY monetary_spend DESC;
"""

df_rfm = duckdb.query(sql_rfm).df()

df_customer_features = pd.merge(df_rfm, future_targets, on='Customer ID', how='left')

df_customer_features['future_spend_90d'] = df_customer_features['future_spend_90d'].fillna(0.0)

df_customer_features['churn_90d'] = (df_customer_features['future_spend_90d'] == 0.0).astype(int)

print("\n--- SQL Customer RFM Features & Targets---")
print(f"Total Customer Records: {len(df_customer_features):,}")
print(f"Active Customers (Churn = 0): {(df_customer_features['churn_90d'] == 0).sum():,} ({(df_customer_features['churn_90d'] == 0).mean()*100:.1f}%)")
print(f"Churned Customers (Churn = 1): {(df_customer_features['churn_90d'] == 1).sum():,} ({(df_customer_features['churn_90d'] == 1).mean()*100:.1f}%)")
print("\n--- First 5 Customer Summary ---")
print(df_customer_features.head())


import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, round as spark_round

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

print("\n--- PySpark Processed Customer Summary ---")
spark_processed.groupBy("is_vip_customer", "churn_90d").count().show()

df_final = spark_processed.toPandas()
parquet_path = "data/processed/customer_clv_features.parquet"
os.makedirs("data/processed", exist_ok=True)
df_final.to_parquet(parquet_path, index=False)

print(f"Exported PySpark Data Lake dataset to {parquet_path}")


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, mean_absolute_error, r2_score

# 1. Feature Columns (X) and Dual Targets (y_churn, y_spend)
feature_cols = ['recency_days', 'frequency_orders', 'monetary_spend', 'avg_basket_value']
X = df_final[feature_cols].values
y_churn = df_final['churn_90d'].values.reshape(-1, 1)
y_spend = df_final['future_spend_90d'].values.reshape(-1, 1)

# 2. Train / Test Split (80% Train, 20% Test)
X_train, X_test, yc_train, yc_test, ys_train, ys_test = train_test_split(
    X, y_churn, y_spend, test_size=0.2, random_state=42, stratify=y_churn
)

# 3. Feature & Target Scaling
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

ys_train_log = np.log1p(ys_train)
ys_test_log = np.log1p(ys_test)

X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
yc_train_t = torch.tensor(yc_train, dtype=torch.float32)
ys_train_t = torch.tensor(ys_train_log, dtype=torch.float32)

X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)

train_dataset = TensorDataset(X_train_t, yc_train_t, ys_train_t)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

# 4. Multi-Task PyTorch Neural Network Architecture
class MultiTaskCustomerNet(nn.Module):
    def __init__(self, input_dim):
        super(MultiTaskCustomerNet, self).__init__()
        self.shared_body = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.churn_head = nn.Linear(32, 1)   # Churn Logit
        self.spend_head = nn.Linear(32, 1)   # Log Future Spend
        
    def forward(self, x):
        features = self.shared_body(x)
        churn_logit = self.churn_head(features)
        spend_pred = self.spend_head(features)
        return churn_logit, spend_pred

criterion_churn = nn.BCEWithLogitsLoss()
criterion_spend = nn.MSELoss()

model = MultiTaskCustomerNet(input_dim=len(feature_cols))
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 5. Train Multi-Task Model (25 Epochs)
print("\n--- Training Multi-Task PyTorch Customer Model ---")
model.train()
for epoch in range(1, 26):
    total_loss = 0.0
    for batch_X, batch_yc, batch_ys in train_loader:
        optimizer.zero_grad()
        churn_logits, spend_preds = model(batch_X)
        
        loss_c = criterion_churn(churn_logits, batch_yc)
        loss_s = criterion_spend(spend_preds, batch_ys)
        
        loss = loss_c + loss_s
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:02d}/25 | Total Combined Loss: {total_loss / len(train_loader):.4f}")

# 6. Evaluate on Unseen Test Set
model.eval()
with torch.no_grad():
    test_churn_logits, test_spend_log_preds = model(X_test_t)
    
    churn_probs = torch.sigmoid(test_churn_logits).numpy()
    churn_preds = (churn_probs > 0.50).astype(int)
    
    spend_preds_actual = np.expm1(test_spend_log_preds.numpy())
    spend_preds_actual = np.maximum(0, spend_preds_actual)

print("\n--- Multi-Task Model Evaluation: 90-Day Churn Classification ---")
print(classification_report(yc_test, churn_preds, target_names=['Active (0)', 'Churned (1)']))
auc = roc_auc_score(yc_test, churn_probs)
print(f"Churn ROC-AUC Score: {auc:.4f}")

print("\n--- Multi-Task Model Evaluation: 90-Day Future Spend Regression ---")
mae = mean_absolute_error(ys_test, spend_preds_actual)
r2 = r2_score(ys_test, spend_preds_actual)
print(f"Future Spend Mean Absolute Error (MAE): £{mae:.2f}")
print(f"Future Spend R² Score: {r2:.4f}")

import os
os.makedirs("models", exist_ok=True)
model_path = "models/pytorch_customer_net.pth"
torch.save({
    'model_state_dict': model.state_dict(),
    'scaler_X': scaler_X,
    'feature_cols': feature_cols
}, model_path)
print(f"\n--- Saved Multi-Task PyTorch Customer Model to {model_path} ---")