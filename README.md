# Customer Lifetime Value (CLV) & Behavioral Churn Intelligence

An end-to-end Data Engineering, Analytical SQL, PySpark, and Multi-Task PyTorch Deep Learning system analyzing 1,067,371 authentic UK e-commerce transaction records to predict 90-day Customer Lifetime Value (€) and Behavioral Churn Risk.

---

## 📌 Project Overview & System Architecture

Customer retention and lifetime value forecasting are core growth drivers for e-commerce and retail businesses. This repository implements a production-grade customer intelligence pipeline:

1. **Data Ingestion & 90-Day Time-Splitting (`src/data_ingestion.py`):** Loads 1M+ transaction records, cleans missing customer IDs and cancellations, and performs a 90-day chronological split (Dec 2009 – Aug 2011 Observation Period vs. Sep – Dec 2011 Future Test Window).
2. **Analytical SQL Engine (`sql/` & `src/sql_analytics.py`):** Executes ANSI SQL queries via DuckDB:
   - **RFM Customer Aggregations:** Computes Recency days, Frequency order counts, Monetary spend, and Average Basket Value.
   - **Cohort Spending Brackets:** Groups customers into monetary risk tiers.
3. **Big Data & Data Lake Pipeline (`src/spark_pipeline.py`):** Initializes a local **PySpark** session to compute a Customer Health Index and VIP customer flags, exporting compressed **Parquet** files (`data/processed/customer_clv_features.parquet`).
4. **Multi-Task PyTorch Neural Network (`src/train_pytorch_model.py`):** Trains a Multi-Task Deep Neural Network (`MultiTaskCustomerNet`) with shared representations predicting both **90-Day Churn Risk (BCE Loss)** and **90-Day Future Spend (MSE Loss)**. Achieves a **ROC-AUC of 0.8023** and **82% Churn Recall**.
5. **Automated Customer Intelligence Microservice (`src/customer_risk_service.py`):** A real-time background service that screens customer profiles and triggers automated marketing intervention rules (`SAVE_VIP_SEND_25GBP_PROMO`, `VIP_LOYAL_EARLY_ACCESS`, `STANDARD_CHURN_REENGAGE`).

---

## 🛠️ Tech Stack & Skills Demonstrated

- **Languages & Core:** Python 3.12+, ANSI SQL
- **Data Manipulation & Querying:** Pandas, NumPy, DuckDB
- **Big Data & Data Lake:** PySpark, Apache Spark, Parquet Storage Format
- **Machine Learning & Deep Learning:** PyTorch (`nn.Module`, Multi-Task Learning, Tensors), Scikit-Learn (`StandardScaler`, `roc_auc_score`, `r2_score`, `mean_absolute_error`)
- **Microservices & Event Screening:** Python Background Microservice Architecture

---

## 📊 Directory Structure

```text
ecommerce_clv_analytics/
├── data/
│   ├── raw/                              # Authentic UK Online Retail II CSV (94.8MB)
│   └── processed/                        # Compressed Parquet Data Lake file
├── models/
│   └── pytorch_customer_net.pth          # Saved Multi-Task PyTorch model weights & scalers
├── sql/
│   ├── 01_rfm_customer_summary.sql       # SQL Query 1: Customer RFM Aggregations
│   └── 02_cohort_spending.sql            # SQL Query 2: Cohort Spending Brackets
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py                 # Data cleaning & 90-day time-split logic
│   ├── sql_analytics.py                  # DuckDB SQL execution module
│   ├── spark_pipeline.py                 # PySpark feature transformations & Parquet export
│   ├── train_pytorch_model.py            # Multi-Task PyTorch model & persistence
│   └── customer_risk_service.py          # Real-time automated customer microservice
├── main.py                               # Master End-to-End Orchestration Script
├── requirements.txt                      # Dependencies
└── README.md                             # Technical Documentation
```

---

## 🚀 How to Run the Project

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/your-username/ecommerce_clv_analytics.git
cd ecommerce_clv_analytics
pip install -r requirements.txt
```

### 2. Execute Full End-to-End Pipeline
```bash
python main.py
```

### 3. Run Automated Customer Microservice
```bash
python src/customer_risk_service.py
```

---

## 🎯 PyTorch Model Evaluation Results

- **Multi-Task Architecture:** Shared Hidden Representation (`Linear(4, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 32) -> ReLU`) with dual task output heads (`churn_head` & `spend_head`).
- **Evaluation Metrics:**
  - **Churn Classification ROC-AUC:** **0.8023** (80.23%)
  - **Churn Recall:** **0.82** (Caught 82% of all churned customers)
  - **Future Spend MAE:** **£559.93** ($R^2 = 0.2369$)
