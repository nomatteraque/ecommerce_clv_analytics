import pandas as pd
import numpy as np
import os

def load_and_preprocess_data(csv_path=None, cutoff_date_str='2011-09-01'):
    """
    Loads authentic UK Online Retail dataset (1,067,371 rows),
    cleans missing Customer IDs and cancellations/returns,
    and performs 90-day chronological time-splitting.
    """
    if csv_path is None:
        if os.path.exists("online_retail_II.csv"):
            csv_path = "online_retail_II.csv"
        elif os.path.exists("data/raw/online_retail_II.csv"):
            csv_path = "data/raw/online_retail_II.csv"
        else:
            raise FileNotFoundError("Could not locate online_retail_II.csv in project folder.")

    print("--- 1. Loading UK Online Retail Dataset ---")
    df = pd.read_csv(csv_path, encoding="ISO-8859-1")
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

    # Clean missing Customer IDs and cancellations/returns
    df_clean = df[
        (df['Customer ID'].notna()) & 
        (df['Quantity'] > 0) & 
        (df['Price'] > 0)
    ].copy()

    df_clean['Customer ID'] = df_clean['Customer ID'].astype(int)
    df_clean['TotalSpend'] = df_clean['Quantity'] * df_clean['Price']

    # Chronological Time-Splitting
    cutoff_date = pd.to_datetime(cutoff_date_str)
    df_obs = df_clean[df_clean['InvoiceDate'] < cutoff_date].copy()
    df_future = df_clean[df_clean['InvoiceDate'] >= cutoff_date].copy()

    # Ground-Truth 90-Day Future Targets
    future_targets = df_future.groupby('Customer ID')['TotalSpend'].sum().reset_index()
    future_targets.columns = ['Customer ID', 'future_spend_90d']

    print(f"Loaded {len(df):,} raw transaction rows.")
    print(f"Cleaned Transactions: {len(df_clean):,} across {df_clean['Customer ID'].nunique():,} unique customers.")
    print(f"Observation Window (Dec 2009 - Aug 2011) Rows: {len(df_obs):,}")
    print(f"Future Test Window (Sep 2011 - Dec 2011) Rows: {len(df_future):,}")

    return df_obs, future_targets

if __name__ == "__main__":
    df_obs, future_targets = load_and_preprocess_data()
    print(future_targets.head())
