import os
import sys
import time
import torch
import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from train_pytorch_model import MultiTaskCustomerNet

def run_automated_customer_service(sample_count=10):
    print("=========================================================")
    print("AUTOMATED REAL-TIME CUSTOMER INTELLIGENCE MICROSERVICE")
    print("=========================================================")
    
    model_path = "models/pytorch_customer_net.pth"
    checkpoint = torch.load(model_path, weights_only=False)
    
    feature_cols = checkpoint['feature_cols']
    scaler_X = checkpoint['scaler_X']
    
    model = MultiTaskCustomerNet(input_dim=len(feature_cols))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    df = pd.read_parquet("data/processed/customer_clv_features.parquet")
    
    # Sample a mix of active and churned customers
    sample_df = pd.concat([
        df[df['churn_90d'] == 1].sample(n=min(5, (df['churn_90d']==1).sum()), random_state=42),
        df[df['churn_90d'] == 0].sample(n=sample_count - 5, random_state=42)
    ]).sample(frac=1.0, random_state=42)

    print(f"\nScreening {len(sample_df)} customer profiles for churn risk & future spend...\n")
    print(f"{'CUST ID':<10} | {'RECENCY':<10} | {'HIST SPEND':<12} | {'CHURN RISK':<12} | {'EST 90D SPEND':<14} | {'AUTOMATED MARKETING ACTION':<30}")
    print("-" * 105)

    for idx, row in sample_df.iterrows():
        cust_id = int(row['Customer ID'])
        raw_x = row[feature_cols].values.reshape(1, -1)
        scaled_x = scaler_X.transform(raw_x)
        tensor_x = torch.tensor(scaled_x, dtype=torch.float32)

        with torch.no_grad():
            churn_logit, spend_log_pred = model(tensor_x)
            churn_prob = torch.sigmoid(churn_logit).item()
            est_spend = np.expm1(spend_log_pred.item())
            est_spend = max(0.0, est_spend)

        churn_risk_pct = churn_prob * 100.0
        hist_spend = row['monetary_spend']
        recency = int(row['recency_days'])

        # Automated Business Strategy Rules
        if hist_spend > 2000.0 and churn_risk_pct >= 60.0:
            action = "SAVE_VIP_SEND_25GBP_PROMO"
        elif hist_spend > 2000.0 and churn_risk_pct < 60.0:
            action = "VIP_LOYAL_EARLY_ACCESS"
        elif churn_risk_pct >= 70.0:
            action = "STANDARD_CHURN_REENGAGE"
        else:
            action = "STANDARD_NEWSLETTER"

        print(f"CUST-{cust_id:<5} | {recency:<4} days  | EUR {hist_spend:<8.2f} | {churn_risk_pct:>9.1f}%   | EUR {est_spend:<10.2f} | {action:<30}")
        time.sleep(0.2)

    print("-" * 105)
    print("Automated customer risk screening completed successfully.")

if __name__ == "__main__":
    run_automated_customer_service()
