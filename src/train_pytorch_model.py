import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, mean_absolute_error, r2_score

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

def train_and_save_pytorch_model(df_final, model_save_path="models/pytorch_customer_net.pth", epochs=25):
    """
    Trains a Multi-Task Deep Neural Network in PyTorch predicting both
    90-Day Churn Risk (BCE Loss) and 90-Day Expected Future Spend (MSE Loss).
    """
    print("\n--- 4. Training Multi-Task PyTorch Customer Model ---")

    feature_cols = ['recency_days', 'frequency_orders', 'monetary_spend', 'avg_basket_value']
    X = df_final[feature_cols].values
    y_churn = df_final['churn_90d'].values.reshape(-1, 1)
    y_spend = df_final['future_spend_90d'].values.reshape(-1, 1)

    X_train, X_test, yc_train, yc_test, ys_train, ys_test = train_test_split(
        X, y_churn, y_spend, test_size=0.2, random_state=42, stratify=y_churn
    )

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

    criterion_churn = nn.BCEWithLogitsLoss()
    criterion_spend = nn.MSELoss()

    model = MultiTaskCustomerNet(input_dim=len(feature_cols))
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for epoch in range(1, epochs + 1):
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
            print(f"Epoch {epoch:02d}/{epochs} | Total Combined Loss: {total_loss / len(train_loader):.4f}")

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

    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler_X': scaler_X,
        'feature_cols': feature_cols
    }, model_save_path)
    print(f"Saved Multi-Task PyTorch Customer Model to {model_save_path}")

    return model, auc, mae, r2

if __name__ == "__main__":
    import pandas as pd
    df_final = pd.read_parquet("data/processed/customer_clv_features.parquet")
    train_and_save_pytorch_model(df_final)
