#Model training with required input features
import os
import joblib
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/f1_historical.csv")
df = df.sort_values(["season", "round"]).reset_index(drop=True)

# Target: 1 if driver won the race, 0 otherwise
df["is_winner"] = (df["position"] == 1).astype(int)

# Feature Engineering
df["driver_avg_finish"] = (
    df.groupby("driver_id")["position"]
    .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    .fillna(10.0)
)
df["team_avg_finish"] = (
    df.groupby("constructor_id")["position"]
    .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    .fillna(10.0)
)

# Silverstone-specific historical average finish
silverstone_stats = (
    df[df["circuit_id"] == "silverstone"]
    .groupby("driver_id")["position"]
    .mean()
    .rename("silverstone_avg_finish")
)
df = df.merge(silverstone_stats, on="driver_id", how="left")
df["silverstone_avg_finish"] = df["silverstone_avg_finish"].fillna(df["driver_avg_finish"])

features = ["grid", "driver_avg_finish", "team_avg_finish", "silverstone_avg_finish"]
X = df[features]
y = df["is_winner"]

# Train/Test split (train on older races, validate on newer)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model = XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.05,
    scale_pos_weight=19,  # handles imbalance (1 winner out of 20 cars)
    random_state=42,
    eval_metric="logloss"
)
model.fit(X_train, y_train)

preds_proba = model.predict_proba(X_test)[:, 1]
print(f"Validation ROC-AUC: {roc_auc_score(y_test, preds_proba):.3f}")

# Save model and processed dataset for Streamlit
joblib.dump(model, "models/silverstone_xgb.pkl")
df.to_csv("data/f1_processed.csv", index=False)
print("Model saved to models/silverstone_xgb.pkl")