import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

from utils.preprocess import load_data, clean_data, feature_engineering, get_features


# ── Paths ──────────────────────────────────────────────────────────────────────
TRAIN_PATH = "data/train.csv"
STORE_PATH = "data/store.csv"
MODEL_PATH = "model/xgb_model.pkl"


def rmspe(y_true, y_pred):
    """Root Mean Squared Percentage Error — Rossmann's official metric."""
    mask = y_true != 0
    return np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2))


def train():
    print(" Loading data...")
    df = load_data(TRAIN_PATH, STORE_PATH)

    print(" Cleaning data...")
    df = clean_data(df)

    print("  Engineering features...")
    df = feature_engineering(df)

    features = get_features()
    X = df[features]
    y = df["Sales"]

    # Train / validation split — last 6 weeks as validation
    split_date = df["Date"].max() - pd.Timedelta(weeks=6)
    train_mask = df["Date"] <= split_date

    X_train, X_val = X[train_mask], X[~train_mask]
    y_train, y_val = y[train_mask], y[~train_mask]

    print(f"   Train size : {len(X_train):,}")
    print(f"   Val size   : {len(X_val):,}")

    # ── Baseline: Linear Regression ───────────────────────────────────────────
    print("\n Training baseline (Linear Regression)...")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_val)
    lr_rmse = np.sqrt(mean_squared_error(y_val, lr_preds))
    print(f"   Baseline RMSE  : {lr_rmse:,.2f}")
    print(f"   Baseline RMSPE : {rmspe(y_val.values, lr_preds):.4f}")

    # ── XGBoost ───────────────────────────────────────────────────────────────
    print("\n Training XGBoost...")
    xgb = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)

    xgb_preds = xgb.predict(X_val)
    xgb_rmse = np.sqrt(mean_squared_error(y_val, xgb_preds))
    xgb_rmspe = rmspe(y_val.values, xgb_preds)

    print(f"\n XGBoost RMSE  : {xgb_rmse:,.2f}")
    print(f" XGBoost RMSPE : {xgb_rmspe:.4f}")
    print(f" RMSE improvement over baseline: {((lr_rmse - xgb_rmse) / lr_rmse * 100):.1f}%")

    # ── Save model ────────────────────────────────────────────────────────────
    os.makedirs("model", exist_ok=True)
    joblib.dump(xgb, MODEL_PATH)
    print(f"\n Model saved to {MODEL_PATH}")

    # Save feature importance
    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": xgb.feature_importances_
    }).sort_values("Importance", ascending=False)
    importance_df.to_csv("model/feature_importance.csv", index=False)
    print(" Feature importance saved to model/feature_importance.csv")


if __name__ == "__main__":
    train()
