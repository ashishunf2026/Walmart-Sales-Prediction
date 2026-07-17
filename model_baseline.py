# model_baseline.py
"""
Train and predict using ARIMA on Walmart data:
- Load train/test CSV
- Train ARIMA on Weekly_Sales
- Forecast on test data
- Save predictions CSV
- Print MSE, RMSE, and first 5 predictions
"""

import pandas as pd
import argparse
import os
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import numpy as np

def run_arima(train_path, test_path, out_dir):
    print("🚀 Script started...")

    
    print(f"Loading train CSV: {train_path}")
    train_df = pd.read_csv(train_path)
    print(f"Loading test CSV: {test_path}")
    test_df = pd.read_csv(test_path)

    print("✅ Train and test data loaded successfully!")
    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)

    
    train_df = train_df.sort_values(by=['Year','Month','Week']).reset_index(drop=True)
    test_df = test_df.sort_values(by=['Year','Month','Week']).reset_index(drop=True)

    train_sales = train_df['Weekly_Sales'].values
    test_sales = test_df['Weekly_Sales'].values

    print("\n⏳ Training ARIMA model...")
    model = ARIMA(train_sales, order=(2,1,2))
    model_fit = model.fit()
    print("✅ Model trained successfully!")

    forecast = model_fit.forecast(steps=len(test_sales))
    print("✅ Forecast complete!")

    mse = mean_squared_error(test_sales, forecast)
    rmse = np.sqrt(mse)
    print(f"\n📊 Mean Squared Error (MSE): {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")


    os.makedirs(out_dir, exist_ok=True)
    predictions_df = test_df.copy()
    predictions_df['Predicted_Sales_ARIMA'] = forecast
    out_file = os.path.join(out_dir, "predictions_arima.csv")
    predictions_df.to_csv(out_file, index=False)
    print(f"\n✅ Forecast results saved to: {out_file}")

    print("\nFirst 5 actual vs predicted sales:")
    for actual, pred in zip(test_sales[:5], forecast[:5]):
        print(f"Actual: {actual:.2f} | Predicted: {pred:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ARIMA model on Walmart data")
    parser.add_argument("--train", type=str, required=True, help="Path to processed train CSV")
    parser.add_argument("--test", type=str, required=True, help="Path to processed test CSV")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save outputs")
    args = parser.parse_args()

    run_arima(args.train, args.test, args.out_dir)
