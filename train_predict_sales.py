# train_predict_sales.py
"""
Train a predictive model on Walmart sales data with cyclical features.
Output: sales_predictions.csv
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import os

def train_and_predict(input_path, out_dir):
    print("🚀 Loading preprocessed dataset...")
    df = pd.read_csv(input_path)
    print("✅ Dataset loaded successfully! Shape:", df.shape)

    # Define features (exclude target column)
    target_col = "Weekly_Sales"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("🧠 Training Random Forest model...")
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    print("✅ Model trained successfully!")

    # Predict on test set
    y_pred = model.predict(X_test)

    # Evaluate model
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"📊 Mean Squared Error: {mse:.2f}")
    print(f"📈 R² Score: {r2:.4f}")

    # Save predictions
    results = X_test.copy()
    results["Actual_Sales"] = y_test
    results["Predicted_Sales"] = y_pred

    os.makedirs(out_dir, exist_ok=True)
    output_path = os.path.join(out_dir, "sales_predictions.csv")
    results.to_csv(output_path, index=False)

    print(f"\n💾 Predictions saved to: {output_path}")
    print("Here are the first few predictions:")
    print(results.head())

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train and predict Walmart sales using cyclical features")
    parser.add_argument("--input", type=str, required=True, help="Path to predictions_cyclical.csv file")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for predictions")
    args = parser.parse_args()

    train_and_predict(args.input, args.out_dir)
