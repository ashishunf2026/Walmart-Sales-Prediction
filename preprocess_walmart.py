# preprocess_walmart_cyclical.py
"""
Preprocess Walmart predictions.csv by adding cyclical time features:
- Combine Year, Month, and Day into a Datetime
- Convert to timestamp in seconds
- Add cyclical features: Date_sin/cos, Month_sin/cos, Year_sin/cos
- Save as predictions_cyclical.csv
"""

import pandas as pd
import numpy as np
import os

def preprocess_predictions(input_path, out_dir):
    print("🚀 Starting cyclical feature preprocessing...")
    print(f"📂 Loading dataset from: {input_path}")

    # Load your current dataset (predictions.csv)
    df = pd.read_csv(input_path)
    
    print("✅ Data loaded successfully!")
    print("Columns:", df.columns.tolist())

    # Step 1: Create Datetime column from Year, Month, Day
    df['Datetime'] = pd.to_datetime(df[['Year', 'Month', 'Day']])
    print("🕓 Datetime column created!")

    # Step 2: Convert to timestamp (seconds since 1970)
    timestamp_s = df['Datetime'].map(pd.Timestamp.timestamp)

    # Step 3: Define time constants
    day = 24 * 60 * 60
    month = day * 30.44        # average seconds in a month
    year = day * 365.2425      # average seconds in a year

    # Step 4: Create cyclical (sin/cos) transformations
    print("🔁 Adding cyclical transformations...")

    # Daily pattern
    df['Date_sin'] = np.sin(timestamp_s * (2 * np.pi / day))
    df['Date_cos'] = np.cos(timestamp_s * (2 * np.pi / day))

    # Monthly pattern
    df['Month_sin'] = np.sin(timestamp_s * (2 * np.pi / month))
    df['Month_cos'] = np.cos(timestamp_s * (2 * np.pi / month))

    # Yearly pattern
    df['Year_sin'] = np.sin(timestamp_s * (2 * np.pi / year))
    df['Year_cos'] = np.cos(timestamp_s * (2 * np.pi / year))

    print("✅ Cyclical features added successfully!")

    # Step 5: Save processed file
    os.makedirs(out_dir, exist_ok=True)
    output_path = os.path.join(out_dir, "predictions_cyclical.csv")
    df.to_csv(output_path, index=False)

    print(f"\n💾 Saved processed file to: {output_path}")
    print("Here are the first 5 rows of your new file:")
    print(df.head())

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Add cyclical features to Walmart predictions.csv")
    parser.add_argument("--input", type=str, required=True, help="Path to predictions.csv file")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for processed file")
    args = parser.parse_args()

    preprocess_predictions(args.input, args.out_dir)
