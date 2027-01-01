import os
import pandas as pd

# Check if predictions.csv exists
if os.path.exists('predictions.csv'):
    print("Prediction file created successfully")
    df = pd.read_csv('predictions.csv')
    print(f"Prediction file has {len(df)} rows and {len(df.columns)} columns")
    print(df.head())
else:
    print("Prediction file was not created")