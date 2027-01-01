import pandas as pd
import os

# Check if file exists
if os.path.exists('predictions.csv'):
    print("File exists")
    df = pd.read_csv('predictions.csv')
    print(f"File shape: {df.shape}")
    print("First few rows:")
    print(df.head())
else:
    print("File does not exist")