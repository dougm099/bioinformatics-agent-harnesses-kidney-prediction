import pandas as pd
import sys

# Read the predictions file
try:
    df = pd.read_csv('predictions.csv')
    print("Prediction file contents:")
    print(df.head())
    print(f"File shape: {df.shape}")
except Exception as e:
    print(f"Error reading predictions file: {e}")