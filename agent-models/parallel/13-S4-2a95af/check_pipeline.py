import pandas as pd
import sys

# Check that the pipeline created a predictions file
try:
    df = pd.read_csv('predictions.csv')
    print("Prediction file created successfully")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"First few rows:\n{df.head()}")
except Exception as e:
    print(f"Error reading predictions file: {e}")