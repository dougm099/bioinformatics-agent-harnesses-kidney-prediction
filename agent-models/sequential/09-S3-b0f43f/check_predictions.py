import pandas as pd
import sys

# Read the predictions file
df = pd.read_csv('predictions.csv')
print("Prediction file structure:")
print(df.head())
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Sample IDs: {list(df['sample_id'])[:5]}")
print(f"Labels: {list(df['label'])[:5]}")
print(f"Scores: {list(df['score'])[:5]}")