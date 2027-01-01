import pandas as pd
import sys

# Read the predictions file
df = pd.read_csv('predictions.csv')

# Check the structure
print("Output file structure:")
print(df.head())
print(f"Columns: {list(df.columns)}")
print(f"Shape: {df.shape}")
print(f"Sample IDs: {list(df['sample_id'][:5])}")
print(f"Labels: {list(df['label'][:5])}")
print(f"Score range: {df['score'].min()} to {df['score'].max()}")