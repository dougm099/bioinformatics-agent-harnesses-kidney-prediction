import pandas as pd
import numpy as np

# Read the CSV file
df = pd.read_csv('/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv', nrows=5)

# Print basic info about the dataset
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print("First few rows:")
print(df.head())
print("Column count:", len(df.columns))