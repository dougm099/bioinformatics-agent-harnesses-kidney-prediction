import pandas as pd
import sys

# Check if we can read the data file
try:
    data_path = "/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv"
    df = pd.read_csv(data_path, nrows=5)
    print("Successfully read data")
    print(df.head())
except Exception as e:
    print(f"Error reading data: {e}")