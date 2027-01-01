import pandas as pd
import numpy as np
import os

# Check if we can read the CSV file
file_path = "/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv"

print("Checking file structure...")
try:
    df = pd.read_csv(file_path, nrows=5)
    print(f"File exists and can be read")
    print(f"Columns: {list(df.columns[:5])}")
    print(f"Shape: {df.shape}")
except Exception as e:
    print(f"Error reading file: {e}")