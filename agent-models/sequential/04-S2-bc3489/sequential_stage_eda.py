import pandas as pd
import numpy as np
import sys
from collections import Counter

# Read the data
df = pd.read_csv(sys.argv[1])

# Basic info about the dataset
print("Dataset shape:", df.shape)
print("Number of samples:", df.shape[0])
print("Number of features (excluding sample_id):", df.shape[1]-1)
print("Number of labels:", df['label'].nunique())
print("Label distribution:")
print(df['label'].value_counts())

# Check for missing values
print("\nMissing values per column:")
missing_counts = df.isnull().sum()
missing_percent = (missing_counts / len(df)) * 100
missing_info = pd.DataFrame({
    'missing_count': missing_counts,
    'missing_percent': missing_percent
}).query('missing_count > 0')
if len(missing_info) > 0:
    print(missing_info.head(10))
else:
    print("No missing values found")

# Check for batch structure (if any)
print("\nSample IDs (first 5):")
print(df['sample_id'].head(5).tolist())

# Check if there's any obvious batch effect or grouping
print("\nDataset overview:")
print(df.describe())