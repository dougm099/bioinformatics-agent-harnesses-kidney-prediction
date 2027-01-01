import pandas as pd
import numpy as np
import sys

# Read the CSV file
df = pd.read_csv('/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv')

# Print basic info about the dataset
print("Dataset shape:", df.shape)
print("Number of samples:", df.shape[0])
print("Number of features:", df.shape[1]-1) # excluding sample_id column

# Check label distribution
print("\nLabel distribution:")
print(df['label'].value_counts())

# Check for missing values
print("\nMissing values per column:")
missing_counts = df.isnull().sum()
print(missing_counts[missing_counts > 0])

# Check data types
print("\nData types:")
print(df.dtypes.value_counts())

# Check sample_id column
print("\nSample_id column:")
print(df['sample_id'].head(5))