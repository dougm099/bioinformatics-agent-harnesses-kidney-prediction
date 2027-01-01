import pandas as pd
import numpy as np
import sys

# Read the CSV file
df = pd.read_csv(sys.argv[1])

# Print basic info about the dataset
print("Dataset shape:", df.shape)
print("Number of samples:", df.shape[0])
print("Number of features (excluding sample_id):", df.shape[1]-1)
print("Number of columns:", df.shape[1])

# Check for missing values
print("\nMissing values per column:")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])

# Check class distribution
print("\nClass distribution:")
print(df['label'].value_counts())

# Check sample_id column
print("\nSample_id column:")
print(df['sample_id'].head())

# Check first few rows
print("\nFirst few rows:")
print(df.head())

# Check data types
print("\nData types:")
print(df.dtypes)

# Check for any columns with all zero values
zero_cols = (df.drop(columns=['sample_id']).apply(lambda x: x.sum() == 0).sum())
print(f"\nNumber of columns with all zero values: {zero_cols}")