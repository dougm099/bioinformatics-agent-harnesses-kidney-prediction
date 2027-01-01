import pandas as pd
import numpy as np
import sys

# Read the CSV file
df = pd.read_csv(sys.argv[1])

# Print basic info
print("Dataset shape:", df.shape)
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# Check for missing values
missing_values = df.isnull().sum()
print("Columns with missing values:")
print(missing_values[missing_values > 0])

# Check label distribution
print("\nLabel distribution:")
print(df['label'].value_counts())

# Check data types
print("\nData types:")
print(df.dtypes.value_counts())

# Check sample IDs
print("\nSample IDs:")
print(df['sample_id'].head())