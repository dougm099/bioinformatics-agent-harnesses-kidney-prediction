import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Read the full dataset
file_path = "/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv"
df = pd.read_csv(file_path)

print("Dataset Overview:")
print(f"Total samples: {df.shape[0]}")
print(f"Total features: {df.shape[1]-1} (excluding sample_id)")
print(f"Label distribution:")
print(df['label'].value_counts())

print("\nMissing values:")
missing_data = df.isnull().sum()
print(f"Total missing values: {missing_data.sum()}")

print("\nSample labels:")
print(df['label'].value_counts())

print("\nFirst few rows:")
print(df.head(3))

# Check for any columns with all zero values
zero_cols = (df.drop('sample_id', axis=1) == 0).all()
print(f"\nColumns with all zero values: {zero_cols.sum()}")

# Check for columns with very low variance (potential issues)
print("\nChecking for low variance features...")
# Check a sample of features for variance
sample_features = df.drop('sample_id', columns=['label']).sample(n=100, random_state=42).columns
variances = df[sample_features].var()
low_var_features = variances[variances < 1e-6].index.tolist()
print(f"Features with very low variance (var < 1e-6): {len(low_var_features)}")

print("\nDataset summary:")
print(df.describe())