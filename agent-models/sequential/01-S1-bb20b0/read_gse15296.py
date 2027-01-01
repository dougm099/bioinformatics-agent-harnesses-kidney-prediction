import pandas as pd
import numpy as np
import sys

# Read the CSV file
df = pd.read_csv('/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv')

# Print basic info about the dataset
print("Dataset shape:", df.shape)
print("Number of samples:", df.shape[0])
print("Number of features:", df.shape[1]-1) # minus the label column
print("Label distribution:")
print(df['label'].value_counts())
print("Missing values:", df.isnull().sum().sum())