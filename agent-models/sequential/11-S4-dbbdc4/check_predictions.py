import pandas as pd
import sys

# Read the predictions file
df = pd.read_csv('predictions.csv')

# Display basic info about the predictions
print("Prediction file shape:", df.shape)
print("First few rows:")
print(df.head())
print("\nColumn names:", df.columns.tolist())
print("\nLabel distribution:")
print(df['label'].value_counts())