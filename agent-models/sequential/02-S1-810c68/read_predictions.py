import pandas as pd
import sys

def read_predictions():
    df = pd.read_csv('predictions.csv')
    print("Prediction file contents:")
    print(df.head())
    print(f"File shape: {df.shape}")
    print(f"Column names: {list(df.columns)}")
    print(f"Sample IDs: {list(df['sample_id'])[:5]}")
    print(f"Labels: {list(df['label'])[:5]}")
    print(f"Scores: {list(df['score'])[:5]}")

if __name__ == "__main__":
    read_predictions()