import pandas as pd
import sys

def main():
    try:
        df = pd.read_csv("predictions.csv")
        print("Columns:", df.columns.tolist())
        print("Shape:", df.shape)
        print("First few rows:")
        print(df.head())
    except Exception as e:
        print(f"Error reading file: {e}")

if __name__ == "__main__":
    main()