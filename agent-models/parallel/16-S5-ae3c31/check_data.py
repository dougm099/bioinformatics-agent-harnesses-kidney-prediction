import pandas as pd
import sys

def main():
    # Read the data file
    df = pd.read_csv('/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv')
    
    # Check the structure
    print("Data file structure:")
    print(df.head())
    print("\nShape:", df.shape)
    print("\nColumn names:", df.columns.tolist())
    print("\nLabel distribution:")
    print(df['label'].value_counts())

if __name__ == '__main__':
    main()