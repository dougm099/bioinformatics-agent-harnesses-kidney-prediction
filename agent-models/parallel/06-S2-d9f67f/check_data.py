import pandas as pd
import sys

# Read the data
df = pd.read_csv(sys.argv[1], index_col=0)
print(f"Data shape: {df.shape}")
print(f"Label distribution:\n{df['label'].value_counts()}")
print(f"First few columns: {df.columns[:5].tolist()}")