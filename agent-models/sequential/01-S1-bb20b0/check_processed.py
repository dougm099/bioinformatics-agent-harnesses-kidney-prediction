import pandas as pd
import numpy as np

# Check the processed data
df = pd.read_csv('processed_data.csv')
print(f"Processed data shape: {df.shape}")
print(f"First few rows: \n{df.head()}")