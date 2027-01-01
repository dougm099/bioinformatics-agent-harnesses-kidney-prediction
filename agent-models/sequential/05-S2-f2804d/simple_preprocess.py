import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
import sys

# Read the data
df = pd.read_csv("/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv")

# Separate features and labels
X = df.drop(['sample_id', 'label'], axis=1)
y = df['label']

# Handle missing values (if any)
X = X.fillna(0)

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Select top features using SelectKBest with f_classif
# We'll select the top 1000 features
selector = SelectKBest(score_func=f_classif, k=1000)
X_selected = selector.fit_transform(X_scaled, y)

# Save the preprocessed data
preprocessed_df = pd.DataFrame(X_selected)
preprocessed_df['label'] = y.values
preprocessed_df['sample_id'] = df['sample_id'].values

# Save to file
preprocessed_df.to_csv("preprocessed_data.csv", index=False)
print("Preprocessing completed successfully")