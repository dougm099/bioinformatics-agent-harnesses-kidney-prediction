import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
import sys

# Read the data
df = pd.read_csv(sys.argv[1])

# Separate features and labels
X = df.drop(['sample_id', 'label'], axis=1)
y = df['label']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Use SelectKBest with f_classif to select top features
# We'll select 1000 features as a starting point
selector = SelectKBest(score_func=f_classif, k=1000)
X_selected = selector.fit_transform(X_scaled, y)

print(f"Original feature count: {X.shape[1]}")
print(f"Selected feature count: {X_selected.shape[1]}")
print(f"Feature selection reduced dimensionality from {X.shape[1]} to {X_selected.shape[1]} features")

# Save selected features for later use
selected_features = selector.get_support(indices=True)
feature_names = X.columns[selected_features]

# Save the selected features to a file for use in model training
feature_list = feature_names.tolist()
with open('selected_features.txt', 'w') as f:
    for feature in feature_list:
        f.write(f"{feature}\n")

print(f"Selected {len(feature_list)} features")