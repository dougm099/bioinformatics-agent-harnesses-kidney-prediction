import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
import sys

# Read the data
df = pd.read_csv(sys.argv[1])

# Get list of selected features
with open('selected_features.txt', 'r') as f:
    feature_list = [line.strip() for line in f.readlines()]

# Select only the selected features
X = df[feature_list]
y = df['label']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Use cross-validation to get out-of-fold predictions
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Train model and get cross-validation predictions
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
y_pred = cross_val_predict(rf_model, X_scaled, y, cv=cv, method='predict_proba')[:, 1]

# Create predictions DataFrame
predictions = pd.DataFrame({
    'sample_id': df['sample_id'],
    'label': df['label'],
    'score': y_pred
})

# Write predictions to file
predictions.to_csv('predictions.csv', index=False)

# Calculate AUROC
auroc = roc_auc_score(y, y_pred)
print(f"Cross-validation AUROC: {auroc:.4f}")