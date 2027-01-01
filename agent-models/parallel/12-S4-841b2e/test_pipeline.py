import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import sys

# Load data
df = pd.read_csv('/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv')

# Separate features and labels
X = df.drop(['sample_id', 'label'], axis=1)
y = df['label']

# Create pipeline with feature selection and logistic regression
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('selector', SelectKBest(f_classif, k=500)),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000, C=0.1))
])

# Use cross-validation to get out-of-fold predictions
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_pred = cross_val_predict(pipeline, X, y, cv=cv, method='predict_proba')

print("Pipeline executed successfully")
print(f"Input shape: {X.shape}")
print(f"Output shape: {y_pred.shape}")
print(f"First few predictions: {y_pred[:5]}")