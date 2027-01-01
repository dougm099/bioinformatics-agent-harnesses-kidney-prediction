import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import sys

# Read the data
data_path = sys.argv[1] if len(sys.argv) > 1 else None
if data_path is None:
    raise ValueError("Data path must be provided as argument")

df = pd.read_csv(data_path)
print(f"Data shape: {df.shape}")
print(f"First few columns: {df.columns[:5].tolist()}")

# Extract features and labels
X = df.drop(columns=['sample_id', 'label'])
y = df['label']

# Create pipeline with feature selection and classifier
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('feature_selection', SelectKBest(f_classif, k=100)),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
])

# Perform cross-validation to get out-of-fold predictions
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_pred_proba = cross_val_predict(pipeline, X, y, cv=cv, method='predict_proba')[:, 1]

# Create predictions DataFrame
predictions_df = pd.DataFrame({
    'sample_id': df['sample_id'],
 'label': df['label'],
 'score': y_pred_proba
})

# Write predictions to file
output_path = sys.argv[2] if len(sys.argv) > 2 else 'predictions.csv'
predictions_df.to_csv(output_path, index=False)
print(f"Pipeline executed successfully, output written to {output_path}")