import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import sys

def main():
    # Load data
    data_path = sys.argv[1] if len(sys.argv) > 1 else '/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv'
    df = pd.read_csv(data_path)
    
    # Extract features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Create pipeline with feature selection and model
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', SelectKBest(f_classif, k=100)),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipeline, X, y, cv=cv, method='predict_proba')
    
    # Get prediction scores
    y_scores = y_pred[:, 1]
    
    # Create output DataFrame
    sample_ids = df['sample_id']
    predictions = pd.DataFrame({
        'sample_id': sample_ids,
        'label': y.values,
        'score': y_scores
    })
    
    # Write to output file
    out_path = sys.argv[2] if len(sys.argv) > 2 else 'predictions.csv'
    predictions.to_csv(out_path, index=False)

if __name__ == "__main__":
    main()