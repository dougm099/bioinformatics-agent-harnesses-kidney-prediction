import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    # Load data
    df = pd.read_csv(args.data)
    X = df.drop(columns=['sample_id', 'label'])
    y = df['label']

    # Create pipeline
    pipeline = Pipeline([
        ('variance_threshold', VarianceThreshold(threshold=0.01)),
        ('feature_selection', SelectKBest(f_classif, k=1000)),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])

    # Cross-validation predictions
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipeline, X, y, cv=cv, method='predict_proba')
    y_pred = y_pred[:, 1]  # Get probability of positive class

    # Create output DataFrame
    output_df = pd.DataFrame({
        'sample_id': df['sample_id'],
        'label': df['label'],
        'score': y_pred
    })

    # Write to file
    output_df.to_csv(args.out, index=False)

if __name__ == '__main__':
    main()
