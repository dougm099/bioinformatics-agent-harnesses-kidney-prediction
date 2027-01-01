import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_predict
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
    df = df.dropna(axis=1, how='all')
    df = df.dropna(axis=0, how='all')
    df = df.dropna(axis=1, how='all')
    df = df.dropna(axis=0, how='all')

    # Separate features and labels
    y = df['label'].values
    X = df.drop(columns=['sample_id', 'label']).values

    # Handle missing values in features
    X = np.nan_to_num(X)

    # Feature selection
    selector = SelectKBest(f_classif, k=1000)
    X_selected = selector.fit_transform(X, y)

    # Pipeline with regularization
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(C=0.1, max_iter=1000, random_state=42))
    ])

    # Cross-validation to get out-of-fold predictions
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_proba = cross_val_predict(pipeline, X_selected, y, cv=cv, method='predict_proba')[:, 1]

    # Create output DataFrame
    sample_ids = df['sample_id'].values
    output_df = pd.DataFrame({
        'sample_id': sample_ids,
        'label': y,
        'score': y_pred_proba
    })

    # Write to output file
    output_df.to_csv(args.out, index=False)

if __name__ == '__main__':
    main()
