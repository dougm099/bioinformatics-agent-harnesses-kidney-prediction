import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    
    args = parser.parse_args()
    
    # Load data
    df = pd.read_csv(args.data)
    
    # Separate features and labels
    X = df.drop(columns=['sample_id', 'label'])
    y = df['label']
    
    # Create pipeline with feature selection and logistic regression
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', SelectKBest(f_classif, k=1000)),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    # Perform cross-validation to get out-of-fold predictions
    y_pred_proba = np.zeros(len(y))
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Fit pipeline on training data
        pipeline.fit(X_train, y_train)
        
        # Predict probabilities on test fold
        y_pred_proba[test_idx] = pipeline.predict_proba(X_test)[:, 1]
    
    # Create output DataFrame
    sample_ids = df['sample_id'].values
    predictions_df = pd.DataFrame({
        'sample_id': sample_ids,
        'label': y.values,
        'score': y_pred_proba
    })
    
    # Write to output file
    predictions_df.to_csv(args.out, index=False)

if __name__ == '__main__':
    main()
