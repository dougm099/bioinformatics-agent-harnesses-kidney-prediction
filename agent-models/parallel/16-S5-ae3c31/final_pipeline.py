import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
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
    
    # Extract features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Handle missing values by filling with median
    X = X.fillna(X.median())
    
    # Apply feature selection to reduce dimensionality
    # Use SelectKBest with f_classif to select top 1000 features
    selector = SelectKBest(f_classif, k=min(1000, X.shape[1]))
    X_selected = selector.fit_transform(X, y)
    
    # Create pipeline with standardization and logistic regression
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    # Use cross-validation to generate out-of-fold predictions
    y_pred = cross_val_predict(pipeline, X_selected, y, cv=5, method='predict_proba')
    
    # Get probability of positive class (class 1)
    y_scores = y_pred[:, 1]
    
    # Create output DataFrame
    sample_ids = df['sample_id'].values
    labels = df['label'].values
    
    # Create output DataFrame
    output_df = pd.DataFrame({
        'sample_id': sample_ids,
        'label': labels,
        'score': y_scores
    })
    
    # Write to output file
    output_df.to_csv(args.out, index=False)

if __name__ == '__main__':
    main()
