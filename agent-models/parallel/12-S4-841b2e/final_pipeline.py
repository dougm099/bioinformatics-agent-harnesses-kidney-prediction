import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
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
    
    # Handle missing labels
    df = df.dropna(subset=['label'])
    
    # Prepare features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Handle missing values in features
    X = X.fillna(0)
    
    # Apply feature selection
    # First remove low variance features
    vt = VarianceThreshold(threshold=0.01)
    X_selected = vt.fit_transform(X)
    
    # Then select top features
    selector = SelectKBest(f_classif, k=500)
    X_selected = selector.fit_transform(X_selected, y)
    
    # Create pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(C=0.1, max_iter=1000))
    ])
    
    # Cross-validation predictions
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipeline, X_selected, y, cv=cv, method='predict_proba')
    
    # Get probability of positive class (class 1)
    y_pred_proba = y_pred[:, 1]
    
    # Create output DataFrame
    sample_ids = df['sample_id'].values
    labels = df['label'].values
    
    # Create output DataFrame
    output_df = pd.DataFrame({
        'sample_id': sample_ids,
        'label': labels,
        'score': y_pred_proba
    })
    
    # Write to output file
    output_df.to_csv(args.out, index=False)

if __name__ == "__main__":
    main()
