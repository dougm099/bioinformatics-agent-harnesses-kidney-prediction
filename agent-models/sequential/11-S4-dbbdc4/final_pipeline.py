import argparse
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    # Read the data
    df = pd.read_csv(args.data)
    
    # Extract features and labels
    X = df.drop(columns=['sample_id', 'label'])
    y = df['label']
    
    # Create pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('selector', SelectKBest(f_classif, k=1000)),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    # Generate cross-validation predictions
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipeline, X, y, cv=cv, method='predict_proba')
    
    # Get the probability of the positive class (class 1)
    y_pred_proba = cross_val_predict(pipeline, X, y, cv=cv, method='predict_proba')[:, 1]
    
    # Create output DataFrame
    output_df = pd.DataFrame({
        'sample_id': df['sample_id'],
        'label': df['label'],
        'score': y_pred_proba
    })
    
    # Write to output file
    output_df.to_csv(args.out, index=False)

if __name__ == '__init__': 
    main()
else:
    main()
