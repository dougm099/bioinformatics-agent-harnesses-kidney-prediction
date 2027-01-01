import numpy as np
import pandas as pd
import argparse
from sklearn.feature_selection import SelectKBest, f_classif, f_regression, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
import sys

def main(data_path, out_path):
    # Load data
    df = pd.read_csv(data_path)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Create pipeline with improved feature selection and model
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', SelectKBest(f_classif, k=1000)),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    
    # Use cross-validation to get out-of-fold predictions
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipeline, X, y, cv=cv, method='predict_proba')
    
    # Get the probability of the positive class (rejection)
    y_pred_proba = y_pred[:, 1]
    
    # Create output dataframe
    sample_ids = df['sample_id'].values
    labels = df['label'].values
    scores = y_pred_proba
    
    # Create output DataFrame
    output_df = pd.DataFrame({
        'sample_id': sample_ids,
        'label': labels,
        'score': scores
    })
    
    # Save to output file
    output_df.to_csv(out_path, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    main(args.data, args.out)