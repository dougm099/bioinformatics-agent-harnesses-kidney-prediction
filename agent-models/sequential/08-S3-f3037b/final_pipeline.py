import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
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
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Create pipeline with SelectKBest feature selection and Random Forest
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', SelectKBest(f_classif, k=500)),
        ('classifier', RandomForestClassifier(n_estimators=50, max_depth=5, min_samples_split=2, random_state=42))
    ])
    
    # Perform cross-validation to get out-of-fold predictions
    y_pred = cross_val_predict(pipeline, X, y, cv=5, method='predict_proba')
    y_pred_proba = y_pred[:, 1]  # Probability of positive class (class 1)
    
 # Create predictions DataFrame
    predictions_df = pd.DataFrame({
        'sample_id': df['sample_id'],
        'label': df['label'],
        'score': y_pred_proba
    })
    
    # Write predictions to file
    predictions_df.to_csv(args.out, index=False)

if __name__ == '__main__':
    main()