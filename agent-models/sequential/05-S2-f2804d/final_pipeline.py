import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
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
    y = df['label'].values
    X = df.drop(['sample_id', 'label'], axis=1).values
    
    # Initialize cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Store predictions
    y_true = []
    y_pred = []
    
    # Cross-validation loop
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        # Split data
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Feature selection on training data only
        selector = SelectKBest(f_classif, k=1000)
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_test_selected = selector.transform(X_test)
        
        # Normalize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_selected)
        X_test_scaled = scaler.transform(X_test_selected)
        
        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred_fold = model.predict_proba(X_test_scaled)[:, 1]
        y_true.extend(y_test)
        y_pred.extend(y_pred_fold)
    
    # Create output DataFrame
    df_output = pd.DataFrame({
        'sample_id': df['sample_id'].values,
        'label': df['label'].values,
        'score': y_pred
    })
    
    # Save to file
    df_output.to_csv(args.out, index=False)

if __name__ == '__main__':
    main()
