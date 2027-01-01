import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import sys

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
    
    # Filter genes with low variance
    var_threshold = 0.01
    gene_variances = X.var()
    filtered_features = gene_variances[gene_variances >= var_threshold].index
    X_filtered = X[filtered_features]
    
    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_filtered)
    
    # Cross-validation to get out-of-fold predictions
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    predictions = []
    
    for train_idx, test_idx in cv.split(X_scaled, y):
        X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Train model
        model = LogisticRegression(C=0.1, random_state=42, max_iter=1000)
        model.fit(X_train, y_train)
        
        # Predict probabilities
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Store predictions
        for i, idx in enumerate(test_idx):
            predictions.append({
                'sample_id': df.iloc[idx]['sample_id'],
                'label': df.iloc[idx]['label'],
                'score': y_pred_proba[i]
            })
    
    # Create output DataFrame
    output_df = pd.DataFrame(predictions)
    
    # Write to output file
    output_df.to_csv(args.out, index=False)

if __name__ == "__main__":
    main()
