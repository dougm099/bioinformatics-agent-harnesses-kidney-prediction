import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
import argparse
import sys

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
    
    # Initialize lists to store predictions and true labels
    all_predictions = []
    all_true_labels = []
    
    # Set up cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Perform cross-validation
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        # Split data
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]
        
        # Apply standard scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train_scaled, y_train)
        
        # Predict probabilities
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Store predictions and true labels
        all_predictions.extend(y_pred_proba)
        all_true_labels.extend(y_test.values)
    
    # Create output DataFrame
    output_df = pd.DataFrame({
        'sample_id': df['sample_id'].values,
        'label': df['label'].values,
        'score': all_predictions
    })
    
    # Write to output file
    output_df.to_csv(args.out, index=False)

if __name__ == '__main__':
    main()
