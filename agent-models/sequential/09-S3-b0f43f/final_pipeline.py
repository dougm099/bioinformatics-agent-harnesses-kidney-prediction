import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import sys
import argparse

def load_data(data_path):
    """Load and preprocess the data"""
    df = pd.read_csv(data_path)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    return X, y

def create_pipeline():
    """Create the pipeline with proper cross-validation"""
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    return pipeline

def main(data_path, out_path):
    # Load data
    X, y = load_data(data_path)
    
    # Create pipeline
    pipeline = create_pipeline()
    
    # Perform cross-validation and get predictions
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = np.zeros(len(y))
    
    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Fit pipeline on training data
        pipeline.fit(X_train, y_train)
        
        # Get predictions for test fold
        y_pred[test_idx] = pipeline.predict_proba(X_test)[:, 1]
    
    # Create output DataFrame
    sample_ids = pd.read_csv(data_path)['sample_id']
    results_df = pd.DataFrame({
        'sample_id': sample_ids,
        'label': y,
        'score': y_pred
    })
    
    # Write to output file
    results_df.to_csv(out_path, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    
    main(args.data, args.out)