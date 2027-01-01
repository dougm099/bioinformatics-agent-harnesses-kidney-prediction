import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict
import argparse
import os

def load_data(data_path):
    df = pd.read_csv(data_path)
    return df

def preprocess_data(df):
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Apply feature selection
    selector = SelectKBest(f_classif, k=1000)
    X_selected = selector.fit_transform(X, y)
    
    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)
    
    return X_scaled, y

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Path to input CSV')
    parser.add_argument('--out', required=True, help='Path to output CSV')
    
    args = parser.parse_args()
    
    # Load data
    df = load_data(args.data)
    
    # Preprocess data
    X, y = preprocess_data(df)
    
    # Create pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    # Cross-validation predictions
    y_pred = cross_val_predict(pipeline, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), 
                              method='predict_proba', n_jobs=-1)
    
    # Get probability of positive class (index 1)
    y_pred_proba = y_pred[:, 1]
    
    # Create output DataFrame
    sample_ids = df['sample_id'].values
    output_df = pd.DataFrame({
        'sample_id': sample_ids,
        'label': y.values,
        'score': y_pred_proba
    })
    
    # Write to output file
    output_df.to_csv(args.out, index=False)

if __name__ == "__main__":
    main()
