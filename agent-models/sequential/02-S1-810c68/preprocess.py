import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import sys
import os

def preprocess_data(data_path):
    """Preprocess the GSE15296 dataset"""
    # Load data
    df = pd.read_csv(data_path)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Create pipeline for preprocessing and feature selection
    # Use a two-step approach: first select features, then apply normalization
    pipeline = Pipeline([
        ('feature_selection', SelectKBest(f_classif, k=1000)),
        ('scaler', StandardScaler())
    ])
    
    return X, y, pipeline

if __name__ == "__main__":
    # Read command line arguments
    data_path = sys.argv[1] if len(sys.argv) > 1 else None
    if not data_path:
        raise ValueError("Data path must be provided")
    
    # Preprocess the data
    X, y, pipeline = preprocess_data(data_path)
    
    # Apply the pipeline to the data
    X_processed = pipeline.fit_transform(X, y)
    
    # Save processed data to CSV files for later use
    X_processed_df = pd.DataFrame(X_processed)
    X_processed_df.to_csv('processed_features.csv', index=False)
    y.to_csv('processed_labels.csv', index=False)
    
    print(f"Processed data saved. Shape: {X_processed.shape}")