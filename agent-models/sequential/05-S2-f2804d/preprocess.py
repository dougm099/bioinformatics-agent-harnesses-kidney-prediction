import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold
import sys
import os

def preprocess_data(data_path):
    # Read the data
    df = pd.read_csv(data_path)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Handle missing values (if any)
    X = X.fillna(0)
    
    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Select top features using SelectKBest with f_classif
    # We'll select the top 1000 features
    selector = SelectKBest(score_func=f_classif, k=1000)
    X_selected = selector.fit_transform(X_scaled, y)
    
    # Save the preprocessed data
    preprocessed_df = pd.DataFrame(X_selected)
    preprocessed_df['label'] = y.values
    preprocessed_df['sample_id'] = df['sample_id'].values
    
    return preprocessed_df

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python preprocess.py <data_path>")
        sys.exit(1)
    
    data_path = sys.argv[1]
    preprocessed_data = preprocess_data(data_path)
    
    # Save preprocessed data
    output_path = "preprocessed_data.csv"
    preprocessed_data.to_csv(output_path, index=False)
    print(f"Preprocessed data saved to {output_path}")