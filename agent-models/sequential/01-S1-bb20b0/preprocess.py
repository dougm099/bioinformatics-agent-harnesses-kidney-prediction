import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold
import sys
import os

def preprocess_data(data_path, output_path):
    # Load the data
    df = pd.read_csv(data_path)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Handle missing values (if any)
    X = X.fillna(0)
    
    # Apply standard scaling to features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Feature selection using SelectKBest with f_classif (F-test)
    # Select top 1000 features
    selector = SelectKBest(score_func=f_classif, k=1000)
    X_selected = selector.fit_transform(X_scaled, y)
    
    # Save the processed data
    processed_df = pd.DataFrame(X_selected)
    processed_df.to_csv(output_path, index=False)
    
    return processed_df

if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "processed_data.csv"
    
    processed_data = preprocess_data(data_path, output_path)
    print(f"Preprocessing completed. Processed data saved to {output_path}")