import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif, SelectKBest
from sklearn.model_selection import StratifiedKFold
import sys
import os

def preprocess_data(input_file, output_file):
    # Load the data
    df = pd.read_csv(input_file)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Handle missing values (if any)
    X = X.fillna(0)
    
    # Apply log transformation to handle skewness in gene expression data
    # Log transform with pseudocount to handle zeros
    X_log = np.log1p(X)
    
    # Apply standard scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)
    
    # Save preprocessed data for later use
    preprocessed_df = pd.DataFrame(X_scaled, columns=X.columns)
    preprocessed_df['sample_id'] = df['sample_id']
    preprocessed_df['label'] = df['label']
    
    # Save preprocessed data to file
    preprocessed_df.to_csv(output_file, index=False)
    
    return preprocessed_df

if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else "/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "preprocessed_data.csv"
    
    # Create preprocessed data file
    preprocessed_data = preprocess_data(input_file, output_file)
    
    print("Preprocess completed successfully.")