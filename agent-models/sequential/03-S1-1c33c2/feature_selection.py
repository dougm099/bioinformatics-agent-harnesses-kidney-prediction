import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import SelectKBest, f_classif
import sys

def preprocess_data(df, target_column='label'):
    """Preprocess the gene expression data"""
    # Separate features and target
    X = df.drop(columns=[target_column, 'sample_id'])
    
    # Log transform (log(x+1) to handle zeros)
    X_log = np.log1p(X)
    
    # Apply variance threshold to remove low-variance features
    # Keep features with variance > 0.01
    var_threshold = VarianceThreshold(threshold=0.01)
    X_var_filtered = var_threshold.fit_transform(X_log)
    
    # Select top 1000 most variable features
    selector = SelectKBest(f_classif, k=1000)
    X_selected = selector.fit_transform(X_var_filtered, df[target_column])
    
    return X_selected, selector

def main():
    # Read data
    df = pd.read_csv(sys.argv[1])
    
    # Preprocess data
    X_processed, selector = preprocess_data(df)
    
    # Save processed features to file
    processed_df = pd.DataFrame(X_processed)
    processed_df.to_csv('processed_features.csv', index=False)

if __name__ == "__main__":
    main()