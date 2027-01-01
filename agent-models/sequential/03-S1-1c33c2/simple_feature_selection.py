import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
import sys

def preprocess_data(df, target_column='label'):
    """Simple preprocessing - just log transform and variance filtering"""
    # Separate features and target
    X = df.drop(columns=[target_column, 'sample_id'])
    
    # Log transform (log(x+1) to handle zeros)
    X_log = np.log1p(X)
    
    # Apply variance threshold to remove low-variance features
    var_threshold = VarianceThreshold(threshold=0.01)
    X_filtered = var_threshold.fit_transform(X_log)
    
    return X_filtered

def main():
    # Read data
    df = pd.read_csv(sys.argv[1])
    
    # Preprocess data
    X_processed = preprocess_data(df)
    
    # Save processed features to file
    processed_df = pd.DataFrame(X_processed)
    processed_df.to_csv('processed_features.csv', index=False)

if __name__ == "__main__":
    main()