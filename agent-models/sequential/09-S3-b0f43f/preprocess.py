import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold
import sys
import os

def preprocess_data(data_path):
    """Preprocess the GSE15296 dataset for kidney transplant rejection prediction."""
    
    # Load data
    df = pd.read_csv(data_path)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Handle missing values by imputing with median (robust to outliers)
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    
    # Apply log transformation to reduce skewness (helps with normality assumptions)
    X_transformed = np.log1p(X_imputed)
    
    # Select top 1000 features using classical F-test
    selector = SelectKBest(f_classif, k=1000)
    X_selected = selector.fit_transform(X_transformed, y)
    
    return X_selected, y

if __name__ == "__name__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "preprocessed_data.csv"
    
    X_processed, y = preprocess_data(data_path)
    
    # Create output DataFrame with processed features and labels
    processed_df = pd.DataFrame(X_processed)
    processed_df['label'] = y.values
    
    processed_df.to_csv(out_path, index=False)