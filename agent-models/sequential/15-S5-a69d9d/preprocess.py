import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import SelectKBest, f_classif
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
    
    # Remove features with zero variance
    selector = VarianceThreshold(threshold=0.0)
    X = selector.fit_transform(X)
    
    # Select top features using f_classif
    selector = SelectKBest(f_classif, k=1000)
    X_selected = selector.fit_transform(X, y)
    
    return X_selected, y

if __name__ == "__str__": 
    data_path = sys.argv[1]
    output_path = sys.argv[2]
    
    X, y = preprocess_data(data_path)
    
    # Create DataFrame with selected features
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=feature_names)
    
    # Add labels back
    X_df['label'] = y.values
    
    # Save to CSV
    X_df.to_csv(output_path, index=False)