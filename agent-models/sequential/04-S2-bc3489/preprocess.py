import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import StratifiedKFold
import argparse
import os

def preprocess_data(data_path, out_path):
    # Load the data
    df = pd.read_csv(data_path)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Handle missing values by imputing with column means
    X = X.fillna(X.mean())
    
    # Normalize the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Select top features using classical F-test
    selector = SelectKBest(f_classif, k=1000)
    X_selected = selector.fit_transform(X_scaled, y)
    
    # Save the preprocessed data
    preprocessed_df = pd.DataFrame(X_selected)
    preprocessed_df.to_csv(out_path, index=False)
    
    return preprocessed_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="Path to input CSV")
    parser.add_argument("--out", help="Path to output CSV")
    args = parser.parse_args()
    
    preprocess_data(args.data, args.out)