import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold
import argparse

def preprocess_data(input_file, output_file):
    # Load the data
    df = pd.read_csv(input_file)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Handle missing values by imputing with column means
    X = X.fillna(X.mean())
    
    # Normalize the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Select top features using SelectKBest with f_classif
    selector = SelectKBest(f_classif, k=1000)
    X_selected = selector.fit_transform(X_scaled, y)
    
    # Create a DataFrame with selected features
    feature_names = X.columns[selector.get_support()]
    X_selected_df = pd.DataFrame(X_selected, columns=feature_names)
    
    # Add back sample_id and label
    X_selected_df['sample_id'] = df['sample_id']
    X_selected_df['label'] = df['label']
    
    # Save preprocessed data
    X_selected_df.to_csv(output_file, index=False)
    
    return X_selected_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="Path to input CSV")
    parser.add_argument("--out", help="Path to output CSV")
    args = parser.parse_args()
    
    processed_data = preprocess_data(args.data, args.out)