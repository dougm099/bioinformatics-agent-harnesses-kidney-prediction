import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
import sys
import os

def preprocess_data(input_file, output_file):
    # Load the data
    df = pd.read_csv(input_file)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Select top 1000 features using f_classif (ANOVA F-test)
    selector = SelectKBest(f_classif, k=1000)
    X_selected = selector.fit_transform(X_scaled, y)
    
    # Create a DataFrame with selected features
    feature_names = X.columns
    selected_features = feature_names[selector.get_support()].tolist()
    
    # Create result DataFrame with sample_id and labels
    result_df = pd.DataFrame({
        'sample_id': df['sample_id'],
        'label': df['label']
    })
    
    # Add selected features to the result DataFrame
    for i, feature in enumerate(selected_features):
        result_df[feature] = X.iloc[:, i]
    
    # Save to output file
    result_df.to_csv(output_file, index=False)

if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else "/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "preprocessed_data.csv"
    
    preprocess_data(input_file, output_file)