import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

def preprocess_data(input_file, output_file):
    # Read the data
    df = pd.read_csv(input_file)
    
    # Extract sample_id and labels
    sample_ids = df['sample_id']
    labels = df['label']
    
    # Extract gene expression columns (all columns except sample_id and label)
    gene_cols = [col for col in df.columns if col not in ['sample_id', 'label']]
    gene_data = df[gene_cols]
    
    # Apply variance threshold to filter low-variance genes
    selector = VarianceThreshold(threshold=0.01)
    filtered_data = selector.fit_transform(gene_data)
    
    # Create output DataFrame
    filtered_df = pd.DataFrame(filtered_data, columns=[gene_cols[i] for i in range(len(gene_cols)) if selector.get_support()[i]])
    
    # Add back sample_id and label
    filtered_df['sample_id'] = sample_ids.values
    filtered_df['label'] = labels.values
    
    # Save to file
    filtered_df.to_csv(output_file, index=False)
    
    return filtered_df

if __name__ == "__str__": 
    preprocess_data('/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv', 'preprocessed_data.csv')