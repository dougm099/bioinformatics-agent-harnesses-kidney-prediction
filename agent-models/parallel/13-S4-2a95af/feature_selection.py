import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, chi2, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
import pandas as pd

def select_features(input_file, output_file):
    # Read the preprocessed data
    df = pd.read_csv(input_file)
    
    # Extract features and labels
    feature_cols = [col for col in df.columns if col not in ['sample_id', 'label']]
    X = df[feature_cols]
    y = df['label']
    
    # Apply feature selection using f_classif
    selector = SelectKBest(score_func=f_classif, k=100)
    X_selected = selector.fit_transform(X, y)
    
    # Get feature names and scores
    feature_names = [feature_cols[i] for i in range(len(feature_cols)) if selector.get_support()[i]]
    feature_scores = selector.scores_[selector.get_support()]
    
    # Create feature importance DataFrame
    feature_df = pd.DataFrame({
        'feature': feature_names,
        'score': feature_scores
    })
    
    # Save feature selection results
    feature_df.to_csv(output_file, index=False)
    
    return feature_df

if __name__ == "__main__":
    select_features('preprocessed_data.csv', 'feature_selection_results.csv')