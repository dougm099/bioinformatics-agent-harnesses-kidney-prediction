import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
import sys
import os

def main():
    # Read data from command line argument
    data_path = sys.argv[2] if sys.argv[1] == "--data" else sys.argv[3]
    out_path = sys.argv[4] if sys.argv[1] == "--data" else sys.argv[6]
    
    # Load data
    df = pd.read_csv(data_path)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Create pipeline with feature selection and logistic regression
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', SelectKBest(f_classif, k=1000)),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    # Generate cross-validation predictions
    cv_predictions = cross_val_predict(
        pipeline, X, y, 
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        method='predict_proba'
    )
    
    # Get the probability of the positive class (rejection)
    y_pred_proba = cv_predictions[:, 1]
    
    # Create output DataFrame
    sample_ids = df['sample_id'].values
    labels = df['label'].values
    
    # Create output DataFrame with required columns
    output_df = pd.DataFrame({
        'sample_id': sample_ids,
        'label': labels,
        'score': y_pred_proba
    })
    
    # Write to output file
    output_df.to_csv(out_path, index=False)

if __name__ == "__main__":
    main()