import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
import sys

def main():
    # Read data
    data_path = sys.argv[1] if len(sys.argv) > 1 else '/Users/argus/benchmark-harness-gate/data/dev/GSE15296.csv'
    df = pd.read_csv(data_path, index_col=0)
    
    # Separate features and labels
    X = df.drop('label', axis=1)
    y = df['label']
    
    # Create pipeline with regularization
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(C=0.1, max_iter=1000, random_state=42))
    ])
    
    # Use cross-validation to get out-of-fold predictions
    y_pred = cross_val_predict(pipeline, X, y, cv=5, method='predict_proba')
    
    # Get the probability of the positive class (class 1)
    y_scores = y_pred[:, 1]
    
    # Create predictions DataFrame
    sample_ids = df.index.tolist()
    predictions = pd.DataFrame({
        'sample_id': sample_ids,
        'label': y.tolist(),
        'score': y_scores.tolist()
    })
    
    # Write predictions to file
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'simple_predictions.csv'
    predictions.to_csv(output_path, index=False)

if __name__ == "__main__":
    main()