import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    # Load data
    df = pd.read_csv(args.data)
    X = df.drop(columns=['sample_id', 'label'])
    y = df['label']

    # Initialize cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Store predictions and true labels
    all_predictions = []
    all_labels = []

    # Perform cross-validation
    for train_index, test_index in skf.split(X, y):
        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]
        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        # Normalize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Feature selection
        selector = SelectKBest(f_classif, k=1000)
        X_train_selected = selector.fit_transform(X_train_scaled, y_train)
        X_test_selected = selector.transform(X_test_scaled)

        # Train model
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train_selected, y_train)

        # Predict
        y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
        all_predictions.extend(y_pred_proba)
        all_labels.extend(y_test.values)

    # Write predictions to CSV
    predictions_df = pd.DataFrame({
        'sample_id': df['sample_id'].values,
        'label': df['label'].values,
        'score': all_predictions
    })
    predictions_df.to_csv(args.out, index=False)

if __name__ == "__main__":
    main()
