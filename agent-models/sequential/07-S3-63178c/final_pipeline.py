import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    # Load data
    df = pd.read_csv(args.data)
    
    # Separate features and labels
    X = df.drop(['sample_id', 'label'], axis=1)
    y = df['label']
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply feature selection
    selector = SelectKBest(f_classif, k=1000)
    X_selected = selector.fit_transform(X_scaled, y)
    
    # Cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    predictions = []
    
    for train_index, test_index in skf.split(X_selected, y):
        X_train, X_test = X_selected[train_index], X_selected[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Predict probabilities
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Store predictions
        test_ids = df.iloc[test_index]['sample_id'].values
        for sample_id, prob in zip(test_ids, y_prob):
            predictions.append({
                'sample_id': sample_id,
                'label': y_test.iloc[0] if len(y_test) == 1 else y_test.iloc[0],
                'score': prob
            })
    
    # Write predictions to CSV
    pd.DataFrame(predictions).to_csv(args.out, index=False)

if __name__ == "__main__":
    main()
