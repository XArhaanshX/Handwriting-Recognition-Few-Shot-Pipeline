import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from collections import Counter

def evaluate_retrieval_classifier():
    with open("metadata/splits.json", "r") as f:
        splits = json.load(f)
        
    df_feat = pd.read_csv("outputs/features.csv")
    df_labels = pd.read_csv("metadata/final_labels.csv")
    
    df = pd.merge(df_feat, df_labels[['candidate_id', 'class']], on='candidate_id', how='inner')
    hog_cols = [c for c in df.columns if c.startswith('hog_')]
    
    feat_matrix = df[hog_cols].values
    cids = df['candidate_id'].values
    labels = df['class'].values
    
    k_values = [1, 3, 5, 10]
    results = []
    
    for k in k_values:
        fold_metrics = []
        for fold, data in splits.items():
            train_cids = data['train']
            test_cids = data['test']
            
            # Create a mapping for quick lookup
            train_mask = np.isin(cids, train_cids)
            test_mask = np.isin(cids, test_cids)
            
            X_train = feat_matrix[train_mask]
            y_train = labels[train_mask]
            
            X_test = feat_matrix[test_mask]
            y_test = labels[test_mask]
            
            if len(X_train) == 0 or len(X_test) == 0: continue
            
            y_pred = []
            
            # Retrieval logic: for each test sample, compute distance to all train samples
            for test_feat in X_test:
                dists = np.linalg.norm(X_train - test_feat, axis=1)
                
                # Get indices of top k smallest distances
                # Using argsort instead of argpartition to ensure fully sorted top k
                top_indices = np.argsort(dists)[:k]
                top_labels = y_train[top_indices]
                
                # Majority vote
                vote = Counter(top_labels).most_common(1)[0][0]
                y_pred.append(vote)
                
            acc = accuracy_score(y_test, y_pred)
            prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
            
            fold_metrics.append({
                'Fold': fold,
                'Accuracy': acc,
                'Precision': prec,
                'Recall': rec,
                'F1': f1
            })
            
        df_folds = pd.DataFrame(fold_metrics)
        if not df_folds.empty:
            results.append({
                'Top-K': k,
                'Mean_Accuracy': df_folds['Accuracy'].mean(),
                'Std_Accuracy': df_folds['Accuracy'].std(),
                'Mean_Precision': df_folds['Precision'].mean(),
                'Mean_Recall': df_folds['Recall'].mean(),
                'Mean_F1': df_folds['F1'].mean()
            })
            
    df_res = pd.DataFrame(results)
    df_res.to_csv("outputs/retrieval_classifier_metrics.csv", index=False)
    
    with open("outputs/retrieval_classifier_report.md", "w") as f:
        f.write("# Deliverable D3.5: Retrieval-Based Classifier\n\n")
        f.write("Evaluated pure HOG Distance Retrieval + Majority Vote across 5-Fold Stratified Cross Validation.\n\n")
        f.write(df_res.to_markdown(index=False))
        
    print("Retrieval Classifier evaluation complete.")

if __name__ == "__main__":
    evaluate_retrieval_classifier()
