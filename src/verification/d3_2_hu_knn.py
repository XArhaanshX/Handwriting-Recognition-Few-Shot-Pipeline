import os
import json
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def evaluate_hu_knn():
    with open("metadata/splits.json", "r") as f:
        splits = json.load(f)
        
    df_feat = pd.read_csv("outputs/features.csv")
    df_labels = pd.read_csv("metadata/final_labels.csv")
    
    # Merge to get labels
    df = pd.merge(df_feat, df_labels[['candidate_id', 'class']], on='candidate_id', how='inner')
    
    hu_cols = [c for c in df.columns if c.startswith('hu_')]
    
    k_values = [1, 3, 5, 7]
    results = []
    
    for k in k_values:
        fold_metrics = []
        for fold, data in splits.items():
            train_cids = data['train']
            test_cids = data['test']
            
            train_df = df[df['candidate_id'].isin(train_cids)]
            test_df = df[df['candidate_id'].isin(test_cids)]
            
            X_train = train_df[hu_cols].values
            y_train = train_df['class'].values
            X_test = test_df[hu_cols].values
            y_test = test_df['class'].values
            
            if len(X_train) == 0 or len(X_test) == 0: continue
            
            # Hu moments can have huge variance, usually require log scale or standard scaling
            # Let's apply basic standardization
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)
            
            knn = KNeighborsClassifier(n_neighbors=k)
            knn.fit(X_train_s, y_train)
            y_pred = knn.predict(X_test_s)
            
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
                'K': k,
                'Mean_Accuracy': df_folds['Accuracy'].mean(),
                'Std_Accuracy': df_folds['Accuracy'].std(),
                'Mean_Precision': df_folds['Precision'].mean(),
                'Mean_Recall': df_folds['Recall'].mean(),
                'Mean_F1': df_folds['F1'].mean()
            })
            
    df_res = pd.DataFrame(results)
    df_res.to_csv("outputs/hu_knn_metrics.csv", index=False)
    
    with open("outputs/hu_knn_report.md", "w") as f:
        f.write("# Deliverable D3.2: Hu Moments + kNN Baseline\n\n")
        f.write("Evaluated using 5-Fold Stratified Cross Validation with StandardScaler.\n\n")
        f.write(df_res.to_markdown(index=False))
        
    print("Hu Moments + kNN evaluation complete.")

if __name__ == "__main__":
    evaluate_hu_knn()
