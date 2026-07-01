import os
import json
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def evaluate_hog_svm():
    with open("metadata/splits.json", "r") as f:
        splits = json.load(f)
        
    df_feat = pd.read_csv("outputs/features.csv")
    df_labels = pd.read_csv("metadata/final_labels.csv")
    
    df = pd.merge(df_feat, df_labels[['candidate_id', 'class']], on='candidate_id', how='inner')
    hog_cols = [c for c in df.columns if c.startswith('hog_')]
    
    # We will evaluate Linear and RBF with a nested grid search for hyperparameters on the training folds
    models = {
        'Linear SVM': {'kernel': ['linear'], 'C': [0.1, 1, 10]},
        'RBF SVM': {'kernel': ['rbf'], 'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.1, 1]}
    }
    
    results = []
    
    for model_name, params in models.items():
        fold_metrics = []
        for fold, data in splits.items():
            train_cids = data['train']
            test_cids = data['test']
            
            train_df = df[df['candidate_id'].isin(train_cids)]
            test_df = df[df['candidate_id'].isin(test_cids)]
            
            X_train = train_df[hog_cols].values
            y_train = train_df['class'].values
            X_test = test_df[hog_cols].values
            y_test = test_df['class'].values
            
            if len(X_train) == 0 or len(X_test) == 0: continue
            
            grid = GridSearchCV(SVC(), params, cv=3, scoring='accuracy', n_jobs=-1)
            grid.fit(X_train, y_train)
            
            best_model = grid.best_estimator_
            y_pred = best_model.predict(X_test)
            
            acc = accuracy_score(y_test, y_pred)
            prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
            
            fold_metrics.append({
                'Fold': fold,
                'Best_Params': str(grid.best_params_),
                'Accuracy': acc,
                'Precision': prec,
                'Recall': rec,
                'F1': f1
            })
            
        df_folds = pd.DataFrame(fold_metrics)
        if not df_folds.empty:
            results.append({
                'Model': model_name,
                'Mean_Accuracy': df_folds['Accuracy'].mean(),
                'Std_Accuracy': df_folds['Accuracy'].std(),
                'Mean_Precision': df_folds['Precision'].mean(),
                'Mean_Recall': df_folds['Recall'].mean(),
                'Mean_F1': df_folds['F1'].mean()
            })
            
    df_res = pd.DataFrame(results)
    df_res.to_csv("outputs/hog_svm_metrics.csv", index=False)
    
    with open("outputs/hog_svm_report.md", "w") as f:
        f.write("# Deliverable D3.4: HOG + SVM Baseline\n\n")
        f.write("Evaluated using 5-Fold Stratified Cross Validation with inner GridSearchCV for hyperparameters.\n\n")
        f.write(df_res.to_markdown(index=False))
        
    print("HOG + SVM evaluation complete.")

if __name__ == "__main__":
    evaluate_hog_svm()
