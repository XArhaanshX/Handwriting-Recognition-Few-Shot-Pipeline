import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from collections import Counter

def evaluate_learning_curves():
    with open("metadata/splits.json", "r") as f:
        splits = json.load(f)
        
    df_feat = pd.read_csv("outputs/features.csv")
    df_labels = pd.read_csv("metadata/final_labels.csv")
    df = pd.merge(df_feat, df_labels[['candidate_id', 'class']], on='candidate_id', how='inner')
    hog_cols = [c for c in df.columns if c.startswith('hog_')]
    
    subsets = [5, 10, 20, 40, 80]
    
    # We will test HOG+kNN (k=5), HOG+LinearSVM (C=1), and Retrieval Classifier (Top-3)
    results = []
    
    # Average across the 5 folds
    for subset_size in subsets:
        fold_accs_knn = []
        fold_accs_svm = []
        fold_accs_ret = []
        
        for fold, data in splits.items():
            train_cids = data['train']
            test_cids = data['test']
            
            # Subsample train_cids
            train_df = df[df['candidate_id'].isin(train_cids)]
            test_df = df[df['candidate_id'].isin(test_cids)]
            
            # Stratified sample
            subset_train = train_df.groupby('class', group_keys=False).apply(
                lambda x: x.sample(min(len(x), subset_size), random_state=42)
            )
            
            X_train = subset_train[hog_cols].values
            y_train = subset_train['class'].values
            X_test = test_df[hog_cols].values
            y_test = test_df['class'].values
            
            if len(X_train) == 0 or len(X_test) == 0: continue
            
            # 1. HOG + kNN (k=5)
            # if subset_size < 5, use k=1
            k_val = min(5, len(X_train))
            knn = KNeighborsClassifier(n_neighbors=k_val)
            knn.fit(X_train, y_train)
            fold_accs_knn.append(accuracy_score(y_test, knn.predict(X_test)))
            
            # 2. HOG + SVM
            # If a class only has 1 sample, SVM might complain or ignore it.
            try:
                svm = SVC(kernel='linear', C=1.0)
                svm.fit(X_train, y_train)
                fold_accs_svm.append(accuracy_score(y_test, svm.predict(X_test)))
            except:
                fold_accs_svm.append(0)
                
            # 3. Retrieval
            y_pred_ret = []
            ret_k = min(3, len(X_train))
            for test_feat in X_test:
                dists = np.linalg.norm(X_train - test_feat, axis=1)
                top_indices = np.argsort(dists)[:ret_k]
                vote = Counter(y_train[top_indices]).most_common(1)[0][0]
                y_pred_ret.append(vote)
            fold_accs_ret.append(accuracy_score(y_test, y_pred_ret))
            
        results.append({
            'Samples_Per_Class': subset_size,
            'HOG_kNN_Accuracy': np.mean(fold_accs_knn) if fold_accs_knn else 0,
            'HOG_SVM_Accuracy': np.mean(fold_accs_svm) if fold_accs_svm else 0,
            'Retrieval_Accuracy': np.mean(fold_accs_ret) if fold_accs_ret else 0
        })
        
    df_res = pd.DataFrame(results)
    
    # Plot
    plt.figure(figsize=(10,6))
    plt.plot(df_res['Samples_Per_Class'], df_res['HOG_kNN_Accuracy'], marker='o', label='HOG + kNN')
    plt.plot(df_res['Samples_Per_Class'], df_res['HOG_SVM_Accuracy'], marker='s', label='HOG + Linear SVM')
    plt.plot(df_res['Samples_Per_Class'], df_res['Retrieval_Accuracy'], marker='^', label='Retrieval Classifier')
    plt.title('Learning Curves (Sample Efficiency)')
    plt.xlabel('Training Samples per Class')
    plt.ylabel('Test Accuracy (5-Fold Mean)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('outputs/learning_curves.png')
    plt.close()
    
    with open("outputs/learning_curve_report.md", "w") as f:
        f.write("# Deliverable D3.6: Learning Curves Analysis\n\n")
        f.write(df_res.to_markdown(index=False))
        f.write("\n\n![Learning Curves](learning_curves.png)\n")
        
    print("Learning curve analysis complete.")

if __name__ == "__main__":
    evaluate_learning_curves()
