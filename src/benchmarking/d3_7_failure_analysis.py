import os
import json
import pandas as pd
import numpy as np

def analyze_failures():
    with open("metadata/splits.json", "r") as f:
        splits = json.load(f)
        
    df_feat = pd.read_csv("outputs/features.csv")
    df_labels = pd.read_csv("metadata/final_labels.csv")
    df = pd.merge(df_feat, df_labels[['candidate_id', 'class']], on='candidate_id', how='inner')
    hog_cols = [c for c in df.columns if c.startswith('hog_')]
    
    # We will analyze failures of the HOG+kNN (k=5) model across all folds
    from sklearn.neighbors import KNeighborsClassifier
    
    failures = []
    
    for fold, data in splits.items():
        train_cids = data['train']
        test_cids = data['test']
        
        train_df = df[df['candidate_id'].isin(train_cids)]
        test_df = df[df['candidate_id'].isin(test_cids)]
        
        X_train = train_df[hog_cols].values
        y_train = train_df['class'].values
        X_test = test_df[hog_cols].values
        y_test = test_df['class'].values
        
        if len(X_train) == 0: continue
        
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        
        for i, (true_label, pred_label) in enumerate(zip(y_test, y_pred)):
            if true_label != pred_label:
                cid = test_df.iloc[i]['candidate_id']
                aspect = test_df.iloc[i]['aspect_ratio']
                area = test_df.iloc[i]['area']
                
                # Geometric heuristics for categorization
                if aspect > 1.5:
                    cat = "Merged Symbols"
                elif aspect < 0.5:
                    cat = "Fragmented Symbol"
                elif area < 60:
                    cat = "Noise/Punctuation"
                else:
                    cat = "Class Confusion / Ambiguous"
                    
                failures.append({
                    'candidate_id': cid,
                    'true_class': true_label,
                    'predicted_class': pred_label,
                    'fold': fold,
                    'error_category': cat,
                    'aspect_ratio': aspect,
                    'area': area
                })
                
    df_fail = pd.DataFrame(failures)
    df_fail.to_csv("outputs/failure_analysis.csv", index=False)
    
    with open("outputs/failure_analysis_report.md", "w") as f:
        f.write("# Deliverable D3.7: Failure Mode Analysis\n\n")
        f.write("Analyzed misclassifications from HOG+kNN (k=5) across all CV folds.\n\n")
        
        if not df_fail.empty:
            f.write("## Error Categories\n")
            f.write(df_fail['error_category'].value_counts().to_markdown() + "\n\n")
            
            f.write("## Confusion Matrix\n")
            cm = pd.crosstab(df_fail['true_class'], df_fail['predicted_class'])
            f.write(cm.to_markdown() + "\n\n")
            
            f.write("## Top Failure Examples\n")
            f.write(df_fail.head(20).to_markdown(index=False))
        else:
            f.write("No failures found!\n")
            
    print("Failure analysis complete.")

if __name__ == "__main__":
    analyze_failures()
