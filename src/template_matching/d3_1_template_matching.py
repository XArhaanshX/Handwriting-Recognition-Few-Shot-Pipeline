import os
import json
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def load_images_from_labels():
    df = pd.read_csv("metadata/final_labels.csv")
    images = {}
    for _, row in df.iterrows():
        cid = row['candidate_id']
        cls = row['class']
        img_name = row['source_image']
        line = int(row['source_line'])
        
        path = f"dataset/{cls}/{img_name}_line_{line:02d}_cand_{cid:04d}.png"
        if os.path.exists(path):
            img = Image.open(path).convert('L')
            # Resize to a fixed size for pixel-wise matching (32x32)
            img = img.resize((32, 32))
            arr = np.array(img).flatten().astype(np.float32)
            # normalize for cosine/ncc
            arr = arr / 255.0
            images[cid] = {'array': arr, 'class': cls}
    return images

def compute_distances(test_arr, train_arrs, metric):
    if metric == 'ssd':
        # Sum of squared differences
        diffs = train_arrs - test_arr
        return np.sum(diffs**2, axis=1)
    elif metric == 'cosine':
        # 1 - cosine similarity
        dot_product = np.dot(train_arrs, test_arr)
        norms = np.linalg.norm(train_arrs, axis=1) * np.linalg.norm(test_arr)
        # Avoid div by zero
        norms[norms == 0] = 1e-10
        sim = dot_product / norms
        return 1 - sim
    elif metric == 'ncc':
        # Normalized Cross Correlation
        t_mean = np.mean(test_arr)
        t_var = test_arr - t_mean
        t_norm = np.linalg.norm(t_var)
        if t_norm == 0: t_norm = 1e-10
        
        tr_mean = np.mean(train_arrs, axis=1, keepdims=True)
        tr_var = train_arrs - tr_mean
        tr_norm = np.linalg.norm(tr_var, axis=1)
        tr_norm[tr_norm == 0] = 1e-10
        
        ncc = np.dot(tr_var, t_var) / (tr_norm * t_norm)
        return 1 - ncc # distance
    return np.zeros(len(train_arrs))

def evaluate_template_matching():
    with open("metadata/splits.json", "r") as f:
        splits = json.load(f)
        
    images = load_images_from_labels()
    
    metrics_to_test = ['ssd', 'cosine', 'ncc']
    results = []
    
    for metric in metrics_to_test:
        fold_metrics = []
        for fold, data in splits.items():
            train_cids = data['train']
            test_cids = data['test']
            
            # Build training matrix
            train_arrs = []
            train_labels = []
            for cid in train_cids:
                if cid in images:
                    train_arrs.append(images[cid]['array'])
                    train_labels.append(images[cid]['class'])
                    
            train_arrs = np.array(train_arrs)
            
            y_true = []
            y_pred = []
            
            for cid in test_cids:
                if cid not in images: continue
                test_arr = images[cid]['array']
                y_true.append(images[cid]['class'])
                
                # Compute distances to all train templates
                dists = compute_distances(test_arr, train_arrs, metric)
                best_idx = np.argmin(dists)
                y_pred.append(train_labels[best_idx])
                
            acc = accuracy_score(y_true, y_pred)
            prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
            
            fold_metrics.append({
                'Fold': fold,
                'Accuracy': acc,
                'Precision': prec,
                'Recall': rec,
                'F1': f1
            })
            
        # Aggregate
        df_folds = pd.DataFrame(fold_metrics)
        results.append({
            'Metric': metric,
            'Mean_Accuracy': df_folds['Accuracy'].mean(),
            'Std_Accuracy': df_folds['Accuracy'].std(),
            'Mean_Precision': df_folds['Precision'].mean(),
            'Mean_Recall': df_folds['Recall'].mean(),
            'Mean_F1': df_folds['F1'].mean()
        })
        
    df_res = pd.DataFrame(results)
    df_res.to_csv("outputs/template_matching_metrics.csv", index=False)
    
    with open("outputs/template_matching_report.md", "w") as f:
        f.write("# Deliverable D3.1: Template Matching Baseline\n\n")
        f.write("Evaluated using 5-Fold Stratified Cross Validation on 32x32 resized pixels.\n\n")
        f.write(df_res.to_markdown(index=False))
        
    print("Template Matching evaluation complete.")

if __name__ == "__main__":
    evaluate_template_matching()
