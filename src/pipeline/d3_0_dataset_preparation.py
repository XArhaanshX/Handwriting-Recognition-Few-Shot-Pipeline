import os
import json
import pandas as pd
from sklearn.model_selection import StratifiedKFold

def prepare_dataset():
    if not os.path.exists("metadata/final_labels.csv"):
        print("Final labels not found.")
        return
        
    df = pd.read_csv("metadata/final_labels.csv")
    
    # 1. Validate dataset integrity & duplicates
    # Ensure candidate_id is unique
    df = df.drop_duplicates(subset=['candidate_id'])
    
    # 2. Generate 5-Fold Stratified CV splits
    # Fixed random seed for reproducibility
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    X = df['candidate_id'].values
    y = df['class'].values
    
    splits = {}
    
    # We will just store train/test for each fold
    # A single holdout test set is replaced by CV as per Patch 11.1
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        train_cids = X[train_idx].tolist()
        test_cids = X[test_idx].tolist()
        
        splits[f"fold_{fold+1}"] = {
            "train": [int(x) for x in train_cids],
            "test": [int(x) for x in test_cids]
        }
        
    os.makedirs("metadata", exist_ok=True)
    with open("metadata/splits.json", "w") as f:
        json.dump(splits, f, indent=4)
        
    # Generate Report
    with open("outputs/dataset_split_report.md", "w") as f:
        f.write("# Deliverable D3.0: Dataset Preparation & Splits\n\n")
        f.write("## Dataset Integrity\n")
        f.write(f"- **Total Unique Candidates:** {len(df)}\n")
        
        counts = df['class'].value_counts()
        for cls, count in counts.items():
            f.write(f"  - {cls}: {count}\n")
            
        f.write("\n## Cross-Validation Splits\n")
        f.write("Using 5-Fold Stratified Cross-Validation (Seed=42).\n\n")
        
        for fold, data in splits.items():
            f.write(f"### {fold.capitalize()}\n")
            f.write(f"- Train size: {len(data['train'])}\n")
            f.write(f"- Test size: {len(data['test'])}\n\n")
            
    print("Dataset preparation complete. Splits saved to metadata/splits.json")

if __name__ == "__main__":
    prepare_dataset()
