import os
import pandas as pd
import numpy as np

def compute_duplicates():
    df_feat = pd.read_csv("outputs/features.csv")
    
    hog_cols = [c for c in df_feat.columns if c.startswith('hog_')]
    feat_matrix = df_feat[hog_cols].values
    
    cids = df_feat['candidate_id'].values
    images = df_feat['image'].values
    lines = df_feat['line'].values
    areas = df_feat['area'].values
    aspects = df_feat['aspect_ratio'].values
    
    duplicates = []
    
    # Simple O(N^2) pairwise comparison since N=1464 is small
    # To optimize, we only compare candidates within the same paragraph and line
    
    # Pre-group by image and line to speed up
    for name, group in df_feat.groupby(['image', 'line']):
        indices = group.index.values
        n = len(indices)
        
        for i in range(n):
            for j in range(i + 1, n):
                idx1 = indices[i]
                idx2 = indices[j]
                
                # Check spatial overlap via bounding boxes if we had them,
                # but we only have area and w, h.
                # Let's rely on HOG distance.
                
                f1 = feat_matrix[idx1]
                f2 = feat_matrix[idx2]
                
                dist = np.linalg.norm(f1 - f2)
                
                # Exact duplicate if HOG is identical
                if dist < 1e-5:
                    duplicates.append({
                        'cid_1': cids[idx1],
                        'cid_2': cids[idx2],
                        'type': 'Exact',
                        'distance': dist
                    })
                # Near duplicate if distance is extremely small
                elif dist < 0.2:
                    duplicates.append({
                        'cid_1': cids[idx1],
                        'cid_2': cids[idx2],
                        'type': 'Near',
                        'distance': dist
                    })
                    
    df_dup = pd.DataFrame(duplicates)
    if df_dup.empty:
        df_dup = pd.DataFrame(columns=['cid_1', 'cid_2', 'type', 'distance'])
        
    df_dup.to_csv("outputs/duplicate_candidates.csv", index=False)
    
    exact_count = len(df_dup[df_dup['type'] == 'Exact']) if not df_dup.empty else 0
    near_count = len(df_dup[df_dup['type'] == 'Near']) if not df_dup.empty else 0
    
    report_path = "outputs/duplicate_analysis_report.md"
    with open(report_path, "w") as f:
        f.write("# Deliverable D2.4.5: Duplicate Candidate Analysis\n\n")
        f.write(f"- **Exact Duplicates:** {exact_count}\n")
        f.write(f"- **Near Duplicates:** {near_count}\n\n")
        
        f.write("## Sample Duplicates\n")
        if not df_dup.empty:
            f.write(df_dup.head(20).to_markdown(index=False))
        else:
            f.write("No duplicates found.\n")
            
    print(f"Duplicate analysis complete. Exact: {exact_count}, Near: {near_count}")

if __name__ == "__main__":
    compute_duplicates()
