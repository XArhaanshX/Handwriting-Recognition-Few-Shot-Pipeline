import os
import json
import csv
import numpy as np
import pandas as pd

def compute_retrieval_depth():
    # Setup directories
    os.makedirs("outputs/retrieval_saturation", exist_ok=True)
    
    # Load seeds
    with open("metadata/seed_examples.json", "r") as f:
        seeds = json.load(f)
        
    flat_seeds = []
    for cls, lst in seeds.items():
        for sid in lst:
            flat_seeds.append({'seed_id': sid, 'class': cls})
            
    # Load features
    df_feat = pd.read_csv("outputs/features.csv")
    hog_cols = [c for c in df_feat.columns if c.startswith('hog_')]
    
    feat_matrix = df_feat[hog_cols].values
    cids = df_feat['candidate_id'].values
    
    k_values = [25, 50, 75, 100]
    results_by_k = {}
    
    # Pre-calculate distances for all seeds
    seed_dists = {}
    for seed_obj in flat_seeds:
        sid = seed_obj['seed_id']
        s_cls = seed_obj['class']
        
        seed_row = df_feat[df_feat['candidate_id'] == sid]
        if seed_row.empty: continue
        seed_feat = seed_row[hog_cols].values[0]
        
        dists = np.linalg.norm(feat_matrix - seed_feat, axis=1)
        # Sort and keep top 100 to avoid resorting
        top_indices = np.argsort(dists)[:100]
        
        retrievals = []
        for rank, idx in enumerate(top_indices):
            retrievals.append({
                'candidate_id': int(cids[idx]),
                'seed_id': sid,
                'seed_class': s_cls,
                'distance': float(dists[idx]),
                'rank': rank + 1
            })
        seed_dists[sid] = retrievals
        
    stats = []
    
    for k in k_values:
        all_retrievals = []
        unique_cids = set()
        for sid, rets in seed_dists.items():
            top_k = rets[:k]
            all_retrievals.extend(top_k)
            for r in top_k:
                unique_cids.add(r['candidate_id'])
                
        total_retrievals = len(all_retrievals)
        unique_count = len(unique_cids)
        dup_rate = (total_retrievals - unique_count) / max(1, total_retrievals)
        
        stats.append({
            'K': k,
            'unique': unique_count,
            'dup_rate': dup_rate,
            'retrievals': all_retrievals
        })
        
        # Save csv
        out_path = f"outputs/retrieval_saturation/k_{k}.csv"
        df_k = pd.DataFrame(all_retrievals)
        df_k.to_csv(out_path, index=False)
        
    # Analysis
    max_unique = stats[-1]['unique'] # K=100
    target_unique = 0.90 * max_unique
    
    optimal_k = 100
    for s in stats:
        if s['unique'] >= target_unique:
            optimal_k = s['K']
            break
            
    # Save optimal K for subsequent scripts
    with open("outputs/optimal_k.json", "w") as f:
        json.dump({"optimal_k": optimal_k}, f)
        
    # Generate Report
    report_path = "outputs/retrieval_depth_analysis.md"
    with open(report_path, "w") as f:
        f.write("# Deliverable D2.1: Adaptive Retrieval Depth Analysis\n\n")
        f.write("| K | Unique Candidates | Duplication Rate | Coverage Gain (vs prev K) |\n")
        f.write("|---|---|---|---|\n")
        
        prev_unique = 0
        for s in stats:
            gain = s['unique'] - prev_unique
            f.write(f"| {s['K']} | {s['unique']} | {s['dup_rate']:.1%} | +{gain} |\n")
            prev_unique = s['unique']
            
        f.write("\n## Conclusion\n")
        f.write(f"Max unique discovery at K=100 is {max_unique}.\n")
        f.write(f"90% threshold is {target_unique:.1f}.\n")
        f.write(f"**Optimal K selected: {optimal_k}**\n")
        
    print(f"Adaptive Retrieval complete. Optimal K: {optimal_k}")
    
if __name__ == "__main__":
    compute_retrieval_depth()
