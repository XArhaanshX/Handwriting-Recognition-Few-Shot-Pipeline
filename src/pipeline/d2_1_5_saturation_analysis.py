import os
import json
import numpy as np
import pandas as pd

def compute_saturation():
    with open("metadata/seed_examples.json", "r") as f:
        seeds = json.load(f)
        
    with open("outputs/optimal_k.json", "r") as f:
        opt_k = json.load(f)["optimal_k"]
        
    df_k = pd.read_csv(f"outputs/retrieval_saturation/k_{opt_k}.csv")
    
    # We will compute unique candidates discovered as we increase seed count
    # For 'lowercase_a', intervals: 5, 10, 15, 20
    # For 'uppercase_A', intervals: 3, 5, 8, 10
    
    def analyze_class(cls, intervals):
        class_seeds = seeds[cls]
        results = []
        for count in intervals:
            subset = class_seeds[:count]
            # filter df_k to only retrievals from this subset of seeds
            subset_df = df_k[df_k['seed_id'].isin(subset)]
            unique_cids = subset_df['candidate_id'].nunique()
            results.append({'seed_count': count, 'unique_discovered': unique_cids})
        return results
        
    res_a = analyze_class("lowercase_a", [5, 10, 15, 20])
    res_A = analyze_class("uppercase_A", [3, 5, 8, 10])
    
    report_path = "outputs/retrieval_saturation_analysis.md"
    with open(report_path, "w") as f:
        f.write("# Deliverable D2.1.5: Retrieval Saturation Analysis\n\n")
        f.write(f"Using Optimal K = {opt_k}\n\n")
        
        f.write("## Lowercase 'a' Saturation\n")
        f.write("| Seed Count | Unique Candidates Discovered | Marginal Gain |\n")
        f.write("|---|---|---|\n")
        prev = 0
        for r in res_a:
            gain = r['unique_discovered'] - prev
            f.write(f"| {r['seed_count']} | {r['unique_discovered']} | +{gain} |\n")
            prev = r['unique_discovered']
            
        f.write("\n## Uppercase 'A' Saturation\n")
        f.write("| Seed Count | Unique Candidates Discovered | Marginal Gain |\n")
        f.write("|---|---|---|\n")
        prev = 0
        for r in res_A:
            gain = r['unique_discovered'] - prev
            f.write(f"| {r['seed_count']} | {r['unique_discovered']} | +{gain} |\n")
            prev = r['unique_discovered']
            
        f.write("\n## Conclusion\n")
        f.write("Diminishing returns become apparent as marginal gains drop. This determines the true human labeling effort required for the initial seed set in future SLD discovery tasks.\n")

if __name__ == "__main__":
    compute_saturation()
