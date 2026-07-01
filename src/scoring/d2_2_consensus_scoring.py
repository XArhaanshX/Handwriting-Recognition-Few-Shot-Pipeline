import os
import json
import pandas as pd
import numpy as np

def compute_consensus():
    with open("outputs/optimal_k.json", "r") as f:
        opt_k = json.load(f)["optimal_k"]
        
    df_ret = pd.read_csv(f"outputs/retrieval_saturation/k_{opt_k}.csv")
    
    # We want to calculate consensus scores for each candidate per class
    # Since a candidate might be retrieved by both 'a' and 'A' seeds, we should group by (candidate_id, seed_class)
    
    with open("metadata/seed_examples.json", "r") as f:
        seeds = json.load(f)
        
    total_seeds_per_class = {c: len(lst) for c, lst in seeds.items()}
    
    # Group by candidate_id and seed_class
    grouped = df_ret.groupby(['candidate_id', 'seed_class'])
    
    results = []
    
    for (cid, s_cls), group in grouped:
        retrieval_freq = len(group)
        unique_seeds = group['seed_id'].nunique()
        avg_dist = group['distance'].mean()
        min_dist = group['distance'].min()
        
        results.append({
            'candidate_id': cid,
            'proposed_label': s_cls,
            'retrieval_frequency': retrieval_freq,
            'unique_seeds': unique_seeds,
            'average_distance': avg_dist,
            'minimum_distance': min_dist
        })
        
    df_cons = pd.DataFrame(results)
    
    if df_cons.empty:
        print("No consensus data to process.")
        return

    # Normalize components 0-1 across the entire dataset (or per class? Let's do globally for simplicity)
    # frequency_score: higher is better
    max_freq = df_cons['retrieval_frequency'].max()
    df_cons['frequency_score'] = df_cons['retrieval_frequency'] / max_freq if max_freq > 0 else 0
    
    # unique_seed_score: higher is better. Max possible is total seeds for that class
    df_cons['unique_seed_score'] = df_cons.apply(lambda row: row['unique_seeds'] / total_seeds_per_class[row['proposed_label']], axis=1)
    
    # distance_score: lower distance is better. Map distance -> score where 0 dist = 1.0 score
    # We use 1 / (1 + min_dist) as a robust non-linear inversion that naturally bounds 0-1
    df_cons['distance_score'] = 1.0 / (1.0 + df_cons['minimum_distance'])
    
    # Compute final confidence
    df_cons['confidence'] = (0.4 * df_cons['frequency_score']) + \
                            (0.4 * df_cons['unique_seed_score']) + \
                            (0.2 * df_cons['distance_score'])
                            
    # If a candidate is proposed for multiple classes, keep the one with the highest confidence
    # (The ambiguity analysis script will analyze this conflict, but for general output, we just keep all rows and sort)
    # Actually, the user asked to store: candidate_id, frequency_score, unique_seed_score, distance_score, confidence
    # Let's also keep proposed_label
    
    # Sort by confidence descending
    df_cons = df_cons.sort_values(by='confidence', ascending=False)
    
    out_cols = ['candidate_id', 'proposed_label', 'frequency_score', 'unique_seed_score', 'distance_score', 'confidence']
    df_cons[out_cols].to_csv("outputs/consensus_scores.csv", index=False)
    
    # Generate report
    with open("outputs/confidence_component_analysis.md", "w") as f:
        f.write("# Deliverable D2.2: Confidence Component Analysis\n\n")
        f.write("## Component Distributions\n")
        f.write(f"- **Frequency Score Avg:** {df_cons['frequency_score'].mean():.4f}\n")
        f.write(f"- **Unique Seed Score Avg:** {df_cons['unique_seed_score'].mean():.4f}\n")
        f.write(f"- **Distance Score Avg:** {df_cons['distance_score'].mean():.4f}\n")
        f.write(f"- **Final Confidence Avg:** {df_cons['confidence'].mean():.4f}\n\n")
        
        f.write("## Component Correlations (with Confidence)\n")
        corr = df_cons[['frequency_score', 'unique_seed_score', 'distance_score', 'confidence']].corr()
        f.write(corr['confidence'].to_markdown())
        
        f.write("\n\n## Top 100 Highest Confidence Candidates\n")
        f.write(df_cons[out_cols].head(100).to_markdown(index=False))

    print("Consensus scoring complete.")

if __name__ == "__main__":
    compute_consensus()
