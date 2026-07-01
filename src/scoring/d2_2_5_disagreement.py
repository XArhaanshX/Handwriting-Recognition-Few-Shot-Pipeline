import os
import pandas as pd
import numpy as np

def compute_ambiguity():
    # Load optimal K retrievals to see ALL votes
    import json
    with open("outputs/optimal_k.json", "r") as f:
        opt_k = json.load(f)["optimal_k"]
        
    df_ret = pd.read_csv(f"outputs/retrieval_saturation/k_{opt_k}.csv")
    
    # Calculate votes per class for each candidate
    # A vote is simply a retrieval event by a seed of that class
    grouped = df_ret.groupby(['candidate_id', 'seed_class']).size().unstack(fill_value=0)
    
    # Ensure all columns exist
    for cls in ['lowercase_a', 'uppercase_A', 'negative']:
        if cls not in grouped.columns:
            grouped[cls] = 0
            
    grouped = grouped[['lowercase_a', 'uppercase_A', 'negative']]
    grouped['total_votes'] = grouped.sum(axis=1)
    
    # Calculate entropy
    def calc_entropy(row):
        total = row['total_votes']
        if total == 0: return 0
        p = row[['lowercase_a', 'uppercase_A', 'negative']] / total
        p = p[p > 0]
        return -np.sum(p * np.log2(p))
        
    grouped['entropy'] = grouped.apply(calc_entropy, axis=1)
    
    # Calculate vote margin (difference between top 2 classes)
    def calc_margin(row):
        votes = sorted(row[['lowercase_a', 'uppercase_A', 'negative']].values, reverse=True)
        total = row['total_votes']
        if total == 0: return 0
        return (votes[0] - votes[1]) / total
        
    grouped['vote_margin'] = grouped.apply(calc_margin, axis=1)
    
    # Classification
    # High Ambiguity: High entropy OR narrow margin
    # Low Ambiguity: Zero entropy (all votes for one class)
    def classify_ambiguity(row):
        if row['total_votes'] == 0: return "Low" # no votes
        if row['entropy'] > 0.8 or row['vote_margin'] < 0.2:
            return "High"
        elif row['entropy'] > 0.3:
            return "Medium"
        else:
            return "Low"
            
    grouped['ambiguity_class'] = grouped.apply(classify_ambiguity, axis=1)
    
    grouped = grouped.reset_index()
    grouped.to_csv("outputs/ambiguous_candidates.csv", index=False)
    
    # Generate Report
    report_path = "outputs/ambiguity_report.md"
    with open(report_path, "w") as f:
        f.write("# Deliverable D2.2.5: Candidate Ambiguity Analysis\n\n")
        
        counts = grouped['ambiguity_class'].value_counts()
        f.write("## Ambiguity Distribution\n")
        f.write(f"- Low Ambiguity: {counts.get('Low', 0)}\n")
        f.write(f"- Medium Ambiguity: {counts.get('Medium', 0)}\n")
        f.write(f"- High Ambiguity: {counts.get('High', 0)}\n\n")
        
        f.write("> **Note:** High ambiguity candidates will be routed strictly to manual review and cannot be auto-accepted.\n\n")
        
        f.write("## Top 20 Most Ambiguous Candidates\n")
        high = grouped[grouped['ambiguity_class'] == 'High'].sort_values('entropy', ascending=False).head(20)
        f.write(high.to_markdown(index=False))
        
    print("Ambiguity analysis complete.")

if __name__ == "__main__":
    compute_ambiguity()
