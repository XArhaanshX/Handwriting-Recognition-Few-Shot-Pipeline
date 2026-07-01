import json
import pandas as pd
import os

def analyze_errors():
    DS_FILE = "metadata/dataset_review.json"
    if not os.path.exists(DS_FILE):
        print("No review data found.")
        return
        
    with open(DS_FILE, "r") as f:
        ds_review = json.load(f)
        
    # Find false positives: high confidence but rejected
    df_cons = pd.read_csv("outputs/consensus_scores.csv")
    df_feat = pd.read_csv("outputs/features.csv")
    
    false_positives = []
    
    for cid_str, review in ds_review.items():
        if review['status'] == 'Reject':
            cid = int(cid_str)
            cons_row = df_cons[df_cons['candidate_id'] == cid]
            if cons_row.empty: continue
            
            conf = cons_row.iloc[0]['confidence']
            if conf > 0.5: # High confidence rejection
                feat_row = df_feat[df_feat['candidate_id'] == cid].iloc[0]
                
                # Classify error mode based on simple geometry heuristics
                aspect = feat_row['aspect_ratio']
                if aspect > 1.5:
                    error_type = "Merged Letters"
                elif aspect < 0.5:
                    error_type = "Fragment"
                elif feat_row['area'] < 50:
                    error_type = "Punctuation/Noise"
                else:
                    error_type = "Similar Shape Character"
                    
                false_positives.append({
                    'candidate_id': cid,
                    'proposed_label': cons_row.iloc[0]['proposed_label'],
                    'confidence': conf,
                    'error_type': error_type
                })
                
    df_fp = pd.DataFrame(false_positives)
    
    with open("outputs/error_analysis_report.md", "w") as f:
        f.write("# Deliverable D2.7: Error Analysis\n\n")
        f.write("Analysis of false positives (candidates proposed with >0.5 confidence but rejected).\n\n")
        
        if not df_fp.empty:
            f.write("## Failure Modes Frequency\n")
            counts = df_fp['error_type'].value_counts()
            f.write(counts.to_markdown() + "\n\n")
            
            f.write("## False Positive Examples\n")
            f.write(df_fp.sort_values('confidence', ascending=False).head(20).to_markdown(index=False))
        else:
            f.write("No high-confidence false positives found.\n")
            
    print("Error analysis complete.")

if __name__ == "__main__":
    analyze_errors()
