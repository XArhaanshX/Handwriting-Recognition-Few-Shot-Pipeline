import os
import pandas as pd

def get_review_queue():
    if not os.path.exists("outputs/consensus_scores.csv"):
        return pd.DataFrame()
        
    df_cons = pd.read_csv("outputs/consensus_scores.csv")
    
    # Load ambiguity data to filter out high ambiguity candidates
    if os.path.exists("outputs/ambiguous_candidates.csv"):
        df_amb = pd.read_csv("outputs/ambiguous_candidates.csv")
        high_amb_cids = df_amb[df_amb['ambiguity_class'] == 'High']['candidate_id'].values
    else:
        high_amb_cids = []
        
    # Load exact duplicates to avoid reviewing duplicates
    if os.path.exists("outputs/duplicate_candidates.csv"):
        df_dup = pd.read_csv("outputs/duplicate_candidates.csv")
        # keep cid_1, ignore cid_2
        exact_dups = df_dup[df_dup['type'] == 'Exact']['cid_2'].values
    else:
        exact_dups = []
        
    # Queue Priority:
    # 1. High Ambiguity (Requires explicit human review immediately to resolve conflict)
    # 2. High Confidence (Easy accepts)
    # 3. Medium Confidence
    # 4. Low Confidence
    
    def assign_priority(row):
        cid = row['candidate_id']
        if cid in high_amb_cids:
            return 1 # Priority 1
        elif row['confidence'] > 0.7:
            return 2 # High confidence
        elif row['confidence'] > 0.4:
            return 3 # Medium
        else:
            return 4 # Low
            
    df_cons['priority'] = df_cons.apply(assign_priority, axis=1)
    
    # Filter out duplicates
    df_cons = df_cons[~df_cons['candidate_id'].isin(exact_dups)]
    
    # Sort by priority ascending (1 is highest), then confidence descending
    df_queue = df_cons.sort_values(['priority', 'confidence'], ascending=[True, False])
    
    # Deduplicate candidates that received multiple proposed labels (keep highest confidence)
    df_queue = df_queue.drop_duplicates(subset=['candidate_id'], keep='first')
    
    return df_queue
