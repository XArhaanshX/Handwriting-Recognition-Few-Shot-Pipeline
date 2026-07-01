import json
import pandas as pd
import os

def analyze_effort():
    DS_FILE = "metadata/dataset_review.json"
    if not os.path.exists(DS_FILE):
        return
        
    with open(DS_FILE, "r") as f:
        ds_review = json.load(f)
        
    total_reviewed = len(ds_review)
    total_accepted = sum(1 for v in ds_review.values() if v['status'] == 'Accept')
    total_rejected = sum(1 for v in ds_review.values() if v['status'] == 'Reject')
    
    # Calculate time
    total_time_seconds = sum(v.get('time_spent', 2.0) for v in ds_review.values()) # Default to 2s if missing
    
    # Baseline A: Manual review of all 1464 candidates
    baseline_A_actions = 1464
    baseline_A_time = 1464 * 3.0 # Assume 3 seconds per candidate for full manual scanning
    
    # Baseline B: Retrieval Assisted
    baseline_B_actions = total_reviewed
    baseline_B_time = total_time_seconds
    
    time_saved = baseline_A_time - baseline_B_time
    action_reduction = (baseline_A_actions - baseline_B_actions) / baseline_A_actions
    
    with open("outputs/human_effort_report.md", "w") as f:
        f.write("# Deliverable D2.8: Human Effort Analysis\n\n")
        
        f.write("## Labeling Efficiency Metrics\n")
        f.write(f"- Total Candidates Proposed & Reviewed: {total_reviewed}\n")
        f.write(f"- Accepted: {total_accepted}\n")
        f.write(f"- Rejected: {total_rejected}\n")
        f.write(f"- Acceptance Rate: {total_accepted / max(1, total_reviewed):.1%}\n\n")
        
        f.write("## Baseline A (Full Manual Search) vs Baseline B (Retrieval Assisted)\n")
        f.write(f"- **Manual Review Actions Needed:** {baseline_A_actions}\n")
        f.write(f"- **Retrieval Review Actions Used:** {baseline_B_actions}\n")
        f.write(f"- **Action Reduction:** {action_reduction:.1%}\n\n")
        
        f.write(f"- **Estimated Manual Time:** {baseline_A_time / 60:.1f} minutes\n")
        f.write(f"- **Actual Retrieval Time:** {baseline_B_time / 60:.1f} minutes\n")
        f.write(f"- **Time Saved:** {time_saved / 60:.1f} minutes\n")

    print("Effort analysis complete.")

if __name__ == "__main__":
    analyze_effort()
