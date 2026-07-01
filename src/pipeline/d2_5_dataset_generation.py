import os
import json
import pandas as pd
import shutil

def generate_dataset():
    DS_FILE = "metadata/dataset_review.json"
    if not os.path.exists(DS_FILE):
        print("No review data found.")
        return
        
    with open(DS_FILE, "r") as f:
        ds_review = json.load(f)
        
    df_feat = pd.read_csv("outputs/features.csv")
    
    # Create dataset directories
    base_dir = "dataset"
    if os.path.exists(base_dir):
        shutil.rmtree(base_dir)
        
    for cls in ['lowercase_a', 'uppercase_A', 'negative']:
        os.makedirs(os.path.join(base_dir, cls), exist_ok=True)
        
    final_labels = []
    
    # Also include original seeds that were used
    with open("metadata/seed_examples.json", "r") as f:
        seeds = json.load(f)
        
    # Mark seeds as accepted
    for cls, lst in seeds.items():
        for sid in lst:
            ds_review[str(sid)] = {'status': 'Accept', 'label': cls, 'confidence': 1.0}
            
    # Copy accepted candidates
    for cid_str, review in ds_review.items():
        if review['status'] == 'Accept':
            cid = int(cid_str)
            label = review['label']
            
            row = df_feat[df_feat['candidate_id'] == cid]
            if row.empty: continue
            
            img_name = row.iloc[0]['image']
            line = row.iloc[0]['line']
            
            src_path = f"outputs/crops_raw/{img_name}/line_{int(line):02d}_candidate_{cid:04d}.png"
            dest_path = f"{base_dir}/{label}/{img_name}_line_{int(line):02d}_cand_{cid:04d}.png"
            
            if os.path.exists(src_path):
                shutil.copy(src_path, dest_path)
                final_labels.append({
                    'candidate_id': cid,
                    'class': label,
                    'source_image': img_name,
                    'source_line': line,
                    'review_status': 'Accepted',
                    'confidence': review.get('confidence', 1.0)
                })
                
    df_final = pd.DataFrame(final_labels)
    os.makedirs("metadata", exist_ok=True)
    df_final.to_csv("metadata/final_labels.csv", index=False)
    
    # Generate Report
    with open("outputs/dataset_generation_report.md", "w") as f:
        f.write("# Deliverable D2.5: Dataset Generation Report\n\n")
        f.write(f"Total verified samples: {len(df_final)}\n\n")
        f.write("## Distribution\n")
        counts = df_final['class'].value_counts()
        for cls, count in counts.items():
            f.write(f"- **{cls}**: {count}\n")
            
    print(f"Dataset generated. Total accepted: {len(df_final)}")

if __name__ == "__main__":
    generate_dataset()
