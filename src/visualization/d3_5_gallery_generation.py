import os
import cv2
import csv
import random
import numpy as np
import math

def create_gallery(candidates, output_path, title):
    # Maximum 100 candidates
    candidates = candidates[:100]
    num_candidates = len(candidates)
    
    if num_candidates == 0:
        print(f"Warning: No candidates for {title}")
        return
        
    grid_cols = 10
    grid_rows = math.ceil(num_candidates / grid_cols)
    
    cell_size = 64
    padding = 10
    text_height = 20
    
    cell_full_w = cell_size + 2 * padding
    cell_full_h = cell_size + 2 * padding + text_height
    
    gallery_w = grid_cols * cell_full_w
    gallery_h = grid_rows * cell_full_h
    
    # White background
    gallery = np.ones((gallery_h, gallery_w, 3), dtype=np.uint8) * 255
    
    for idx, c in enumerate(candidates):
        row = idx // grid_cols
        col = idx % grid_cols
        
        # Load image
        img_path = os.path.join("outputs", "crops_raw", c['image'], f"line_{c['line']}_candidate_{int(c['candidate_id']):04d}.png")
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            continue
            
        # We want to display the character as black on white (currently it might be white on black from thresh_inv)
        # Actually in CC we used the thresholded image where text is white. 
        # Let's invert it for the gallery so it's black ink on white paper.
        img = cv2.bitwise_not(img)
        
        # Resize preserving aspect ratio, pad to cell_size x cell_size
        h, w = img.shape
        scale = min(cell_size / w, cell_size / h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        
        resized = cv2.resize(img, (new_w, new_h))
        
        # Convert to BGR to draw colored bounding boxes if needed, but for now just BGR
        resized_bgr = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        
        # Draw border
        cv2.rectangle(resized_bgr, (0, 0), (new_w-1, new_h-1), (200, 200, 200), 1)
        
        # Calculate positioning
        cell_x = col * cell_full_w
        cell_y = row * cell_full_h
        
        paste_x = cell_x + padding + (cell_size - new_w) // 2
        paste_y = cell_y + padding + (cell_size - new_h) // 2
        
        gallery[paste_y:paste_y+new_h, paste_x:paste_x+new_w] = resized_bgr
        
        # Draw label
        label = f"ID:{c['candidate_id']}"
        cv2.putText(gallery, label, (cell_x + 5, cell_y + cell_full_h - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
                    
    cv2.imwrite(output_path, gallery)
    print(f"Saved {output_path}")

def generate_galleries():
    input_csv = os.path.join("outputs", "candidates.csv")
    galleries_dir = os.path.join("outputs", "galleries")
    os.makedirs(galleries_dir, exist_ok=True)
    
    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found.")
        return
        
    candidates = []
    with open(input_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            row['candidate_id'] = int(row['candidate_id'])
            row['area'] = float(row['area'])
            candidates.append(row)
            
    if not candidates:
        print("No candidates found in CSV.")
        return
        
    # 1. First 100
    first_100 = candidates[:100]
    create_gallery(first_100, os.path.join(galleries_dir, "first_100.png"), "First 100")
    
    # 2. Random 100
    random.seed(42)
    random_100 = random.sample(candidates, min(100, len(candidates)))
    create_gallery(random_100, os.path.join(galleries_dir, "random_100.png"), "Random 100")
    
    # 3. Largest 100 (sort by area desc)
    largest_100 = sorted(candidates, key=lambda x: x['area'], reverse=True)[:100]
    create_gallery(largest_100, os.path.join(galleries_dir, "largest_100.png"), "Largest 100")
    
    # 4. Smallest 100 (sort by area asc)
    smallest_100 = sorted(candidates, key=lambda x: x['area'])[:100]
    create_gallery(smallest_100, os.path.join(galleries_dir, "smallest_100.png"), "Smallest 100")
    
    # Report
    report_path = os.path.join("outputs", "gallery_report.md")
    with open(report_path, "w") as f:
        f.write("# Deliverable 3.5: Candidate Gallery Report\n\n")
        f.write("## Overview\n")
        f.write("Galleries generated to enable rapid human inspection of extraction quality.\n\n")
        f.write("## Generated Artifacts\n")
        f.write("- `outputs/galleries/first_100.png`: Candidates sorted sequentially by image/line.\n")
        f.write("- `outputs/galleries/random_100.png`: Uniform random sample of 100 candidates (seed=42).\n")
        f.write("- `outputs/galleries/largest_100.png`: Top 100 candidates by bounding box area.\n")
        f.write("- `outputs/galleries/smallest_100.png`: Bottom 100 candidates by bounding box area.\n\n")
        f.write("## Preliminary Observations (for D4 Audit)\n")
        f.write("Visual inspection of these galleries will immediately highlight issues with over-segmentation (visible in smallest_100) and under-segmentation (visible in largest_100).\n")
        
    print(f"Report saved to {report_path}")

if __name__ == "__main__":
    generate_galleries()
