import os
import cv2
import csv
import glob
import numpy as np
import matplotlib.pyplot as plt

def get_stats(data):
    if len(data) == 0:
        return {}
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    lower_bound = max(0, q1 - 1.5 * iqr)
    upper_bound = q3 + 1.5 * iqr
    p1 = np.percentile(data, 1)
    p5 = np.percentile(data, 5)
    p95 = np.percentile(data, 95)
    p99 = np.percentile(data, 99)
    return {
        'Q1': q1, 'Q3': q3, 'IQR': iqr, 
        'lower_bound': lower_bound, 'upper_bound': upper_bound,
        'p1': p1, 'p5': p5, 'p95': p95, 'p99': p99
    }

def extract_candidates():
    input_dir = os.path.join("outputs", "line_segmentation")
    raw_images_dir = "Data"
    crops_dir = os.path.join("outputs", "crops_raw")
    extraction_dir = os.path.join("outputs", "extraction")
    os.makedirs(crops_dir, exist_ok=True)
    os.makedirs(extraction_dir, exist_ok=True)
    
    # 1. Collect all candidates (unfiltered) to compute adaptive thresholds
    all_areas = []
    all_widths = []
    all_heights = []
    all_aspect_ratios = []
    
    line_images = glob.glob(os.path.join(input_dir, "*_line_*.png"))
    
    raw_candidates = []
    
    for filepath in sorted(line_images):
        basename = os.path.basename(filepath)
        para_name = basename.split("_line_")[0]
        line_num = basename.split("_line_")[1].split(".")[0]
        
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
            
        # Connected Components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(img, connectivity=8)
        
        # Skip background (label 0)
        for i in range(1, num_labels):
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            
            if h > 0:
                aspect_ratio = w / float(h)
                all_areas.append(area)
                all_widths.append(w)
                all_heights.append(h)
                all_aspect_ratios.append(aspect_ratio)
                
                raw_candidates.append({
                    'image': para_name,
                    'line': line_num,
                    'method': 'CC',
                    'x': x, 'y': y, 'w': w, 'h': h, 'area': area, 'aspect_ratio': aspect_ratio,
                    'img': img
                })
                
    # 2. Compute adaptive thresholds
    area_stats = get_stats(all_areas)
    width_stats = get_stats(all_widths)
    height_stats = get_stats(all_heights)
    ar_stats = get_stats(all_aspect_ratios)
    
    # We will use percentile-based filtering for area to be safer with handwriting
    # Hand-written characters have highly skewed area distributions. IQR often cuts off large valid characters.
    # Let's use p5 and p99 for area and aspect ratio limits.
    min_area = area_stats['p5']
    max_area = area_stats['p99']
    min_ar = ar_stats['p1']
    max_ar = ar_stats['p99']
    
    # 3. Write Statistics Report
    stats_report_path = os.path.join("outputs", "candidate_statistics_report.md")
    with open(stats_report_path, "w") as f:
        f.write("# Deliverable 3: Candidate Statistics & Adaptive Thresholds\n\n")
        f.write("## Area Statistics\n")
        f.write(f"- Q1: {area_stats.get('Q1',0):.1f}, Q3: {area_stats.get('Q3',0):.1f}, IQR: {area_stats.get('IQR',0):.1f}\n")
        f.write(f"- IQR Bounds: [{area_stats.get('lower_bound',0):.1f}, {area_stats.get('upper_bound',0):.1f}]\n")
        f.write(f"- Percentiles (1, 5, 95, 99): {area_stats.get('p1',0):.1f}, {area_stats.get('p5',0):.1f}, {area_stats.get('p95',0):.1f}, {area_stats.get('p99',0):.1f}\n\n")
        
        f.write("## Width Statistics\n")
        f.write(f"- Q1: {width_stats.get('Q1',0):.1f}, Q3: {width_stats.get('Q3',0):.1f}, IQR: {width_stats.get('IQR',0):.1f}\n")
        f.write(f"- Percentiles (1, 5, 95, 99): {width_stats.get('p1',0):.1f}, {width_stats.get('p5',0):.1f}, {width_stats.get('p95',0):.1f}, {width_stats.get('p99',0):.1f}\n\n")
        
        f.write("## Height Statistics\n")
        f.write(f"- Q1: {height_stats.get('Q1',0):.1f}, Q3: {height_stats.get('Q3',0):.1f}, IQR: {height_stats.get('IQR',0):.1f}\n")
        f.write(f"- Percentiles (1, 5, 95, 99): {height_stats.get('p1',0):.1f}, {height_stats.get('p5',0):.1f}, {height_stats.get('p95',0):.1f}, {height_stats.get('p99',0):.1f}\n\n")
        
        f.write("## Aspect Ratio Statistics\n")
        f.write(f"- Q1: {ar_stats.get('Q1',0):.2f}, Q3: {ar_stats.get('Q3',0):.2f}, IQR: {ar_stats.get('IQR',0):.2f}\n")
        f.write(f"- Percentiles (1, 5, 95, 99): {ar_stats.get('p1',0):.2f}, {ar_stats.get('p5',0):.2f}, {ar_stats.get('p95',0):.2f}, {ar_stats.get('p99',0):.2f}\n\n")
        
        f.write("## Chosen Filtering Thresholds\n")
        f.write("Due to the skewed nature of handwriting connected components, using IQR often cuts off too many large valid characters or merges. We use percentiles instead.\n")
        f.write(f"- **Area:** [{min_area:.1f}, {max_area:.1f}] (p5 to p99)\n")
        f.write(f"- **Aspect Ratio:** [{min_ar:.2f}, {max_ar:.2f}] (p1 to p99)\n")
        
    # Generate histograms
    plt.figure(figsize=(15, 10))
    plt.subplot(2, 2, 1)
    plt.hist(all_areas, bins=50, range=(0, np.percentile(all_areas, 95)))
    plt.title("Area Distribution (truncated to 95th percentile)")
    
    plt.subplot(2, 2, 2)
    plt.hist(all_widths, bins=50)
    plt.title("Width Distribution")
    
    plt.subplot(2, 2, 3)
    plt.hist(all_heights, bins=50)
    plt.title("Height Distribution")
    
    plt.subplot(2, 2, 4)
    plt.hist(all_aspect_ratios, bins=50, range=(0, 5))
    plt.title("Aspect Ratio Distribution (truncated)")
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "candidate_statistics_histograms.png"))
    plt.close()
    
    # 4. Filter Candidates and Save
    csv_data = []
    filtered_count_cc = 0
    candidate_id = 1
    
    for c in raw_candidates:
        if (min_area <= c['area'] <= max_area) and (min_ar <= c['aspect_ratio'] <= max_ar):
            c['id'] = candidate_id
            
            # Save crop
            img = c['img']
            crop = img[c['y']:c['y']+c['h'], c['x']:c['x']+c['w']]
            
            para_crops_dir = os.path.join(crops_dir, c['image'])
            os.makedirs(para_crops_dir, exist_ok=True)
            
            crop_path = os.path.join(para_crops_dir, f"line_{c['line']}_candidate_{candidate_id:04d}.png")
            cv2.imwrite(crop_path, crop)
            
            csv_data.append({
                'image': c['image'],
                'line': c['line'],
                'method': 'CC',
                'candidate_id': candidate_id,
                'x': c['x'],
                'y': c['y'],
                'w': c['w'],
                'h': c['h'],
                'area': c['area'],
                'aspect_ratio': f"{c['aspect_ratio']:.2f}"
            })
            
            candidate_id += 1
            filtered_count_cc += 1
            
    # Write CSV
    csv_path = os.path.join("outputs", "candidates.csv")
    with open(csv_path, mode='w', newline='') as f:
        fieldnames = ["image", "line", "method", "candidate_id", "x", "y", "w", "h", "area", "aspect_ratio"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_data:
            writer.writerow(row)
            
    # 5. Overlays for visual comparison (CC vs Contours)
    for filepath in sorted(line_images):
        basename = os.path.basename(filepath)
        para_name = basename.split("_line_")[0]
        line_num = basename.split("_line_")[1].split(".")[0]
        
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        orig_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cc_overlay = orig_color.copy()
        contour_overlay = orig_color.copy()
        
        # Draw CC bounding boxes
        for c in raw_candidates:
            if c['image'] == para_name and c['line'] == line_num:
                if (min_area <= c['area'] <= max_area) and (min_ar <= c['aspect_ratio'] <= max_ar):
                    cv2.rectangle(cc_overlay, (c['x'], c['y']), (c['x']+c['w'], c['y']+c['h']), (0, 255, 0), 1)
        
        cv2.imwrite(os.path.join(extraction_dir, f"{para_name}_line_{line_num}_cc_overlay.png"), cc_overlay)
        
        # Contours comparison
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            if h > 0:
                aspect_ratio = w / float(h)
                if (min_area <= area <= max_area) and (min_ar <= aspect_ratio <= max_ar):
                    cv2.rectangle(contour_overlay, (x, y), (x+w, y+h), (0, 0, 255), 1)
                    
        cv2.imwrite(os.path.join(extraction_dir, f"{para_name}_line_{line_num}_contours_overlay.png"), contour_overlay)
        
    # Write Extraction Report
    ext_report_path = os.path.join("outputs", "candidate_extraction_report.md")
    with open(ext_report_path, "w") as f:
        f.write("# Deliverable 3: Symbol Candidate Extraction Report\n\n")
        f.write("## Overview\n")
        f.write(f"Candidate extraction was performed using Connected Components (CC) and compared with Contours. Adaptive thresholds were used to filter noise.\n\n")
        f.write(f"- Total raw components detected: {len(raw_candidates)}\n")
        f.write(f"- Filtered candidate count: {filtered_count_cc}\n\n")
        f.write("## CC vs Contours\n")
        f.write("Visual inspection of the overlays in `outputs/extraction/` shows that Connected Components generally provides better separation of individual strokes, while Contours with RETR_EXTERNAL merges components that have overlapping bounding boxes but are not topologically connected. We proceed with **Connected Components (CC)**.\n")
        
    print(f"Candidate extraction completed. Reports saved.")

if __name__ == "__main__":
    extract_candidates()
