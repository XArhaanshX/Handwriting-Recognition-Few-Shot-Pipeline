import os
import cv2
import csv

def generate_inventory():
    data_dir = "Data"
    output_dir = "outputs"
    
    # Ensure outputs directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    inventory_data = []
    total_width = 0
    total_height = 0
    total_size = 0
    
    # Process images para_1 to para_9
    for i in range(1, 10):
        filename = f"para_{i}.jpeg"
        filepath = os.path.join(data_dir, filename)
        
        if not os.path.exists(filepath):
            print(f"Warning: {filepath} not found.")
            continue
            
        # Read image
        img = cv2.imread(filepath)
        if img is None:
            print(f"Warning: Could not read {filepath}.")
            continue
            
        height, width, channels = img.shape
        size_bytes = os.path.getsize(filepath)
        size_kb = size_bytes / 1024.0
        
        inventory_data.append({
            "filename": filename,
            "width": width,
            "height": height,
            "channels": channels,
            "size_bytes": size_bytes,
            "size_kb": f"{size_kb:.2f}"
        })
        
        total_width += width
        total_height += height
        total_size += size_bytes
    
    num_images = len(inventory_data)
    
    # Write CSV
    csv_path = os.path.join(output_dir, "inventory.csv")
    with open(csv_path, mode='w', newline='') as f:
        fieldnames = ["filename", "width", "height", "channels", "size_bytes", "size_kb"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        writer.writeheader()
        for row in inventory_data:
            writer.writerow(row)
            
    print(f"Saved {csv_path}")
    
    # Generate Markdown Report
    report_path = os.path.join(output_dir, "inventory_report.md")
    with open(report_path, mode='w') as f:
        f.write("# Deliverable 1: Image Inventory Report\n\n")
        f.write("## Overview\n")
        f.write(f"- **Total Images:** {num_images}\n")
        
        if num_images > 0:
            avg_width = total_width / num_images
            avg_height = total_height / num_images
            avg_size_kb = (total_size / num_images) / 1024.0
            
            f.write(f"- **Average Dimensions:** {avg_width:.1f} x {avg_height:.1f} pixels\n")
            f.write(f"- **Average File Size:** {avg_size_kb:.2f} KB\n\n")
            
            f.write("## File Details\n")
            f.write("| Filename | Dimensions (W x H) | Channels | Size (KB) |\n")
            f.write("|---|---|---|---|\n")
            for row in inventory_data:
                f.write(f"| {row['filename']} | {row['width']} x {row['height']} | {row['channels']} | {row['size_kb']} |\n")
            
            f.write("\n## Anomalies\n")
            anomalies = []
            if num_images != 9:
                anomalies.append(f"Expected 9 images, found {num_images}.")
            
            # Check for size/dimension anomalies (deviations > 20% from mean)
            for row in inventory_data:
                w, h = row['width'], row['height']
                if abs(w - avg_width) / avg_width > 0.2 or abs(h - avg_height) / avg_height > 0.2:
                    anomalies.append(f"`{row['filename']}` dimensions ({w}x{h}) deviate significantly from average.")
                    
            if not anomalies:
                f.write("No anomalies detected.\n")
            else:
                for a in anomalies:
                    f.write(f"- {a}\n")
        else:
            f.write("\n**ERROR:** No images found to process.\n")
            
    print(f"Saved {report_path}")

if __name__ == "__main__":
    generate_inventory()
