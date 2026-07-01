import os
import csv
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def extract_features():
    csv_path = os.path.join("outputs", "candidates.csv")
    out_features = os.path.join("outputs", "features.csv")
    out_embeddings = os.path.join("outputs", "embeddings.csv")
    
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return
        
    candidates = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            candidates.append(row)
            
    print(f"Extracting features for {len(candidates)} candidates...")
    
    # We will store feature vectors here
    hu_vectors = []
    hog_vectors = []
    valid_candidates = []
    
    # Output rows for features.csv
    feature_rows = []
    
    for c in candidates:
        img_path = os.path.join("outputs", "crops_raw", c['image'], f"line_{c['line']}_candidate_{int(c['candidate_id']):04d}.png")
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            continue
            
        # The crop is text=white, bg=black (from thresholding).
        # Hu Moments
        moments = cv2.moments(img)
        hu = cv2.HuMoments(moments)
        # Log transform Hu moments
        hu_log = np.zeros((7,))
        for i in range(7):
            # Avoid log(0)
            val = hu[i][0]
            if val != 0:
                hu_log[i] = -1 * np.copysign(1.0, val) * np.log10(abs(val))
            else:
                hu_log[i] = 0.0
                
        # HOG
        # Resize to 32x32 to standardise descriptor length
        resized = cv2.resize(img, (32, 32))
        hog_feat = hog(resized, orientations=8, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
        
        hu_vectors.append(hu_log)
        hog_vectors.append(hog_feat)
        valid_candidates.append(c['candidate_id'])
        
        row = {
            'candidate_id': c['candidate_id'],
            'image': c['image'],
            'line': c['line'],
            'area': c['area'],
            'w': c['w'],
            'h': c['h'],
            'aspect_ratio': float(c['w']) / max(1, float(c['h']))
        }
        for i in range(7):
            row[f'hu_{i}'] = hu_log[i]
        for i in range(len(hog_feat)):
            row[f'hog_{i}'] = hog_feat[i]
            
        feature_rows.append(row)
        
    print("Saving features.csv...")
    with open(out_features, 'w', newline='') as f:
        if not feature_rows: return
        writer = csv.DictWriter(f, fieldnames=feature_rows[0].keys())
        writer.writeheader()
        writer.writerows(feature_rows)
        
    print("Computing embeddings...")
    hu_matrix = np.array(hu_vectors)
    hog_matrix = np.array(hog_vectors)
    
    # Handle NaN/Inf just in case
    hu_matrix = np.nan_to_num(hu_matrix)
    hog_matrix = np.nan_to_num(hog_matrix)
    
    # Standardization isn't strictly necessary for log Hu, but PCA/tSNE prefers it
    hu_norm = (hu_matrix - np.mean(hu_matrix, axis=0)) / (np.std(hu_matrix, axis=0) + 1e-8)
    hog_norm = (hog_matrix - np.mean(hog_matrix, axis=0)) / (np.std(hog_matrix, axis=0) + 1e-8)
    
    # PCA
    pca_hu = PCA(n_components=2).fit_transform(hu_norm)
    pca_hog = PCA(n_components=2).fit_transform(hog_norm)
    
    # t-SNE
    tsne_hu = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(hu_norm)
    tsne_hog = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(hog_norm)
    
    # Save embeddings
    print("Saving embeddings.csv...")
    with open(out_embeddings, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['candidate_id', 'hu_pca_x', 'hu_pca_y', 'hu_tsne_x', 'hu_tsne_y', 'hog_pca_x', 'hog_pca_y', 'hog_tsne_x', 'hog_tsne_y'])
        for i, cid in enumerate(valid_candidates):
            writer.writerow([
                cid, 
                pca_hu[i,0], pca_hu[i,1], tsne_hu[i,0], tsne_hu[i,1],
                pca_hog[i,0], pca_hog[i,1], tsne_hog[i,0], tsne_hog[i,1]
            ])
            
    print("Feature extraction complete.")

if __name__ == "__main__":
    extract_features()
