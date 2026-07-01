import os
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from collections import Counter

def get_retrieval_predictions(X_train, y_train, X_test, k=3):
    y_pred = []
    y_prob = []
    for test_feat in X_test:
        dists = np.linalg.norm(X_train - test_feat, axis=1)
        top_indices = np.argsort(dists)[:k]
        top_labels = y_train[top_indices]
        
        counts = Counter(top_labels)
        vote = counts.most_common(1)[0][0]
        prob = counts[vote] / k
        
        # Quick heuristic for low confidence: if it's not unanimous or there are conflicting labels
        if prob < 1.0:
            vote = "ambiguous"
        
        y_pred.append(vote)
    return y_pred

def reconstruct_paragraphs():
    df_feat = pd.read_csv("outputs/features.csv")
    df_labels = pd.read_csv("metadata/final_labels.csv")
    df_cands = pd.read_csv("outputs/candidates.csv")
    
    # Train set is the fully verified dataset
    train_df = pd.merge(df_feat, df_labels[['candidate_id', 'class']], on='candidate_id', how='inner')
    hog_cols = [c for c in df_feat.columns if c.startswith('hog_')]
    
    X_train = train_df[hog_cols].values
    y_train = train_df['class'].values
    
    # Prepare models
    models = {
        'HOG_Linear_SVM': SVC(kernel='linear', C=1.0, probability=True),
        'HOG_kNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        
    os.makedirs("outputs/overlays", exist_ok=True)
    
    paras = df_cands['image'].unique()
    
    for para in paras:
        img_path = f"Data/{para}.jpeg"
        if not os.path.exists(img_path):
            img_path = f"Data/{para}.jpg"
            if not os.path.exists(img_path): continue
            
        # We will generate an overlay for each model
        # To do so, we need to predict on ALL candidates from this paragraph
        para_cands = df_cands[df_cands['image'] == para]
        
        # Merge with features to get X_test
        para_feat = pd.merge(para_cands, df_feat, on='candidate_id', how='inner')
        if para_feat.empty: continue
        
        X_test = para_feat[hog_cols].values
        
        # Get predictions for all models
        preds = {}
        for name, model in models.items():
            preds[name] = model.predict(X_test)
            
            # Simple thresholding for SVM to find 'ambiguous'
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test)
                max_probs = np.max(probs, axis=1)
                
                # If confidence < 0.6, mark ambiguous
                ambig_mask = max_probs < 0.6
                preds[name] = np.where(ambig_mask, 'ambiguous', preds[name])
                
        # Add retrieval
        preds['Retrieval_Top3'] = get_retrieval_predictions(X_train, y_train, X_test, k=3)
        
        for name, y_pred in preds.items():
            img = Image.open(img_path).convert('RGB')
            draw = ImageDraw.Draw(img)
            
            for i, row in para_feat.iterrows():
                label = y_pred[i]
                
                # We only draw boxes for target classes or ambiguous
                if label == 'negative':
                    continue
                    
                x, y, w, h = row['x'], row['y'], row['w_x'], row['h_x']
                cid = row['candidate_id']
                
                color = 'green'
                if label == 'uppercase_A': color = 'blue'
                elif label == 'ambiguous': color = 'yellow'
                elif label not in ['lowercase_a', 'uppercase_A']:
                    color = 'red' # Error/unknown
                    
                draw.rectangle([x, y, x+w, y+h], outline=color, width=3)
                # draw.text((x, y-10), f"{label[:1]}_{cid}", fill=color)
                
            img.save(f"outputs/overlays/{para}_{name}_overlay.png")
            
    # Also dump predictions to CSV for coverage analysis
    # Let's run inference on ALL features and save
    all_feat = pd.merge(df_cands, df_feat, on='candidate_id', how='inner')
    X_all = all_feat[hog_cols].values
    
    all_preds = pd.DataFrame({'candidate_id': all_feat['candidate_id'], 'image': all_feat['image_x']})
    for name, model in models.items():
        all_preds[name] = model.predict(X_all)
        
    all_preds['Retrieval_Top3'] = get_retrieval_predictions(X_train, y_train, X_all, k=3)
    
    all_preds.to_csv("outputs/paragraph_metrics.csv", index=False)
    
    with open("outputs/paragraph_evaluation_report.md", "w") as f:
        f.write("# Deliverable D3.10: Paragraph Reconstruction\n\n")
        f.write("Generated visual overlays mapping predictions back to original coordinates.\n")
        f.write("Green = lowercase_a, Blue = uppercase_A, Yellow = Ambiguous.\n")
        
    print("Paragraph reconstruction complete.")

if __name__ == "__main__":
    reconstruct_paragraphs()
