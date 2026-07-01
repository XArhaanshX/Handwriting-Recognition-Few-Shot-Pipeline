import os
import pandas as pd

def compare_models():
    models = []
    
    if os.path.exists("outputs/template_matching_metrics.csv"):
        df = pd.read_csv("outputs/template_matching_metrics.csv")
        best = df.loc[df['Mean_F1'].idxmax()]
        models.append({'Model': f"Template Matching ({best['Metric']})", 'Mean_Accuracy': best['Mean_Accuracy'], 'Mean_F1': best['Mean_F1']})
        
    if os.path.exists("outputs/hu_knn_metrics.csv"):
        df = pd.read_csv("outputs/hu_knn_metrics.csv")
        best = df.loc[df['Mean_F1'].idxmax()]
        models.append({'Model': f"Hu Moments + kNN (k={best['K']})", 'Mean_Accuracy': best['Mean_Accuracy'], 'Mean_F1': best['Mean_F1']})
        
    if os.path.exists("outputs/hog_knn_metrics.csv"):
        df = pd.read_csv("outputs/hog_knn_metrics.csv")
        best = df.loc[df['Mean_F1'].idxmax()]
        models.append({'Model': f"HOG + kNN (k={best['K']})", 'Mean_Accuracy': best['Mean_Accuracy'], 'Mean_F1': best['Mean_F1']})
        
    if os.path.exists("outputs/hog_svm_metrics.csv"):
        df = pd.read_csv("outputs/hog_svm_metrics.csv")
        best = df.loc[df['Mean_F1'].idxmax()]
        models.append({'Model': f"HOG + SVM ({best['Model']})", 'Mean_Accuracy': best['Mean_Accuracy'], 'Mean_F1': best['Mean_F1']})
        
    if os.path.exists("outputs/retrieval_classifier_metrics.csv"):
        df = pd.read_csv("outputs/retrieval_classifier_metrics.csv")
        best = df.loc[df['Mean_F1'].idxmax()]
        models.append({'Model': f"Retrieval Classifier (Top-{best['Top-K']})", 'Mean_Accuracy': best['Mean_Accuracy'], 'Mean_F1': best['Mean_F1']})
        
    df_comp = pd.DataFrame(models)
    
    if not df_comp.empty:
        df_comp = df_comp.sort_values('Mean_F1', ascending=False)
        df_comp.to_csv("outputs/model_comparison.csv", index=False)
        
        with open("outputs/model_comparison_report.md", "w") as f:
            f.write("# Deliverable D3.8: Model Comparison Dashboard\n\n")
            f.write(df_comp.to_markdown(index=False))
            
    print("Model comparison complete.")

if __name__ == "__main__":
    compare_models()
