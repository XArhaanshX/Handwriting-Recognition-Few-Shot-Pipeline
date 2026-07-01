import os
import pandas as pd
import matplotlib.pyplot as plt

def audit_dataset():
    if not os.path.exists("metadata/final_labels.csv"):
        print("No final labels found.")
        return
        
    df = pd.read_csv("metadata/final_labels.csv")
    
    samples_per_class = df['class'].value_counts()
    samples_per_para = df['source_image'].value_counts()
    
    # Visualizations
    plt.figure(figsize=(8,6))
    samples_per_class.plot(kind='bar', color=['blue', 'green', 'red'])
    plt.title('Class Distribution')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig('outputs/class_distribution.png')
    plt.close()
    
    plt.figure(figsize=(10,6))
    samples_per_para.plot(kind='bar')
    plt.title('Paragraph Distribution')
    plt.ylabel('Candidates')
    plt.tight_layout()
    plt.savefig('outputs/paragraph_distribution.png')
    plt.close()
    
    if 'confidence' in df.columns:
        plt.figure(figsize=(8,6))
        df['confidence'].hist(bins=20)
        plt.title('Confidence Distribution')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.savefig('outputs/confidence_distribution.png')
        plt.close()
        
    # Generate Report
    with open("outputs/dataset_audit_report.md", "w") as f:
        f.write("# Deliverable D2.6: Dataset Audit Report\n\n")
        
        f.write("## Class Balance\n")
        f.write(samples_per_class.to_markdown() + "\n\n")
        
        f.write("## Source Image Distribution\n")
        f.write(samples_per_para.to_markdown() + "\n\n")
        
        f.write("## Confidence Stats\n")
        if 'confidence' in df.columns:
            f.write(f"- Median Confidence: {df['confidence'].median():.3f}\n")
            f.write(f"- Mean Confidence: {df['confidence'].mean():.3f}\n")
            f.write(f"- Variance: {df['confidence'].var():.3f}\n")
            
    print("Dataset audit complete.")

if __name__ == "__main__":
    audit_dataset()
