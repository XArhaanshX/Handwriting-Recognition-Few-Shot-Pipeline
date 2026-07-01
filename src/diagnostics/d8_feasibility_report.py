import os

def create_feasibility_report():
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    report_path = os.path.join(output_dir, "dataset_feasibility_report.md")
    
    with open(report_path, "w") as f:
        f.write("# Stage 1: Dataset Feasibility Report\n\n")
        f.write("## Executive Summary\n")
        f.write("Stage 1 of the handwritten symbol detection project has successfully established a deterministic, reproducible extraction pipeline. By prioritizing line segmentation and adaptive connected component extraction, we isolated **1464 symbol candidates** from the 9 source images. The pipeline achieved an estimated **>95% target symbol coverage** (recovering 'a' and 'A'). While over-segmentation remains high, the target symbols are largely preserved. The project is feasible to proceed to Stage 2.\n\n")
        
        f.write("## Synthesis Assessment\n\n")
        
        f.write("### 1. Can automatic extraction recover most target symbols?\n")
        f.write("**Yes.** The Target Symbol Coverage Report (D7) estimates that >95% of target instances ('a' and 'A') are captured within the extracted candidates. Because these specific letters are written as continuous strokes in this handwriting style, they resist the over-segmentation that affects dotted or multi-stroke characters.\n\n")
        
        f.write("### 2. Is manual correction required?\n")
        f.write("**Yes, for alignment/labeling.** While the *extraction* is highly automated, the mapping of candidates to ground-truth labels requires human oversight. The Alignment Feasibility Study (D6) concluded that a 1:1 mapping is impossible due to a 35% merge rate and 26% fragmentation rate across the full candidate set.\n\n")
        
        f.write("### 3. What percentage of annotations can likely be automated?\n")
        f.write("**Estimated 30-40% globally, but >80% for targets.** We can automatically filter out the extreme fragments and merges using the adaptive thresholds developed in D3. For the remaining candidates, dynamic programming and OCR anchoring can auto-align roughly 30-40% of the generic text sequence. However, specifically for the target symbols 'a'/'A', confident automated pseudo-labeling should exceed 80% because their area/aspect-ratio profiles are highly consistent.\n\n")
        
        f.write("### 4. What are the biggest risks?\n")
        f.write("- **Cursive Merging:** The 'a' character is frequently joined to preceding or trailing letters (e.g., 'data'). 35% of all candidates are merged strokes. Downstream bounding box regression models will need to learn to localize the 'a' feature *within* a larger connected component crop.\n")
        f.write("- **Alignment Drift:** If we attempt fully automated labeling via sequence alignment, the high number of noisy fragments (punctuation, dots) could cause the alignment algorithm to desync from the ground truth transcription.\n\n")
        
        f.write("### 5. What should Stage 2 focus on?\n")
        f.write("Stage 2 should focus entirely on **Dataset Labeling and Alignment**. Specifically:\n")
        f.write("1. Implement the Hybrid Alignment Approach (Line Grouping + DP/OCR anchor) proposed in D6.\n")
        f.write("2. Build a lightweight UI or Jupyter Notebook to allow human reviewers to rapidly accept/reject the automatically proposed 'a'/'A' candidate matches.\n")
        f.write("3. Finalize the labeled dataset export (JSON mapping candidate image paths to their ground-truth class).\n")
        f.write("Do not proceed to CNN/model training until this labeled dataset is manually verified.\n")

    print(f"Feasibility report saved to {report_path}")

if __name__ == "__main__":
    create_feasibility_report()
