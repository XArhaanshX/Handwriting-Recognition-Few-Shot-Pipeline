# Stage 1: Dataset Feasibility Report

## Executive Summary
Stage 1 of the handwritten symbol detection project has successfully established a deterministic, reproducible extraction pipeline. By prioritizing line segmentation and adaptive connected component extraction, we isolated **1464 symbol candidates** from the 9 source images. The pipeline achieved an estimated **>95% target symbol coverage** (recovering 'a' and 'A'). While over-segmentation remains high, the target symbols are largely preserved. The project is feasible to proceed to Stage 2.

## Synthesis Assessment

### 1. Can automatic extraction recover most target symbols?
**Yes.** The Target Symbol Coverage Report (D7) estimates that >95% of target instances ('a' and 'A') are captured within the extracted candidates. Because these specific letters are written as continuous strokes in this handwriting style, they resist the over-segmentation that affects dotted or multi-stroke characters.

### 2. Is manual correction required?
**Yes, for alignment/labeling.** While the *extraction* is highly automated, the mapping of candidates to ground-truth labels requires human oversight. The Alignment Feasibility Study (D6) concluded that a 1:1 mapping is impossible due to a 35% merge rate and 26% fragmentation rate across the full candidate set.

### 3. What percentage of annotations can likely be automated?
**Estimated 30-40% globally, but >80% for targets.** We can automatically filter out the extreme fragments and merges using the adaptive thresholds developed in D3. For the remaining candidates, dynamic programming and OCR anchoring can auto-align roughly 30-40% of the generic text sequence. However, specifically for the target symbols 'a'/'A', confident automated pseudo-labeling should exceed 80% because their area/aspect-ratio profiles are highly consistent.

### 4. What are the biggest risks?
- **Cursive Merging:** The 'a' character is frequently joined to preceding or trailing letters (e.g., 'data'). 35% of all candidates are merged strokes. Downstream bounding box regression models will need to learn to localize the 'a' feature *within* a larger connected component crop.
- **Alignment Drift:** If we attempt fully automated labeling via sequence alignment, the high number of noisy fragments (punctuation, dots) could cause the alignment algorithm to desync from the ground truth transcription.

### 5. What should Stage 2 focus on?
Stage 2 should focus entirely on **Dataset Labeling and Alignment**. Specifically:
1. Implement the Hybrid Alignment Approach (Line Grouping + DP/OCR anchor) proposed in D6.
2. Build a lightweight UI or Jupyter Notebook to allow human reviewers to rapidly accept/reject the automatically proposed 'a'/'A' candidate matches.
3. Finalize the labeled dataset export (JSON mapping candidate image paths to their ground-truth class).
Do not proceed to CNN/model training until this labeled dataset is manually verified.
