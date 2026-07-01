# Deliverable 6: Alignment Feasibility Study

## Overview
This document evaluates strategies for aligning extracted candidate regions to the ground truth transcription sequence, culminating in answers to the 6 mandatory questions based on evidence from Deliverables 3 and 4.

## Alignment Strategies Evaluated

### 1. Left-to-right Spatial Ordering
- **Approach:** Sort all candidates by x-coordinate globally.
- **Strengths:** Simple to implement.
- **Weaknesses:** Fails completely for multi-line text. The y-coordinate must be considered.
- **Feasibility:** Not viable as a standalone method.

### 2. Line-based Grouping
- **Approach:** Cluster candidates by y-coordinate into text lines (or use line segmentation from D2.5), then sort left-to-right by x-coordinate within each line.
- **Strengths:** Accurately reflects reading order. Line segmentation in D2.5 was highly successful.
- **Weaknesses:** Assumes a 1:1 mapping between candidates and characters, which D4 proved is false due to over/under-segmentation.
- **Feasibility:** Excellent for initial ordering, but insufficient for exact label mapping without sequence alignment logic.

### 3. Dynamic Programming Alignment (Edit Distance)
- **Approach:** Treat candidate boxes as a sequence. Align this sequence to the character sequence from transcription, allowing insertions (merges) and deletions (fragments).
- **Strengths:** Handles missing or extra candidates mathematically.
- **Weaknesses:** Requires a scoring function to guess candidate likelihood (e.g. area vs expected character size). Can lose track if over-segmentation is severe.
- **Feasibility:** Viable if combined with line-based ordering and strong heuristics for fragment/merge likelihoods.

### 4. OCR-assisted Alignment
- **Approach:** Run an off-the-shelf OCR (e.g. Tesseract) on the line images to get bounding boxes for recognizable characters, then map our CC candidates to the OCR boxes.
- **Strengths:** Bypasses the need for perfect sequence matching by anchoring to recognized text.
- **Weaknesses:** OCR often fails on handwriting, potentially introducing new errors.
- **Feasibility:** Moderate. Might help as a fallback but adds complexity.

### 5. Hybrid Approach
- **Approach:** Line Grouping (D2.5) + Spatial Ordering (x-sort) + Dynamic Programming alignment per line, with manual correction for ambiguous cases.
- **Strengths:** Balances automation with necessary human oversight. Highly robust.
- **Feasibility:** Highly viable and recommended.

---

## Mandatory Evidence-Based Assessment

### Q1: Can simple spatial ordering recover text sequence?
**Answer:** Yes, but only *within an isolated text line*. D2.5 successfully extracted discrete lines. Sorting candidates by x-coordinate within these line images accurately reconstructs the sequence of visual components. However, it cannot blindly map to the character sequence because candidates do not equal characters (as proven by candidate counts in D4).

### Q2: What percentage of candidates appear merged?
**Answer:** D4 audit identified **524** candidates out of 1464 total (approx **35.8%**) with an area greater than the plausible maximum threshold (3.0x median). This indicates a significant portion of candidates are under-segmented (cursive ligatures).

### Q3: What percentage appear fragmented?
**Answer:** D4 audit identified **387** candidates out of 1464 total (approx **26.4%**) with an area smaller than the plausible minimum threshold (0.2x median). These represent over-segmentation (dots, commas, broken strokes).

### Q4: Can candidate ordering alone support alignment?
**Answer:** No. With 1464 candidates extracted for only ~650 expected characters, a simple 1:1 ordered mapping will immediately fail. The high rates of fragmentation (26%) and merging (35%) require intelligent sequence alignment (like Dynamic Programming) that understands 1 candidate might represent 3 characters, or 3 candidates might represent 1 character.

### Q5: Will OCR assistance likely be required?
**Answer:** Highly likely as an anchor mechanism. Because the candidate count is more than double the expected character count, pure mathematical alignment (Dynamic Programming) over long lines may drift. Anchoring the alignment using occasional OCR-recognized characters (e.g., clear capital letters) would prevent cascading alignment drift.

### Q6: What percentage of labels can realistically be automated?
**Answer:** Based on the quality score from D4 (**37.8%** of candidates fall strictly in the 'normal' single-character size range), we estimate that approximately 30-40% of standard character labels could be fully automated with high confidence. However, for our specific target symbols ('a' and 'A'), which are typically continuous, the automated recovery rate will be much higher. We expect >80% for target symbols, though manual verification will be needed to confirm the automated bounding boxes.
