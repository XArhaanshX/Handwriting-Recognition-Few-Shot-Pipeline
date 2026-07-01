# Handwriting Recognition Few-Shot

A research framework for deterministically identifying specific handwritten symbols (such as lowercase 'a' and uppercase 'A') in scanned paragraphs using a few-shot retrieval and classical Computer Vision approach.

> **Note:** This project is a continuation of the **Symbol Segmentation** project. We are testing whether the innovative solutions and deterministic pipelines developed for circuit symbol extraction would work here as well in a completely different domain (handwriting).

## Project Overview

This repository contains the complete research codebase, analysis reports, and artifact generation pipeline for the Handwriting Recognition Few-Shot project. The system is designed to localize symbols using only a tiny handful of seed examples (few-shot), avoiding the need for massive annotated datasets or deep learning foundation models.

**Status: Experimental / Research Complete.** The pipeline successfully localizes handwritten symbols by leveraging robust feature descriptors (HOG/Hu Moments), adaptive retrieval, and cross-validated classical classifiers (kNN, SVM).

## Motivation & Research Objectives

Standard OCR and handwriting recognition systems require thousands of labeled examples. 
- **The Data Constraint**: How do we discover symbols with $\le 20$ examples?
- **The Variability Problem**: Handwriting varies wildly in stroke width, orientation, and connectedness.

**Objective**: Develop a deterministic, CPU-only, explainable computer vision pipeline that can achieve high recall and precision on handwritten paragraphs using minimal seed templates.

## Repository Structure

The repository is structured as a modular research framework, identical to the Symbol Segmentor standard:

*   **`src/`**: The core production pipeline and classical classifiers.
    *   `preprocessing/`: Binarization and structural clean-up.
    *   `candidate_generation/`: Line segmentation and contour-based extraction.
    *   `scoring/`: Feature extraction (HOG, Hu) and consensus scoring.
    *   `template_matching/`: Retrieval classifiers and pure template baselines.
    *   `verification/`: kNN and SVM classification backends.
    *   `benchmarking/`: Learning curves, failure analysis, and cross-validation engines.
    *   `visualization/`: UI and bounding-box overlay generators.
    *   `pipeline/`: Orchestration and dataset construction scripts.
*   **`data/`**: Datasets (raw paragraph scans) and verified metadata.
*   **`exploration/`**: Isolated research code and historical scripts.
*   **`reports/`**: Topic-based analysis reports synthesizing findings.
*   **`outputs/`**: Generated visual diagnostics (overlays, galleries) and tabular metrics.
*   **`docs/`**: Master documentation and walkthroughs.
*   **`config/`**: Future configuration files.

## Pipeline Architecture

The pipeline consists of the following core stages:

1.  **Candidate Extraction**: Adaptive thresholding and connected-components to segment individual handwritten shapes.
2.  **Retrieval-Assisted Dataset Construction**: Using a tiny seed set, the system expands the dataset through HOG-distance retrieval, multi-factor consensus scoring, and a rapid human-in-the-loop batch review UI.
3.  **Classical Benchmarking**: Cross-validating HOG+SVM vs. Retrieval to determine the optimal low-data recognition strategy.
4.  **Paragraph Reconstruction**: Mapping classifier predictions back to the original `x, y` coordinates to draw bounding boxes on the full documents.

## Findings & Recommendations

The benchmark proved that a **Hybrid Retrieval + Classifier Architecture** is optimal:
1. **Cold Start (0-10 samples):** Pure Retrieval works perfectly for discovery and initial labeling without retraining.
2. **Production Inference (>20 samples):** A Linear SVM trained on HOG features significantly outpaces Retrieval in inference speed and handles intra-class variation beautifully.

Deep learning was proven to be unnecessary for accurate, document-level bounding box reconstruction in this context.

## Installation & Dependencies

The project relies on:
- `opencv-python`
- `numpy`
- `scikit-learn`
- `pandas`
- `Pillow`
- `streamlit` (for the Batch Review UI)

## Citation & Credits

Research conducted to validate the cross-domain applicability of deterministic computer vision pipelines for symbol extraction.
