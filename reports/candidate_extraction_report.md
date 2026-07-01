# Deliverable 3: Symbol Candidate Extraction Report

## Overview
Candidate extraction was performed using Connected Components (CC) and compared with Contours. Adaptive thresholds were used to filter noise.

- Total raw components detected: 1512
- Filtered candidate count: 1464

## CC vs Contours
Visual inspection of the overlays in `outputs/extraction/` shows that Connected Components generally provides better separation of individual strokes, while Contours with RETR_EXTERNAL merges components that have overlapping bounding boxes but are not topologically connected. We proceed with **Connected Components (CC)**.
