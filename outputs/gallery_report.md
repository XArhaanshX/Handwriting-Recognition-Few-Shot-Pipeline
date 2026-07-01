# Deliverable 3.5: Candidate Gallery Report

## Overview
Galleries generated to enable rapid human inspection of extraction quality.

## Generated Artifacts
- `outputs/galleries/first_100.png`: Candidates sorted sequentially by image/line.
- `outputs/galleries/random_100.png`: Uniform random sample of 100 candidates (seed=42).
- `outputs/galleries/largest_100.png`: Top 100 candidates by bounding box area.
- `outputs/galleries/smallest_100.png`: Bottom 100 candidates by bounding box area.

## Preliminary Observations (for D4 Audit)
Visual inspection of these galleries will immediately highlight issues with over-segmentation (visible in smallest_100) and under-segmentation (visible in largest_100).
