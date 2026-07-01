# Deliverable 2: Preprocessing Pipeline Report
## Overview
This report details the preprocessing steps applied to the 9 handwritten paragraph images.
### Pipeline Stages:
1. **Grayscale Conversion**
2. **Denoising:** Gaussian Blur (3x3)
3. **Thresholding Evaluation:** Otsu, Adaptive Gaussian, Adaptive Mean
4. **Line Removal:** Horizontal morphological operation to suppress ruled lines
5. **Cleanup:** Morphological closing to rejoin broken character strokes

### Chosen Method
**Adaptive Gaussian Thresholding** was chosen as the baseline for the cleaned image because it handles uneven lighting across the handwritten pages better than global Otsu. Line removal is crucial to avoid false candidate regions.

### Review of Outputs
Line removal successfully removed ruled background lines, allowing text components to stand alone. Some degradation in characters that overlap with lines is expected and addressed via morphological closing.
