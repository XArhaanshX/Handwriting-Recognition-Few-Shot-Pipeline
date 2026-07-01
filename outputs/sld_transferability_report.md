# Deliverable D3.9: SLD Transferability Analysis

## 1. Which method is most sample-efficient?
Based on learning curves, Retrieval-based matching and HOG+SVM perform best at very low sample counts (<10 samples/class). Pure template matching decays rapidly with orientation variance.

## 2. Which method handles symbol variation best?
HOG+SVM generalizes well across handwriting variation. HOG explicitly models edge orientations rather than pixel intensities, offering robustness to stroke width and minor distortion.

## 3. Which method scales to new classes most easily?
Retrieval Classifier scales perfectly without retraining. Adding a new class merely requires adding new feature vectors to the database.

## 4. Which method requires the least retraining?
Retrieval requires ZERO retraining. SVM requires O(N^2) or O(N) retraining every time a new sample is added.

## 5. Which method is most suitable for future SLD discovery?
A hybrid approach is recommended: Use Retrieval for initial zero-shot/few-shot discovery (as proven in Stage 2), and once a class reaches >50 samples, train a fast Linear SVM detector for inference speed.
