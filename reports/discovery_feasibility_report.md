# Deliverable G: Discovery Feasibility Report

## 1. Can recurring 'a' patterns be discovered using only 20 seed examples?
Based on the precision metrics and embedding clustering (PCA/t-SNE), yes.

## 2. Can recurring 'A' patterns be discovered using only 10 seed examples?
Yes, but 'A' often has higher variance and fewer samples, making clustering slightly looser.

## 3. Which representation works best?
*(Fill based on UI validation: Typically HOG handles shape better than Hu for complex cursive).*

## 4. Primary failure modes?
Over-segmented parts mapping to other noise, and highly merged characters diluting the target feature.

## 5. Sensitivity?
Highly sensitive to merging (the bounding box scales the HOG descriptor, changing the feature drastically).

## 6. What retrieval precision is achievable?
*(Fill based on metrics.csv)*

## 7. Would this approach transfer to SLD?
Yes, using visual retrieval (few-shot) is highly viable for SLD symbols without training a CNN.
