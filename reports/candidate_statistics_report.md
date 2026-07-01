# Deliverable 3: Candidate Statistics & Adaptive Thresholds

## Area Statistics
- Q1: 1.0, Q3: 122.2, IQR: 121.2
- IQR Bounds: [0.0, 304.1]
- Percentiles (1, 5, 95, 99): 1.0, 1.0, 586.9, 1019.6

## Width Statistics
- Q1: 1.0, Q3: 20.0, IQR: 19.0
- Percentiles (1, 5, 95, 99): 1.0, 1.0, 65.0, 109.9

## Height Statistics
- Q1: 1.0, Q3: 20.0, IQR: 19.0
- Percentiles (1, 5, 95, 99): 1.0, 1.0, 41.0, 55.9

## Aspect Ratio Statistics
- Q1: 1.00, Q3: 3.00, IQR: 2.00
- Percentiles (1, 5, 95, 99): 0.25, 0.47, 16.00, 32.89

## Chosen Filtering Thresholds
Due to the skewed nature of handwriting connected components, using IQR often cuts off too many large valid characters or merges. We use percentiles instead.
- **Area:** [1.0, 1019.6] (p5 to p99)
- **Aspect Ratio:** [0.25, 32.89] (p1 to p99)
