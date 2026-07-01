# Deliverable D3.5: Retrieval-Based Classifier

Evaluated pure HOG Distance Retrieval + Majority Vote across 5-Fold Stratified Cross Validation.

|   Top-K |   Mean_Accuracy |   Std_Accuracy |   Mean_Precision |   Mean_Recall |   Mean_F1 |
|--------:|----------------:|---------------:|-----------------:|--------------:|----------:|
|       1 |        0.861905 |      0.149981  |         0.871446 |      0.861905 |  0.842154 |
|       3 |        0.849524 |      0.114958  |         0.841481 |      0.849524 |  0.826056 |
|       5 |        0.848571 |      0.0926065 |         0.836875 |      0.848571 |  0.828071 |
|      10 |        0.833333 |      0.0968904 |         0.828546 |      0.833333 |  0.814078 |