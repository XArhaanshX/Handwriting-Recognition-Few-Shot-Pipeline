# Deliverable D3.7: Failure Mode Analysis

Analyzed misclassifications from HOG+kNN (k=5) across all CV folds.

## Error Categories
| error_category              |   count |
|:----------------------------|--------:|
| Class Confusion / Ambiguous |       5 |
| Merged Symbols              |       5 |
| Noise/Punctuation           |       1 |

## Confusion Matrix
| true_class   |   lowercase_a |   uppercase_A |
|:-------------|--------------:|--------------:|
| lowercase_a  |             0 |             1 |
| negative     |             1 |             2 |
| uppercase_A  |             7 |             0 |

## Top Failure Examples
|   candidate_id | true_class   | predicted_class   | fold   | error_category              |   aspect_ratio |   area |
|---------------:|:-------------|:------------------|:-------|:----------------------------|---------------:|-------:|
|            202 | uppercase_A  | lowercase_a       | fold_1 | Class Confusion / Ambiguous |       0.75     |    282 |
|            289 | uppercase_A  | lowercase_a       | fold_1 | Merged Symbols              |       2.33333  |    453 |
|           1147 | uppercase_A  | lowercase_a       | fold_1 | Class Confusion / Ambiguous |       1.39535  |    610 |
|           1321 | lowercase_a  | uppercase_A       | fold_2 | Class Confusion / Ambiguous |       0.952381 |    488 |
|            278 | uppercase_A  | lowercase_a       | fold_3 | Merged Symbols              |       2.24324  |    787 |
|            301 | negative     | lowercase_a       | fold_3 | Merged Symbols              |       1.76471  |    164 |
|             86 | negative     | uppercase_A       | fold_4 | Merged Symbols              |       2.2069   |    439 |
|            689 | negative     | uppercase_A       | fold_4 | Noise/Punctuation           |       1.5      |     35 |
|            982 | uppercase_A  | lowercase_a       | fold_4 | Merged Symbols              |       1.80769  |    352 |
|           1271 | uppercase_A  | lowercase_a       | fold_4 | Class Confusion / Ambiguous |       1.07692  |    599 |
|            390 | uppercase_A  | lowercase_a       | fold_5 | Class Confusion / Ambiguous |       0.974359 |    284 |