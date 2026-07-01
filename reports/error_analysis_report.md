# Deliverable D2.7: Error Analysis

Analysis of false positives (candidates proposed with >0.5 confidence but rejected).

## Failure Modes Frequency
| error_type              |   count |
|:------------------------|--------:|
| Merged Letters          |       9 |
| Similar Shape Character |       5 |

## False Positive Examples
|   candidate_id | proposed_label   |   confidence | error_type              |
|---------------:|:-----------------|-------------:|:------------------------|
|            856 | lowercase_a      |     0.640876 | Merged Letters          |
|           1046 | uppercase_A      |     0.638412 | Similar Shape Character |
|            106 | uppercase_A      |     0.638179 | Merged Letters          |
|            851 | lowercase_a      |     0.638171 | Merged Letters          |
|           1221 | uppercase_A      |     0.637623 | Merged Letters          |
|           1432 | uppercase_A      |     0.634564 | Merged Letters          |
|            424 | lowercase_a      |     0.594065 | Similar Shape Character |
|             80 | lowercase_a      |     0.54657  | Merged Letters          |
|            157 | lowercase_a      |     0.545012 | Similar Shape Character |
|             97 | uppercase_A      |     0.521532 | Merged Letters          |
|            983 | uppercase_A      |     0.515794 | Similar Shape Character |
|           1028 | uppercase_A      |     0.51362  | Similar Shape Character |
|             18 | lowercase_a      |     0.51068  | Merged Letters          |
|           1229 | uppercase_A      |     0.510286 | Merged Letters          |