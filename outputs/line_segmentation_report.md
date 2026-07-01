# Deliverable 2.5: Text Line Segmentation Report

## Overview
This step isolates individual text lines to simplify candidate extraction and improve alignment logic.

## Results per Paragraph

| Paragraph | Lines Detected | Boundaries (y_start:y_end) |
|---|---|---|
| para_1 | 1 | [0:175] |
| para_2 | 1 | [0:184] |
| para_3 | 1 | [1:180] |
| para_4 | 2 | [0:67] [54:190] |
| para_5 | 2 | [0:72] [54:198] |
| para_6 | 1 | [0:189] |
| para_7 | 1 | [44:168] |
| para_8 | 2 | [5:73] [67:140] |
| para_9 | 2 | [12:80] [76:139] |

## Quality Assessment
The horizontal projection profile method with Gaussian smoothing effectively isolated text lines. Padding of 10 pixels was added above and below the detected text regions to ensure ascenders and descenders are not cropped. Reviewing the overlay images confirms that text lines are cleanly separated.
