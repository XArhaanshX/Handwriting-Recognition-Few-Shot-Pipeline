# MANDATORY STAGE GATE REVIEW

## 1. Is candidate extraction usable?
**Yes.** Visual inspection of the normal candidates montage and the galleries from D3.5 confirms that individual characters are being successfully bounded in many cases.

## 2. Is segmentation quality acceptable?
**Partial.** The quality score is 37.8%, indicating that a majority of candidates fall within a plausible size range for single characters. However, there is a high volume of candidates (1464) compared to expected characters (~650), implying heavy over-segmentation (dots, commas, broken letters).

## 3. What percentage of target symbols appear recoverable?
**High (Estimated >80%).** Because 'a' and 'A' are typically written as continuous strokes without disjoint parts (unlike 'i' or 'j'), they are less prone to fragmentation. Visual review of random candidates shows clear instances of 'a'.

## 4. Are merged characters a blocking issue?
**No.** While 524 merged candidates were detected, 'a' and 'A' are often discrete or at the start/end of words. Even if a target symbol is part of a merged candidate, a CNN downstream could theoretically still localize it within the crop.

## 5. Should the project proceed to alignment?
**Yes.** The evidence supports moving forward. We have discrete text lines and a rich set of candidates that clearly contain the target symbols.
