# Active exploratory evaluation · 24 December 2026

The 150-record amendment was activated before any main submissions. Use Project 6 only. Project 2 remains the original frozen 500-record frame. Never add the two project counts. The original 500-record scoring and release gates remain separately locked. Complete the pilot before Project 6. Use the separate reduced repeat command after 150 decisions. The 100 delayed repeat decisions measure within-person consistency only.

## Precision for overall agreement

These are planning estimates for a proportion near 50%, using 1.96 standard errors, without a finite-population correction. They do not estimate macro-F1 precision. Equal-weight margins are 98 / sqrt(n) percentage points. The second estimate substitutes Kish effective size (sum of weights squared divided by the sum of squared weights). It approximates unequal weighting and ignores possible gains from stratification and systematic rater bias.

| Main n | CFPB / TWCS / support | Equal weight ± pp | Effective n | Weighted ± pp |
|---|---|---:|---:|---:|
| 100 | 63 / 27 / 10 | 9.80 | 70.9 | 11.64 |
| 125 | 80 / 35 / 10 | 8.77 | 91.5 | 10.24 |
| 150 | 96 / 44 / 10 | 8.00 | 110.8 | 9.31 |
| 500 | 323 / 157 / 20 | 4.38 | — | — |

Use 150 only for exploratory overall estimates if roughly ±10 points is tolerable. This saves 350 main judgments. Retain 500 for the existing confirmatory comparison. A single rater cannot establish inter-rater agreement.

## Sampling and analysis

Queue A uses the frozen 500, stratified by source, length and writing style across all 20 strata. Allocate two per stratum then add one to the largest proportional shortfall until target size. Sample without replacement with Python seed 486 in sorted stratum and ID order. Multiply existing frame weights by main stratum size divided by selected count. Only IDs and masked text reach the blind queue. The three design files are alternatives. Do not combine them.

True sentiment is unknown before annotation. Include all polarity options and mixed styles. Report realized per-class and source counts, ambiguous and unusable rates, coverage and weighted agreement with stratified bootstrap intervals. If a polarity has fewer than 20 usable judgments, suppress strong class-specific claims and consider a documented extension using only the 350 remaining unique records. Even 20 gives roughly ±22 points at worst. Never fill gaps using predicted labels or selectively add disagreements. Keep pilot, development and repeats outside the main denominator. Repeat 100 after 7–14 days for within-rater consistency.

Queue B contains uncertain training examples in descending priority. Queue C is a seeded simple random audit of 10 silver candidates without replacement. Review them separately. A small audit can expose errors but cannot certify model accuracy. Neither queue enters evaluation. No automatic training release.
