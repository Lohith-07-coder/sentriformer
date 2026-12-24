# Validation sensitivity

The [selection rule](../configurations/selection.json) uses mean validation macro F1. SD measures variability across three head seeds. The deployed E0 reference was evaluated once. E2 subtracts tau times the natural logarithm of training priors from E1 logits. Zero adjustment exactly matched E1. No prior adjustment was applied to E0 or weighted heads. The historical trainer used inverse square-root weights and random subset sampling. Further prior correction could amplify rare-class predictions twice.

| Method | Accuracy | Macro F1 | SD | Balanced | Two P | Two R | Two F1 | MAE | QWK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0.7040 | 0.3305 | — | 0.3435 | 0.0000 | 0.0000 | 0.0000 | 0.7533 | 0.6251 |
| E1 | 0.7112 | 0.2987 | 0.0014 | 0.3204 | 0.0000 | 0.0000 | 0.0000 | 0.7894 | 0.5824 |
| E2_0.00 | 0.7112 | 0.2987 | 0.0014 | 0.3204 | 0.0000 | 0.0000 | 0.0000 | 0.7894 | 0.5824 |
| E2_0.25 | 0.7004 | 0.3206 | 0.0076 | 0.3321 | 0.0000 | 0.0000 | 0.0000 | 0.7934 | 0.5905 |
| E2_0.50 | 0.6739 | 0.3448 | 0.0072 | 0.3528 | 0.0735 | 0.0784 | 0.0749 | 0.8243 | 0.5871 |
| E2_0.55 | 0.6687 | 0.3495 | 0.0070 | 0.3581 | 0.0682 | 0.0784 | 0.0715 | 0.8259 | 0.5889 |
| E2_0.60 | 0.6647 | 0.3525 | 0.0032 | 0.3626 | 0.0548 | 0.0784 | 0.0639 | 0.8179 | 0.5967 |
| E2_0.65 | 0.6554 | 0.3543 | 0.0124 | 0.3672 | 0.0559 | 0.0980 | 0.0700 | 0.8211 | 0.5984 |
| E2_0.70 | 0.6478 | 0.3545 | 0.0136 | 0.3706 | 0.0492 | 0.0980 | 0.0642 | 0.8279 | 0.5987 |
| E2_0.75 | 0.6350 | 0.3551 | 0.0082 | 0.3746 | 0.0538 | 0.1373 | 0.0762 | 0.8408 | 0.5961 |
| E2_0.80 | 0.6201 | 0.3555 | 0.0064 | 0.3809 | 0.0558 | 0.1765 | 0.0834 | 0.8548 | 0.5924 |
| E2_0.85 | 0.6045 | 0.3477 | 0.0052 | 0.3747 | 0.0510 | 0.1961 | 0.0804 | 0.8728 | 0.5866 |
| E2_0.90 | 0.5864 | 0.3443 | 0.0051 | 0.3757 | 0.0448 | 0.1961 | 0.0725 | 0.8929 | 0.5793 |
| E2_0.95 | 0.5632 | 0.3357 | 0.0050 | 0.3696 | 0.0435 | 0.2157 | 0.0720 | 0.9210 | 0.5706 |
| E2_1.00 | 0.5403 | 0.3276 | 0.0023 | 0.3647 | 0.0403 | 0.2353 | 0.0685 | 0.9418 | 0.5651 |
| E3 | 0.6743 | 0.3513 | 0.0181 | 0.3597 | 0.0771 | 0.0784 | 0.0766 | 0.8187 | 0.5911 |
| E4 | 0.6915 | 0.3267 | 0.0067 | 0.3367 | 0.0775 | 0.0784 | 0.0751 | 0.8123 | 0.5763 |
| E5 | 0.7016 | 0.3028 | 0.0069 | 0.3187 | 0.0000 | 0.0000 | 0.0000 | 0.8175 | 0.5625 |
| E6 | 0.6619 | 0.3525 | 0.0069 | 0.3515 | 0.0883 | 0.1176 | 0.1006 | 0.7541 | 0.6249 |
| E7_0.25 | 0.7244 | 0.3021 | 0.0021 | 0.3279 | 0.0000 | 0.0000 | 0.0000 | 0.7682 | 0.5952 |
| E7_0.50 | 0.7224 | 0.3011 | 0.0027 | 0.3261 | 0.0000 | 0.0000 | 0.0000 | 0.7726 | 0.5907 |
| E7_0.75 | 0.7172 | 0.2999 | 0.0018 | 0.3236 | 0.0000 | 0.0000 | 0.0000 | 0.7830 | 0.5853 |

For accuracy, macro F1 and two-star recall jointly, all grid points except 0.90 are nondominated. At 0.85 recall matches 0.90 while accuracy and macro F1 are higher. The apparent optimum is unstable. Across 2,000 rating-stratified validation bootstrap resamples, 0.80 won 655 times and 0.75 won 412 times. Re-selecting within each bootstrap describes instability, without creating a fresh evaluation set. The [full statistics](../results/statistics.json) include paired differences, per-class dispersion and exact intervals. Selection on the same data makes the intervals exploratory.
