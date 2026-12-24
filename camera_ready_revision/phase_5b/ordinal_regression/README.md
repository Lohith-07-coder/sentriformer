# Ordered satisfaction heads

[Implementation](../csat_experiments/run.py) · [Tests](../tests/check.py) · [Confusion matrices](../figures/confusion.pdf)

The encoded score y ranges from 0 to 4. Its four binary targets are indicators of y exceeding k for k from 0 to 3. A shared linear score minus increasing cut points gives monotonically decreasing exceedance probabilities. After the first free cut point, each increment uses softplus. E6 predicts one plus the count of positive logits in the original star scale. The loss averages binary cross-entropy over thresholds and examples.

For E7 the CE and ordinal branches optimize alpha times mean CE plus (1 − alpha) times mean threshold loss. Differences between successive survival probabilities, with boundary values one and zero, yield five probabilities. Decoding takes the largest component of the same alpha blend with softmax. Tests check class order, endpoints, gradient flow, finite losses and threshold monotonicity.

**Interpretation.** Both heads receive frozen features and have disjoint parameters. The blend changes decoding and scales branch gradients. It cannot improve the encoder or force shared feature learning. The .25 blend reached 72.44% accuracy but all three blends missed every two-star case. Standalone ordinal threshold decoding reached two-star F1 .1006 and MAE .7541. An argmax over rating masses and a median-like threshold decoder answer different questions. A future shared-trunk ablation would be needed to isolate representation effects.
