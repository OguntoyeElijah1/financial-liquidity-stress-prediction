# Model card — research only

| Attribute | Primary | Secondary |
|---|---|---|
| Experiment | ROB_C_R1 | ROB_D_R1 |
| Architecture | Conservative XGBoost | Expanded LightGBM |
| Unmasked predictors | 172 | 361 |
| Calibration | CAL01 identity | CAL03 isotonic |
| Frozen threshold | 0.13477157056331635 | 0.15482233502538073 |
| Holdout stress detected | 961/1200 | 981/1200 |
| Holdout false positives | 1468 | 1272 |

Intended use: academic exploration of the supplied dataset. Not intended for lending, eligibility decisions, punitive interventions or automated customer classification. Thresholds optimize development F2, not economic cost. Model outputs are not causal explanations. External labels, measurement validity, target timing, customer independence, fairness and prospective evaluation remain unresolved. LightGBM produced 163 external endpoint probabilities of 1.0; these do not imply certainty. Model binaries are withheld pending authorization and disclosure review.
