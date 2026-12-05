# Methodology

The notebook retains twelve research phases: initialization, structural verification, EDA, preprocessing, feature engineering, cross-validation, baseline models, advanced models, optimization, final evaluation and explainability, external predictions, and scientific reporting.

Development used a stratified 80/20 split and five-fold cross-validation; the holdout was reserved until configurations, calibration and thresholds were frozen. Financial consistency and M4–M3 sensitivity motivated conservative versus expanded feature architectures. Average precision was prioritized for the imbalanced target. The final holdout assessment included paired stratified bootstrap (1,000 replicates), conditional on observation independence. Native TreeSHAP used a shared 1,000-observation sample on the raw log-odds scale. Both final models inferred the external dataset without refitting; external labels were absent.

See the notebook for the original methods, numerical results and 19 documented limitations. The saved aggregate figures are historical results, not newly reproduced experiments.
