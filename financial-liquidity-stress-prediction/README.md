# Financial Liquidity Stress Prediction Using Machine Learning

An end-to-end Data Science and Analytics (DSA) research project investigating predictive financial stress using mobile money transaction behaviour and account balance dynamics.

![Protected holdout scorecard](figures/final_model_scorecard.png)

## Research overview

The study uses 40,000 labeled observations (15% stress prevalence), 182 original predictors, and 30,000 unlabeled external observations. A stratified 32,000/8,000 development/holdout split and five-fold development cross-validation support controlled comparison. The workflow includes financial data quality, 188 engineered representations, 60 experiments, 300 cross-validation fold evaluations, robustness analysis, calibration, threshold selection, explainability and external inference.

## Results (protected holdout, n = 8,000)

| Metric | Conservative XGBoost (primary) | Expanded LightGBM (benchmark) |
|---|---:|---:|
| Average precision | 0.619348 | 0.662242 |
| ROC-AUC | 0.878308 | 0.898663 |
| Precision | 0.395636 | 0.435419 |
| Recall | 0.800833 | 0.817500 |
| F2 | 0.664684 | 0.695449 |
| Brier score | 0.085417 | 0.078383 |

The primary model prioritizes conservative financial representations, not the highest score. Expanded LightGBM has higher observed predictive performance but retains questionable monetary measurements. Algorithm and feature architecture differ, so this is not an algorithm-only comparison.

![Holdout discrimination](figures/holdout_discrimination.png)

## Findings and limitations

- 590,185 financial consistency rule violations were documented; structural completeness does not establish measurement validity.
- Balance-window percentage change leads source-feature SHAP importance in both architectures. Engineered representations account for 88.41% and 73.76% of summed source-feature importance, not explained accuracy or causal effects.
- External inference produced 60,000 model predictions for 30,000 observations. XGBoost flagged 9,236 and LightGBM 8,758; agreement was 90.62%. External labels are unavailable.
- Holdout-to-external prediction PSI was 0.001514 and 0.001172. This is descriptive output stability, not external accuracy or absence of concept drift.
- Source-level leakage safety, chronological and customer independence, financial fairness and prospective validity remain unverified. Not approved for operational use.

![External model agreement](figures/external_model_agreement.png)

## Repository contents

- [Research notebook](notebooks/Financial_Stress_Prediction.ipynb): all 12 phases, ending at Section 12.2 (conclusions, financial implications and recommendations). All 62 embedded PNGs are intact; two closing administrative reporting cells are retained only in the private archive.
- [Methodology](docs/methodology.md), [model card](docs/model_card.md), [data access](docs/data_access.md), [reproducibility](docs/reproducibility.md).
- `figures/`: selected aggregate saved research visualizations.
- [`src/`](src/README.md): six original, hash-verified Python modules.
- [`reports/`](reports/README.md): 21 original, hash-verified aggregate CSV reports.

## Reproduction status

This is a **research documentation candidate**, not a verified standalone executable release. The original notebook contains Colab recovery procedures, runtime-history module exports and checkpoint dependencies. The six original modules are bundled; the source datasets, fitted models and recovery checkpoints are not. See the reproducibility guide before running. Do not execute in the original verified research workspace: use a separate authorized copy.

## Responsible use

No standalone raw datasets, fitted models or individual prediction files are bundled. However, the final notebook retains saved outputs, including local SHAP explanations and potentially sensitive observation-level financial information. Keep this bundle private. Verify disclosure rights and review all notebook content before any public release; if public disclosure is not permitted, retain the full notebook privately and publish only separately authorized aggregate materials. No open-source license is asserted here because licensing authorization has not been established.
