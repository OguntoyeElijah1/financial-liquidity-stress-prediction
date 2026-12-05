# Reproducibility and execution status

Original environment: Google Colab, Python 3.13.18. `requirements.txt` records observed direct dependency versions, not a solved lockfile. Package availability, installation and compatibility have not been independently verified. The notebook also uses IPython runtime history and Google Colab-specific imports. CatBoost appears in the optional environment inventory but is not used in the final model workflow.

## Authorized workspace

Use a separate copy of the original workspace with the four source files listed in data_access.md. Never run the cleaned notebook over the frozen original archive. Phase 1 accepts `FINANCIAL_STRESS_PROJECT_DIR`; later recovery cells override it and mount Drive, so a local path alone is insufficient.

## Identified blockers (physical cells in the 164-cell notebook)

- Cells 40–42 and 100: hardcoded Colab/Drive paths and unconditional Drive remounts in recovery cells.
- Cells 43–45 and 102–106: restore previously persisted data and checkpoints; fresh-run assumptions require testing.
- Cells 114, 120, 132: module generation from IPython executed-input history; execution order and exact source matter. Cleanup can change generated source bytes, so original frozen hashes cannot be presumed reproducible from the cleaned copy.
- Cell 78: notebook-specific `%pip` installation.
- The six exact source modules are included, but the original datasets and recovery checkpoints are not.

## Validation performed

Notebook schema validation, static Python syntax assessment (excluding the notebook magic) and exact comparison of retained code cells and all 62 embedded PNG outputs with the latest uploaded notebook. The first 163 cells are unchanged. Two terminal administrative reporting cells were omitted and their surrounding narratives consolidated under Section 12.2; the original private workspace must retain the Phase 12.2 and 12.3 reports/checkpoints for the integration script. No privacy sanitization was performed on this version. No full fresh execution, dependency installation, model training or external inference was performed. No claim of full portability or public release approval is made.

## Before release

Review publication rights and sensitive notebook outputs. The six source modules and 21 aggregate reports have been integrated and their hashes checked against the private staging register. Resolve recovery-cell portability in a separate branch if a standalone executable release is required. Validate using an isolated authorized environment and compare metrics with the documented historical results, without overwriting original artifacts.

The companion `prepare_financial_repository.py` script (distributed separately) can verify and copy the exact six frozen source modules and 21 allowlisted aggregate CSV reports from the authorized workspace without inference or training. It was successfully executed in the authorized Colab workspace, and the resulting archive was inspected. The bundle remains private pending disclosure authorization, particularly because the final notebook retains potentially sensitive saved outputs.
