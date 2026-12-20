# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] — 2026-12-20

### Added
- Installable `neurocardilex` package (`src/` layout) with a `train` / `predict` CLI.
- Modular pipeline: data cleaning, dependency-free SMOTE, seven-model benchmark,
  evaluation (Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, MCC) and
  three-layer feature-importance analysis.
- Model persistence (`CardioRiskModel` bundle with scaler + feature schema) and risk banding.
- Test suite (pytest), linting (ruff) and GitHub Actions CI on Linux/Windows/macOS.
- Documentation: methodology, architecture and results; citation metadata.

### Changed
- Refactored the original single-file `cardio_analysis.py` research script into the package.
- Removed the hard-coded Windows dataset path; figures are generated headlessly.

## [0.1.0] — 2026-04-02
- Initial research script and figures used for the IEEE NMIC-2026 paper.
