# Results generated for the camera-ready revision

The CSV/JSON results in this directory correspond to the regenerated model run recorded in `complete_analysis_report.json`.

- 902 unique source records; 40 positives for the exploratory PCL ≥10 label.
- Primary evaluation: repeated 5×5 stratified CV; saved repeat-averaged OOF predictions.
- Bootstrap intervals: 1,000 record-level resamples.
- Rule ablation: paired 1,000-resample intervals for ROC-AUC and PR-AUC.
- Label permutation: 1,000 refitted XGBoost permutations using a separate single 3-fold stratified CV protocol; distinct from the primary repeated 5×5 CV.
- `model_comparison.csv` includes the majority-class baseline.
- Exact environment versions are recorded in `environment_versions.json` and `environment-freeze.txt`.

These are internal exploratory results, not external validation or clinical evidence.
