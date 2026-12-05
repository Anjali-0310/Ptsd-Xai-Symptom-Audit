# Auditing Explainable Machine Learning under Severe Class Imbalance — Reproducibility Package

This repository contains the source-only analysis code, saved predictions, updated figures, and exact software environment for the camera-ready manuscript.

## Study scope

- Source workbook: public Kaggle PTSD questionnaire dataset (see source URL below).
- Original workbook: 903 rows; one exact duplicate removed; 902 unique records retained.
- Primary outcome: `pcl_total >= 10` (40 positives; prevalence 4.43%). This is an exploratory, data-derived symptom-elevation label, **not a PTSD diagnosis or validated clinical cutoff**.
- No SMOTE or synthetic records are used in the primary model training or evaluation.
- Eight learned predictors are used. Psychiatric history is excluded from learned predictors and appears only in the authored rule layer.
- There is no external validation. The held-out partition contains only eight positives.

## Reproducing the model analysis

1. Use Python **3.13.5**.
2. Install the exact direct dependencies:
   ```bash
   python -m pip install -r requirements-lock.txt
   ```
3. Obtain the source workbook from Kaggle:
   https://www.kaggle.com/datasets/hyacehila/a-ptsd-survey-dataset-based-on-the-questionnaire
4. Place the downloaded workbook at `dataset/PTSD_original.xlsx`.
5. Run the complete pipeline:
   ```bash
   python run_reproducible_analysis.py
   ```
   To rerun only the 1,000-permutation analysis from the saved normalized source table:
   ```bash
   python run_1000_permutation_3fold.py
   ```

The script uses a fixed seed (42), repeated 5×5 stratified cross-validation, an internal 80:20 hold-out, 1,000 bootstrap resamples, and 1,000 label permutations using a separate single 3-fold stratified CV protocol; XGBoost is refitted for every permutation. It records package versions and run metadata. The exact environment is also captured in `environment_versions.json` and `environment-freeze.txt`.

## Reviewer-requested statistical updates

- **Bootstrap:** 1,000 record-level resamples for model metric intervals. Paired rule ablation intervals are calculated for both ROC-AUC and PR-AUC using identical resampled record indices for the raw and adjusted scores.
- **Permutation:** 1,000 permutations under a separate single 3-fold stratified cross-validation protocol. XGBoost is refitted for each permuted label vector using the same model configuration and fold design. This test is distinct from the primary repeated 5×5 CV and does not establish external generalization. The plus-one p-value is reported.
- **Majority baseline:** always predicts the negative class. Accuracy is `1 - prevalence`, PR-AUC (average precision) equals prevalence, and recall is zero. Its ROC-AUC is 0.5 for a constant score.

## Important interpretation limits

- PCL ≥10 was selected after inspecting the score distribution; this creates researcher degrees of freedom.
- The PCL version, scoring provenance, questionnaire codebook, sampling frame, consent, and ethics arrangements could not be verified from the workbook.
- The source binary codes are recoded to 0/1 for computation only; their semantic Yes/No mapping is unverified.
- The rule bounds and multipliers are authored assumptions, not clinically validated rules.
- Bootstrap intervals use saved out-of-fold predictions and do not capture model-retraining variability.
- The permutation test is a separate single 3-fold stratified CV analysis; it is not external validation and does not establish generalization.
- The score must not be used for diagnosis, triage, treatment recommendation, or individual assessment.

## Key files

- `run_reproducible_analysis.py` — complete source-only analysis pipeline.
- `results/repeat_averaged_oof_predictions.csv` — saved out-of-fold predictions for all five models.
- `results/heldout_predictions.csv` — saved predictions for the internal held-out partition.
- `results/rule_adjusted_oof_scores.csv` — raw and rule-adjusted XGBoost scores.
- `results/model_comparison.csv` — updated model metrics and majority-class baseline.
- `results/model_bootstrap_1000.csv` — replicate-level bootstrap metrics for all five models.
- `results/paired_model_comparisons_1000.csv` — paired bootstrap differences between comparison models and XGBoost.
- `results/rule_ablation.csv` — point estimates and paired 1,000-bootstrap intervals.
- `results/rule_ablation_paired_bootstrap.csv` — paired bootstrap replicate-level differences.
- `results/label_permutation_auc.csv` and `results/label_permutation_test.json` — 1,000-permutation null distribution and summary.
- `results/complete_analysis_report.json` — consolidated metrics and limitations.
- `experimental_protocol.json` — machine-readable analysis protocol.
- `requirements-lock.txt` and `environment-freeze.txt` — exact software versions.

## Data redistribution

The raw workbook is not included in this public-ready repository package. Download it from the cited Kaggle source and check its current license/redistribution terms before sharing it. The saved predictions and aggregate results are included.

## Citation and contact

Please cite the camera-ready manuscript when reusing the code or results. Replace the author/contact placeholders in the manuscript before public release.
