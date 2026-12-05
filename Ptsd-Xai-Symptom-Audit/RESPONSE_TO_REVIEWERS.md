# Response to Reviewer Comments

Manuscript: **Auditing Explainable Machine Learning under Severe Class Imbalance: Metric Disagreement and Rule-Layer Ablation in an Exploratory PTSD-Related Task**

Conference: ICISET-2026

## Reviewer 1 — Single-column template and author block

**Response:** The revised manuscript has been laid out as a single-column, US Letter document using Times New Roman, with the AIP template page margins (top/left/right 1.00 in; bottom 1.18 in), single line spacing, sequential figure/table numbering, and a title/author/affiliation/email block. The author fields remain explicit placeholders because the final author list, affiliations, and corresponding email were not supplied. The manuscript is 9 pages and contains 17 references.

**Before submission:** Replace the author, affiliation, and email placeholders.

## Reviewer 2 — Increase bootstrap and permutation resamples

**Response:** The bootstrap analysis now uses 1,000 record-level resamples (seed 42). The separate label-permutation analysis now uses 1,000 permutations, refitting XGBoost for each permutation under the same single 3-fold stratified cross-validation protocol. The observed 3-fold AUC is 0.834; the null mean is 0.497; the 95th percentile is 0.591; and the plus-one p-value is 0.001 (1/1001, the smallest resolvable value with 1,000 permutations). The revised manuscript explicitly states that this is a separate exploratory protocol, not external validation.

## Reviewer 3 — Paired PR-AUC intervals for rule-layer ablation

**Response:** Paired bootstrap intervals are now computed for both ROC-AUC and PR-AUC using identical resampled record indices for the baseline and each adjusted score.

| Rule variant | Δ ROC-AUC (95% paired CI) | Δ PR-AUC (95% paired CI) |
|---|---:|---:|
| Full rules | −0.0121 (−0.0364, 0.0104) | −0.0325 (−0.1073, 0.0284) |
| Bounds only | −0.0087 (−0.0195, 0.0018) | −0.0665 (−0.1600, −0.0032) |
| Multiplier only | −0.0045 (−0.0257, 0.0177) | +0.0160 (−0.0101, 0.0506) |

The revised manuscript reports both paired intervals and avoids claiming that the full rule layer improves performance.

## Reviewer 4 — Public code, saved predictions, and frozen environment

**Response:** A public-ready reproducibility package has been prepared. It contains the complete analysis code, saved repeat-averaged out-of-fold predictions, held-out predictions, rule-adjusted scores, figures, machine-readable protocol, exact direct dependency pins, and a full `pip freeze` environment capture. The recorded environment is Python 3.13.5 with the exact package versions listed in `environment_versions.json` and `requirements-lock.txt`.

**Before submission:** Upload the prepared repository package to a public repository and replace `[PUBLIC REPOSITORY URL]` in the manuscript with the actual URL. The raw Kaggle workbook is not included in the public-ready repository copy; the README gives its source and explains where to place it.

## Reviewer 5 — Majority-class baseline in Table 1

**Response:** Table 1 now includes the majority-class baseline. With 40/902 positives (prevalence 0.0443), the baseline has accuracy 0.956, ROC-AUC 0.500 for a constant score, PR-AUC 0.044 (equal to prevalence), Brier score 0.044, and recall 0.000. Accuracy is now reported for all models so the high-accuracy/zero-recall baseline is directly visible.

## Additional scientific safeguards retained

- The primary target remains PCL total ≥10, explicitly described as an exploratory data-derived symptom-elevation label, not a PTSD diagnosis or validated clinical cutoff.
- No synthetic rows are used in primary model training or evaluation.
- The 80:20 held-out split is described as an internal hold-out, not external validation.
- Bootstrap intervals are described as conditional on saved out-of-fold predictions and not capturing retraining variability.
- The rule bounds and multipliers remain authored assumptions, not clinical guidance.
- No fairness or clinical-use claim is made.
