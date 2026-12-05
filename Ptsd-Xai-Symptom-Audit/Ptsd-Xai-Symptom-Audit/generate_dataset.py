"""Synthetic dataset generation is intentionally disabled for final evaluation.

The manuscript's predictive evaluation must use the 902 unique source records only.
This file is retained as a guard so an old script cannot silently overwrite the
source-only dataset or recreate the withdrawn 2,203-row analytical file.
"""
raise SystemExit(
    'Dataset augmentation is disabled for final evaluation. Use dataset/PTSD_original.xlsx '
    'and run: python run_reproducible_analysis.py. Synthetic rows are permitted only in the '
    'separate augmentation sensitivity experiment implemented in that script.'
)
