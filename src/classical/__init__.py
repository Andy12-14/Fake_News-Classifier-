"""Shared helpers for the classical models (A3), the metadata comparison, B1 (LIME) and the ELI5 notebooks."""
from .data import DATASETS, LABEL_COLUMN, ROOT, SEED, SPLITS, TEXT_COLUMN, load_split
from .evaluation import bootstrap_macro_f1, bootstrap_scores, majority_baseline, score_binary
from .models import (CLASSIFIERS, REPRESENTATIONS, calibrated_svm, make_pipeline, model_name, param_grid)
from .outputs import (save_metrics, save_model, save_params, save_predictions, verify_saved)
from .tuning import cv_table, edge_report, tune

__all__ = [
    "DATASETS", "LABEL_COLUMN", "ROOT", "SEED", "SPLITS", "TEXT_COLUMN", "load_split",
    "bootstrap_macro_f1", "bootstrap_scores", "majority_baseline", "score_binary",
    "CLASSIFIERS", "REPRESENTATIONS", "calibrated_svm", "make_pipeline", "model_name", "param_grid",
    "save_metrics", "save_model", "save_params", "save_predictions", "verify_saved",
    "cv_table", "edge_report", "tune",
]
