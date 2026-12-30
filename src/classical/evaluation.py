"""Binary evaluation: scores of CLAUDE.md (accuracy, macro-F1, per-class F1, ROC-AUC, confusion counts) and a bootstrap CI."""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from .data import SEED


def score_binary(model, y_true, y_pred, y_score, dataset="liar", split="validation", seed=SEED):
    """One row of the metrics table. Labels: 1 = fake, 0 = real; `y_score` = probability of class 1."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    f1_real, f1_fake = f1_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    return {
        "dataset": dataset, "split": split, "model": model, "seed": seed,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0),
        "f1_real": f1_real, "f1_fake": f1_fake,
        "roc_auc": roc_auc_score(y_true, y_score),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def majority_baseline(y_train, y_true, dataset="liar", split="validation"):
    """The trivial baseline: always predict the most frequent training class."""
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_train), 1)), y_train)
    X = np.zeros((len(y_true), 1))
    return score_binary("majority", y_true, dummy.predict(X), dummy.predict_proba(X)[:, 1], dataset, split)


def bootstrap_scores(y_true, y_pred, n_boot=1000, seed=SEED):
    """Macro-F1 of `n_boot` resamples (with replacement) of the evaluated statements.

    The same seed gives the same resamples for every model, so the results of different models are comparable.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    idx = np.random.default_rng(seed).integers(0, len(y_true), size=(n_boot, len(y_true)))
    t, p = y_true[idx], y_pred[idx]
    f1 = []
    for cls in (0, 1):
        tp = ((t == cls) & (p == cls)).sum(axis=1)
        fp = ((t != cls) & (p == cls)).sum(axis=1)
        fn = ((t == cls) & (p != cls)).sum(axis=1)
        denom = 2 * tp + fp + fn
        f1.append(np.divide(2 * tp, denom, out=np.zeros(n_boot), where=denom > 0))
    return (f1[0] + f1[1]) / 2


def bootstrap_macro_f1(y_true, y_pred, n_boot=1000, seed=SEED, level=0.95):
    """Percentile confidence interval (low, high) of the macro-F1."""
    scores = bootstrap_scores(y_true, y_pred, n_boot, seed)
    tail = (1 - level) / 2
    return float(np.quantile(scores, tail)), float(np.quantile(scores, 1 - tail))
