"""The 3 representations x 3 classifiers of A3, their tuning grids, and the calibrated SVM.

Every vectorizer lives inside the Pipeline, so cross-validation fits it on the training folds only.
Word features use Andy's reference settings (token_pattern, min_df=2); character n-grams ignore token_pattern.
"""
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data import SEED

TOKEN_PATTERN = r"\w+|[^\w\s]"      # Andy's reference pattern: words + punctuation marks
MIN_DF = 2

REPRESENTATIONS = ("bow", "tfidf", "tfidf_char")
CLASSIFIERS = ("logreg", "svm", "nb")

# grids on the vectorizer / on the classifier (names follow the Pipeline steps "vec" and "clf")
VECTORIZER_GRIDS = {
    "bow": {"vec__ngram_range": [(1, 1), (1, 2)], "vec__binary": [False, True]},
    "tfidf": {"vec__ngram_range": [(1, 1), (1, 2)], "vec__sublinear_tf": [False, True]},
    "tfidf_char": {"vec__ngram_range": [(2, 4), (2, 5)], "vec__sublinear_tf": [False, True]},
}
CLASSIFIER_GRIDS = {
    "logreg": {"clf__C": [0.03, 0.1, 0.3, 1, 3, 10, 30], "clf__class_weight": [None, "balanced"]},
    "svm": {"clf__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1], "clf__class_weight": [None, "balanced"]},
    "nb": {"clf__alpha": [0.03, 0.1, 0.3, 1, 3]},
}


def model_name(rep, clf):
    """Name used in file names and in the `model` column, e.g. `tfidf_char_svm`."""
    return f"{rep}_{clf}"


def make_vectorizer(rep):
    if rep == "bow":
        return CountVectorizer(token_pattern=TOKEN_PATTERN, min_df=MIN_DF)
    if rep == "tfidf":
        return TfidfVectorizer(token_pattern=TOKEN_PATTERN, min_df=MIN_DF)
    if rep == "tfidf_char":
        return TfidfVectorizer(analyzer="char_wb", min_df=MIN_DF)
    raise ValueError(f"representation must be one of {REPRESENTATIONS}, got {rep!r}")


def make_classifier(clf):
    if clf == "logreg":
        return LogisticRegression(max_iter=1000, random_state=SEED)
    if clf == "svm":
        return LinearSVC(max_iter=10000, random_state=SEED)       # max_iter: default 1000 does not converge on raw counts
    if clf == "nb":
        return MultinomialNB()
    raise ValueError(f"classifier must be one of {CLASSIFIERS}, got {clf!r}")


def make_pipeline(rep, clf, memory=None):
    """`memory` (a joblib.Memory or a folder) caches the fitted vectorizers during a grid search."""
    return Pipeline([("vec", make_vectorizer(rep)), ("clf", make_classifier(clf))], memory=memory)


def param_grid(rep, clf, extend=None):
    """Grid of a system. `extend` replaces the values of some hyperparameters (grid-edge rule of CLAUDE.md)."""
    grid = {**VECTORIZER_GRIDS[rep], **CLASSIFIER_GRIDS[clf]}
    grid.update(extend or {})
    return grid


def calibrated_svm(tuned_pipeline):
    """Probabilities for a LinearSVC pipeline: CalibratedClassifierCV(sigmoid) around an unfitted copy of it.

    The vectorizer is inside the calibrated estimator, so it is refitted on the training part of each calibration fold.
    The result exposes predict_proba on a plain list of strings, like every model of the team.
    """
    return CalibratedClassifierCV(estimator=clone(tuned_pipeline), method="sigmoid",
                                  cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED))
