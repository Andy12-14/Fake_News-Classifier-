"""Hyperparameter search of CLAUDE.md: GridSearchCV on train only, StratifiedKFold(5, shuffle, 42), macro-F1."""
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .data import SEED


def tune(pipeline, grid, X, y, n_jobs=-1):
    """Search `grid` by cross-validation on (X, y) = the training set only, then refit the best configuration on it."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=cv, n_jobs=n_jobs, refit=True)
    search.fit(X, y)
    search.best_estimator_.set_params(memory=None)      # the vectorizer cache must not be pickled with the model
    return search


def cv_table(search):
    """One row per configuration, best first: parameters, mean CV macro-F1, its std over the folds, rank."""
    res = search.cv_results_
    table = pd.DataFrame(res["params"])
    table.columns = [c.split("__", 1)[-1] for c in table.columns]
    table["cv_macro_f1"] = res["mean_test_score"]
    table["cv_std"] = res["std_test_score"]
    table["rank"] = res["rank_test_score"]
    return table.sort_values("rank", kind="stable").reset_index(drop=True)


def _ordered_values(name, values):
    """The grid values in increasing order, or None if the hyperparameter has no order (bool, None, class names...).

    Numbers are ordered by value, `ngram_range` tuples by (largest n, smallest n).
    """
    if name.endswith("ngram_range"):
        if all(isinstance(v, tuple) and len(v) == 2 for v in values):
            return sorted(values, key=lambda r: (r[1], r[0]))
        return None
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return sorted(values)
    return None


def edge_report(search, grid):
    """Ordered hyperparameters whose best value is the lowest or the highest of their grid.

    CLAUDE.md: extend such a grid (at most twice); if the model still lands on an edge and the CV gain of the last
    extension is smaller than one CV standard deviation, stop and note it in the notebook.

    A grid needs at least 3 values to have an interior. Note that a lowest edge is sometimes a natural floor
    (for example ngram_range (1, 1)); the notebook says so when it applies.
    """
    rows = []
    for name, values in grid.items():
        ordered = _ordered_values(name, values)
        if ordered is None or len(ordered) < 3:
            continue
        best = search.best_params_[name]
        if best == ordered[0] or best == ordered[-1]:
            rows.append({"parameter": name.split("__", 1)[-1], "best": best,
                         "edge": "lowest" if best == ordered[0] else "highest", "grid": ordered})
    return pd.DataFrame(rows, columns=["parameter", "best", "edge", "grid"])
