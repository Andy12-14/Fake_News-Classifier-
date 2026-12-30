"""Writing and re-checking the files of CLAUDE.md: predictions, metrics, params, models."""
import json

import joblib
import numpy as np
import pandas as pd

from .data import ROOT, SEED

PREDICTIONS_DIR = ROOT / "results" / "predictions"
METRICS_DIR = ROOT / "results" / "metrics"
PARAMS_DIR = ROOT / "results" / "params"
MODELS_DIR = ROOT / "models"            # git-ignored


def prediction_path(dataset, split, model):
    return PREDICTIONS_DIR / f"{dataset}_{split}_{model}.csv"


def model_path(dataset, model):
    return MODELS_DIR / f"{dataset}_{model}.joblib"


def save_predictions(ids, dataset, split, model, y_true, y_pred, proba, classes, seed=SEED):
    """id,dataset,split,model,seed,y_true,y_pred,prob_<class> ... (one probability column per class, in `classes` order)."""
    table = pd.DataFrame({"id": np.asarray(ids), "dataset": dataset, "split": split, "model": model, "seed": seed,
                          "y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)})
    for j, cls in enumerate(classes):
        table[f"prob_{cls}"] = np.asarray(proba)[:, j]
    path = prediction_path(dataset, split, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path


def save_metrics(table, name):
    path = METRICS_DIR / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path


def save_params(params, dataset, model):
    path = PARAMS_DIR / f"{dataset}_{model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params, indent=2, default=_json_default) + "\n")
    return path


def save_model(fitted, dataset, model):
    path = model_path(dataset, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, path)
    return path


def verify_saved(dataset, split, model, texts, ids, classes):
    """Reload a saved model and check it against its predictions file. Raises AssertionError on any mismatch."""
    texts = list(texts)                                          # plain list[str], the interface LIME and the team use
    fitted = joblib.load(model_path(dataset, model))
    proba = fitted.predict_proba(texts)
    saved = pd.read_csv(prediction_path(dataset, split, model))
    prob_columns = [f"prob_{c}" for c in classes]

    assert list(saved.columns) == ["id", "dataset", "split", "model", "seed", "y_true", "y_pred"] + prob_columns
    assert saved["id"].tolist() == list(ids), "ids must be in the order of the evaluated split"
    assert (saved["dataset"] == dataset).all() and (saved["split"] == split).all() and (saved["model"] == model).all()
    assert isinstance(proba, np.ndarray) and proba.shape == (len(texts), len(classes))
    assert list(fitted.classes_) == list(classes)
    assert np.allclose(saved[prob_columns].to_numpy(), proba), "reloaded model differs from the saved probabilities"
    assert np.allclose(proba.sum(axis=1), 1)
    assert (saved["y_pred"].to_numpy() == fitted.predict(texts)).all()
    return True


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"not JSON serialisable: {type(obj)}")
