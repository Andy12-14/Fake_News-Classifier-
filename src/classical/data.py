"""Loading of the processed LIAR / ISOT splits (data/processed/), with the test-set lock of CLAUDE.md.

The test set is locked: `load_split(dataset, "test")` refuses to run unless `frozen=True`, which must only be
passed once the models have explicitly been declared frozen.
"""
from pathlib import Path

import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

TEXT_COLUMN = "text_clean"      # already cleaned in A2: no extra preprocessing
LABEL_COLUMN = "label"          # 1 = fake, 0 = real

DATASETS = ("liar", "isot")
SPLITS = ("train", "validation", "test")

# row counts announced in DECISIONS.md ("FINAL DATASETS")
EXPECTED_ROWS = {
    ("liar", "train"): 10269, ("liar", "validation"): 1284, ("liar", "test"): 1283,
    ("isot", "train"): 30692, ("isot", "validation"): 3837, ("isot", "test"): 3837,
}


def load_split(dataset, split, frozen=False):
    """Read data/processed/{dataset}_{split}.csv and check it against DECISIONS.md."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "test" and not frozen:
        raise PermissionError("The test set is locked: it is used only once the models are declared frozen "
                              "(pass frozen=True only after that decision).")

    df = pd.read_csv(DATA_DIR / f"{dataset}_{split}.csv", keep_default_na=False)   # no text silently turned into NaN
    _check(df, dataset, split)
    return df


def _check(df, dataset, split):
    missing = {"id", LABEL_COLUMN, TEXT_COLUMN} - set(df.columns)
    if missing:
        raise ValueError(f"{dataset}_{split}: missing columns {sorted(missing)}")
    if len(df) != EXPECTED_ROWS[(dataset, split)]:
        raise ValueError(f"{dataset}_{split}: {len(df)} rows, DECISIONS.md says {EXPECTED_ROWS[(dataset, split)]}")
    if not set(df[LABEL_COLUMN]) <= {0, 1}:
        raise ValueError(f"{dataset}_{split}: labels must be 0 / 1")
    if (df[TEXT_COLUMN].str.strip() == "").any():
        raise ValueError(f"{dataset}_{split}: empty {TEXT_COLUMN}")
    if df["id"].duplicated().any():
        raise ValueError(f"{dataset}_{split}: duplicated ids")
