# DATASETS

## STRUCTURE

 .
├──  ISOT_datasets
│   ├──  Fake.csv
│   └──  True.csv
└──  LIAR_dataset
    ├──  README
    └──  splits
        ├──  test.tsv
        ├──  train.tsv
        └──  valid.tsv


##  INFOS

*LIAR :*  

**Binary mapping**. The convention for the whole project is **1 = fake, 0 = real**:

| 6-class label | binary |
|---|---|
| pants-fire, false, barely-true | 1 (fake) |
| half-true, mostly-true, true | 0 (real) |

`half-true` is the debatable case. We put it in "real" because it contains a true part; that choice must be stated in the report.

- https://huggingface.co/datasets/ucsbai/liar




*ISOT :* 

-https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/ ( link of the page ) 

-https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/03/News-_dataset.zip ( link to download )


# PREPROCESSING (A2) - see `Notebooks/data_processing.ipynb`

Chosen on **validation** only, with the same TF-IDF + Logistic Regression model for every test (ablation).

| Step | Decision | Why |
|---|---|---|
| remove Reuters dateline / mentions | apply | collection artifact: in 98.6% of real ISOT articles |
| remove quote / apostrophe characters | apply | scraping artifact: encoded differently in real and fake ISOT |
| remove image credits (Getty, Featured image, 21st Century Wire...) | apply | website habit of fake ISOT |
| URLs -> `URL`, `@name` -> `USER`, `#word` -> `word` | apply | no measurable cost, smaller vocabulary |
| lowercase | apply | no measurable cost, vocabulary 8-17% smaller |
| remove punctuation | no | measurable loss on ISOT; `!` / `?` can be real signals |
| replace numbers | no | no measurable gain; numbers matter in LIAR claims |
| remove stopwords | no | no gain, and it removes *not* |

Main metric: **macro-F1** (classes not perfectly balanced).

# FINAL DATASETS

Created by Part 3 of `Notebooks/data_processing.ipynb` in `data/processed/` (not in Git: run the notebook to recreate them).

```
data/processed/
├── liar_train.csv   liar_validation.csv   liar_test.csv     (10,269 / 1,284 / 1,283 rows)
└── isot_train.csv   isot_validation.csv   isot_test.csv     (30,692 / 3,837 / 3,837 rows)
```

| Column | Use it for |
|---|---|
| `label` (1 = fake, 0 = real), `label_6` (LIAR only) | targets |
| `text` | original text: robustness tests, raw baselines |
| `text_clean` | artifacts removed + lowercase: A3 (TF-IDF), A4 (embeddings) |
| `text_clean_cased` | artifacts removed, case kept: A5 (transformers) |
| LIAR metadata (`speaker`, `party`, `subject`, `context`, `state_info`, `job_title`) | text + metadata experiments only; missing = `"unknown"` |
| `*_counts` (LIAR) | raw credit history, **contains the label**: only to show the leak (B3) |
| `*_counts_no_self` (LIAR) | credit history minus the statement itself: text + metadata experiments |

ISOT `subject` and `date` are **not** saved: `subject` gives the label, `date` is a shortcut (A1).
