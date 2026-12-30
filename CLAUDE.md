# Project rules (Lina: A3 classical models, text vs. metadata, B1 LIME, ELI5 linear)

These rules apply to Lina's work (Member 2) on branch `lina-classical-models`.

## Read first
- DECISIONS.md is the source of truth. Follow it; never change it without asking me.
- Reference implementation: Notebooks/data_processing_short.ipynb (Andy, Member 1).
  Never modify his notebooks or his Notebooks/requirements.txt.

## Data
- Load only data/processed/{liar,isot}_{train,validation,test}.csv.
- Labels: 1 = fake, 0 = real. LIAR 6-class target: label_6.
- Text column for TF-IDF/BoW: text_clean (already cleaned, so no extra preprocessing).
- Metadata: speaker, party, subject, context, state_info, job_title (missing = "unknown").
- Credit history: *_counts_no_self for text + metadata models.
  Raw *_counts only in the dedicated leakage experiment.
- ISOT has no subject or date column on purpose. Do not try to add them.

## Methodology
- Every vectorizer, encoder and scaler goes inside a sklearn Pipeline/ColumnTransformer,
  so cross-validation fits it on training folds only.
- Tuning: GridSearchCV on train only, StratifiedKFold(5, shuffle=True, random_state=42),
  scoring="f1_macro". If the best value of a hyperparameter sits on the edge of its grid,
  extend the grid (decided from CV scores only) and say so in the notebook.
- Model selection: validation set. The test set is used ONLY when I explicitly say
  the models are frozen.
- Main metric: macro-F1. Also report accuracy, per-class F1, confusion matrix,
  and ROC-AUC for binary tasks.
- Seed 42 everywhere. Andy's reference TF-IDF settings:
  token_pattern=r"\w+|[^\w\s]", min_df=2 (one exception: see "lr_unigram" below).

## Outputs
- Predictions: results/predictions/{dataset}_{split}_{model}.csv with columns
  id,dataset,split,model,seed,y_true,y_pred,prob_0,prob_1 (one prob column per class
  for 6-class).
- Metrics tables: results/metrics/*.csv. Best hyperparameters: results/params/*.json.
- Fitted models: models/*.joblib (models/ must be in .gitignore).
- Never commit data/, DATASETS/, models/ or .venv/.

## Notebook style (match the team)
- One markdown cell before each step explaining what and why.
- An "Observations" markdown cell after each result, written from the actual numbers.
- Notebooks must run top to bottom with Restart + Run All, and are saved with their outputs.

## Workflow
- Propose a plan before writing code, and wait for my approval.
- Work in small steps and stop after each phase so I can review.
- Git: only on branch lina-classical-models. Never push to main. Never commit
  without asking me.
- If something in the data or in DECISIONS.md looks wrong, tell me instead of
  working around it. Data observations for the team go in results/notes_for_andy.md.

## Decisions (2026-12-30)

### Environment
- scikit-learn is pinned to **1.9.1** in the project .venv: eli5 0.16.0 cannot be imported with
  scikit-learn 1.10. My pinned dependencies are in `requirements-lina.txt`.
- A pickled model must be loaded with the scikit-learn version it was saved with.

### lr_unigram (the model explained in B1)
- LIAR binary, TF-IDF unigrams + LogisticRegression, notebook `Notebooks/a3_lr_unigram.ipynb`.
- Exception to Andy's reference pattern: `token_pattern=r"\b\w+\b"` (words only), so that LIME
  (which splits on non-word characters) and the exact coef x tf-idf method use identical tokens.
  Checked against LIME's own splitter: 0 differences on 11,553 train + validation statements.
  Validation macro-F1: 0.6223 (words only) vs 0.6105 (reference pattern), +1.17 points, not
  significant (exact sign test p = 0.146). All other models keep Andy's pattern.
- B1 is developed on 10 validation statements; the 10-statement run on the test set happens only
  after I say the models are frozen, with the same saved model (no refit).

### Code and formats
- Shared helpers live in a small module `src/classical/` (to be created in Phase 1).
- 6-class predictions follow Andy's existing file: dataset="liar6", class names as y_true / y_pred,
  one `prob_<class>` column per class (barely-true, false, half-true, mostly-true, pants-fire, true).
  Binary predictions use dataset="liar" or "isot" and 0/1 labels.

### Models and XAI
- SVM probabilities: CalibratedClassifierCV for predict_proba, ROC-AUC and the predictions files;
  ELI5 uses the raw coefficients of the plain (uncalibrated) LinearSVC.
- LIAR metadata features: `subject` as multi-hot over its comma-separated tags, `context` as its
  own TF-IDF, other categorical columns one-hot with handle_unknown="ignore".
- Out of my scope (Member 4): TextExplainer, character-level shortcuts, PermutationImportance,
  cross-dataset study. I hand over fitted models and weight tables.
