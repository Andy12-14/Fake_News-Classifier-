# Notes for Andy: data observations from the classical-models work

Nothing here changes `DECISIONS.md` or blocks anyone; it is for you to decide what to do with it.
All numbers were measured on the **train and validation** files of `data/processed/` (the test files were not opened).

## 1. LIAR credit history: clipped rows in `*_counts_no_self`

- `no_self` is the raw count minus 1 in the statement's own category. This holds for 8,558 train rows (1,114 validation).
- `true` statements have no credit-history column (1,683 train / 169 validation), so raw equals `no_self` for them, by design.
- **28 train rows and 1 validation row** (`978.json`) are different: the own-category raw count is already 0, so the subtraction would
  give -1 and `no_self` is clipped to 0 (equal to raw). They are 19 `false` and 9 `half-true` statements in train (27 speakers), 1 `half-true` in validation.
  So the raw counts do not always include the statement itself.
- Consequence: `raw - no_self` equals the one-hot of `label_6` for 10,241 of 10,269 train rows (99.7%). The leak in the raw `*_counts`
  is nearly exact, not exact. To find the rows: `label_6 != "true"` and the own-category `*_counts == 0`.
- 1,838 train rows (17.9%) and 217 validation rows (16.9%) have all five `no_self` counts at 0.

## 2. Duplicates (measured on `text_clean`)

- **LIAR train:** 16 groups of repeated statements (17 extra copies). In all 16 the raw text is identical, so they are repeats of the original
  LIAR, not created by cleaning. 11 groups have different speakers and **4 groups have conflicting labels**. LIAR validation has none.
- **LIAR train / validation:** 5 statements appear in both (identical raw text, same label each time), e.g. "social security is a ponzi scheme."
- **ISOT:** no duplicated raw text. One cleaned string repeats: `" url "`, from articles whose whole text is a bare YouTube link
  (44 in train, 5 in validation). The raw texts differ, the cleaning (URL -> `URL`) makes them identical. **All of them are fake (label 1)**, and
  all 70 train articles with 3 words or fewer are fake. That is a small but deterministic shortcut (44 of 30,692 train articles). The cleaned text also keeps its
  leading and trailing spaces (`" url "`), which is harmless for TF-IDF.
- Not checked: duplicates involving the test files.

## 3. Environment

- `Notebooks/requirements.txt` has a typo (`sickit-learn`) and no pinned versions.
- `eli5 0.16.0` cannot be imported with scikit-learn 1.10.0 (it imports `PassiveAggressiveClassifier`, no longer exported). My work is pinned to
  scikit-learn 1.9.1 in `requirements-lina.txt` (your file is untouched). I checked that my Logistic Regression gives identical results on 1.9.1 and
  1.10.0; I did not check your notebooks.
- scikit-learn 1.10 also deprecates `LogisticRegression(C=...)` in favour of `alpha = 1/C` (removal announced for 1.14), which only matters if you upgrade.
