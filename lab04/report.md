# Lab 4: Data pipeline and quality

**Run (from ML_Labs root):** `python lab04/src/lab04.py`

## 1. Goal
Build a reproducible, leakage-free data pipeline for the UCI Adult dataset: ingestion, schema validation, cleaning
and transformation fitted on train only, derived features, a label-quality check, a hash of the processed data
and a data card.

### Problem definition
The task is binary classification on the UCI Adult dataset (1994 US Census), loaded with
`fetch_openml(name='adult', version=2, as_frame=True)`. The goal is to predict whether a person's
annual income exceeds $50K.

**Inputs:** 14 features — age, workclass, fnlwgt, education, education-num, marital-status, occupation,
relationship, race, sex, capital-gain, capital-loss, hours-per-week, native-country.

**Output:** income >50K (1) or <=50K (0).

**Success metrics:** F1-score for the >50K class and accuracy on a held-out 30% test set.
F1 is important because the classes are imbalanced (about 24% >50K), so accuracy alone is misleading.

**Constraints:** no data leakage — the train/test split is made before cleaning, and all statistics
(imputation values, clipping percentiles, encoder categories) are learned on the training set only;
the test set is only transformed. The pipeline must be reproducible: fixed random seed (42), saved config
with a SHA256 hash of the processed data, and a single command that runs everything.

## 2. Method
1. **Ingestion:** the raw data is read with `fetch_openml` and is not modified; all later steps work on a copy.
   Row and column counts are logged to `results/pipeline.log`.
2. **Validation:** schema with 6 integer columns (age, fnlwgt, education-num, capital-gain, capital-loss,
   hours-per-week) and 9 categorical columns (including income). Ranges: age 17–90, hours-per-week 1–99,
   capital-gain 0–99999, capital-loss 0–4356. Null policy: `'?'` means missing and is an allowed category.
   Violations are reported; no rows are dropped.
3. **Cleaning and transformation:** stratified 70/30 split **before** cleaning; exact duplicates dropped from
   train only; imputer fitted on train only (median for numeric, most frequent for categorical); numeric features
   clipped to the 1st/99th percentiles of train; categorical features one-hot encoded (fitted on train). The fitted
   transformer is saved with `joblib.dump` to `results/preprocessor.joblib`.
4. **Derived features:** `capital_net = capital-gain - capital-loss`, `hours_per_age = hours-per-week / (age - 16)`.
   Both are computed row by row, so they use no information from the test set. Tested with a LogisticRegression
   baseline with and without them.
5. **Label quality:** duplicate-conflict audit (identical feature rows with different income labels) and a manual
   check of 50 random rows against the data dictionary (ranges, allowed categories, education ↔ education-num).
6. **Reproducibility:** SHA256 of the processed dataset stored with the config in `results/config.yaml`;
   data card in `results/data_card.md`; seed 42; library versions in `results/versions.txt`.

## 3. Results

### Ingestion
- Row count: **48842**
- Column count: **15**

### Validation
| Check | Result |
|---|---|
| Type violations | none |
| Range violations | age 0, hours-per-week 0, capital-gain 0, capital-loss 0 |
| Category violations | none |
| Missing `'?'` | workclass 2799, occupation 2809, native-country 857 |
| Rows dropped | 0 |

All checks passed. Full report: `results/validation_report.md`.

### Cleaning and transformation
- Split: train = 34189 rows, test = 14653 rows.
- Exact duplicates dropped from train only: **24** rows. Test set untouched (14653 rows).

### Derived features (LogisticRegression baseline)
| | Accuracy | F1 |
|---|---|---|
| Without derived features | 0.7989 | 0.3860 |
| With derived features | 0.7988 | 0.3838 |

Metrics: `results/metrics.json`.

### Label quality
- **Duplicate-conflict audit:** 5 groups of rows with identical features but conflicting income labels
  (10 rows in total, 0.02% of the dataset).
- **Manual check of 50 random rows:** **0** rows with impossible values.

Results: `results/label_audit.json`, `results/label_audit_sample50.csv`.

### Reproducibility
- SHA256 of the processed dataset:
  `b72746551ad1a1c82271227f7a805b3f3a68878ad46c30b15acafdcfad68eb82`
- Running the pipeline twice gives the same hash.
- Data card (source, license, size, known biases, privacy concerns): `results/data_card.md`.
- Whole pipeline runs with one command: `python lab04/src/lab04.py`.

## 4. Conclusions
1. **The data itself is clean, but incomplete.** No type, range or category violations were found, and only 10 rows
   (0.02%) have conflicting labels. The real quality issue is missing values: about 6% of workclass and occupation
   and 2% of native-country are `'?'`, so imputation is required and is fitted on train only to avoid leakage.
2. **The derived features did not help.** Accuracy and F1 changed by less than 0.003. `capital_net` mostly duplicates
   capital-gain and capital-loss, and `hours_per_age` adds little signal for a linear model. The low F1 (0.39) is
   caused by unscaled numeric features (e.g. fnlwgt) that dominate the linear model; scaling was not part of the
   required pipeline.
3. **Leakage-free and reproducible by construction.** Splitting before cleaning, fitting every statistic on train
   only and hashing the processed data make the result checkable: re-running the single command gives the same
   SHA256, so anyone can confirm they train on exactly the same data.
