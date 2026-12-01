# Phase 2 experiment log

## Run instructions

From the project root in PowerShell, use Python 3.12:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 split_dataset.py
py -3.12 compare_models.py
```

The split script regenerates `data/split_indices.json` for the source CSV. If the saved split is already present, run only the comparison script after installing dependencies. It checks the CSV SHA-256 against the saved fingerprint and uses only the saved training indices for the audit and cross-validation. Reserve the grouped holdout for final evaluation.

## Trial 1 training audit · Superseded

- **Class imbalance.** Of 2,520 training rows, 2,124 stayed (84.29%) and 396 churned (15.71%). `Churn = 1` is the positive class. The baseline predicts stayed for every row. The Phase 2 comparison uses the original class proportions and default unweighted classifiers.
- **Missingness.** Zero missing values across all 14 training columns after recognizing blank and whitespace-only fields. Imputation still runs inside each pipeline so it can handle missing inputs in later data.
- **Repeated records.** There were 214 extra exact repeats including the label, 226 extra repeats on all source inputs, and 234 extra repeats on the ten selected inputs. The ten inputs formed 2,286 unique profiles, 19 of which had conflicting labels. The CSV has no customer ID to establish whether repeated profiles represent the same person. Trial 1 retained the rows and grouped identical selected input profiles in CV using predictors only.
- **Leakage and redundancy.** `Status` is active for 1,799 stayers and 95 churners, and non-active for 325 stayers and 301 churners. The association warrants a timing check and does not establish leakage on its own. `Age Group` codes 1–5 map one-to-one to `Age` values 15, 25, 30, 45, and 55 in training. The ten retained features and the rationale for each decision are in [the data dictionary](data_dictionary.md).

### Unusual values

The training-only screen counts values below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR, where IQR is Q3 − Q1. Categorical fields are reviewed by their documented codes.

| Column | Observed range | Flagged rows |
| --- | ---: | ---: |
| Call Failure | 0–36 | 53 |
| Subscription Length | 3–47 | 227 |
| Charge Amount | 0–10 | 285 |
| Seconds of Use | 0–17,090 | 165 |
| Frequency of use | 0–255 | 102 |
| Frequency of SMS | 0–515 | 282 |
| Distinct Called Numbers | 0–97 | 65 |
| Customer Value | 0–2,165.28 | 100 |

The IQR screen flags unusual values in skewed distributions and ordered bands. The baseline keeps the rows and uses the original values. Six training rows have charge code 10, above the highest band UCI documents. The baseline keeps that observed code as an ordered value pending clarification.

## Trial 1 · Six-model comparison (superseded)

These scores are retained as experiment history. The original row-stratified split shared 67 identical ten-input profiles across partitions, affecting 132 training rows and 88 holdout rows. The grouped split below replaces it.

All six pipelines use the same five shuffled stratified group folds with seed 42. Grouping approximates class balance while keeping repeated profiles together. Each fold fits median imputation and standard scaling on numeric inputs, and most-frequent imputation and one-hot encoding on categorical inputs. Unknown categories are ignored at transform time.

| Model | Settings |
| --- | --- |
| Dummy | Most frequent |
| KNN | 5 neighbors, uniform weights, Euclidean distance |
| Logistic Regression | L2 penalty, C = 1, LBFGS, at most 1,000 iterations |
| Decision Tree | Gini criterion, unlimited depth, seed 42 |
| Random Forest | 100 trees, Gini criterion, square-root feature sampling, seed 42 |
| SVM | RBF kernel, C = 1, gamma = scale |

Other settings use the pinned scikit-learn defaults. No hyperparameter search, threshold tuning, or resampling was performed.

The five validation folds contain 488, 513, 488, 517, and 514 rows, with 69, 78, 85, 76, and 88 churners, respectively. The run used Python 3.12.16 and the package versions in `requirements.txt`.

| Model | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Dummy (most frequent) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| KNN | 0.828 ± 0.028 | 0.774 ± 0.049 | 0.799 ± 0.030 | 0.965 ± 0.014 |
| Logistic Regression | 0.877 ± 0.039 | 0.448 ± 0.038 | 0.592 ± 0.031 | 0.932 ± 0.008 |
| Decision Tree | 0.769 ± 0.042 | 0.741 ± 0.056 | 0.752 ± 0.026 | 0.865 ± 0.023 |
| Random Forest | 0.876 ± 0.023 | 0.768 ± 0.041 | 0.818 ± 0.030 | 0.983 ± 0.007 |
| SVM | 0.924 ± 0.011 | 0.462 ± 0.053 | 0.615 ± 0.046 | 0.950 ± 0.011 |

### Reading the table

Each value is the mean ± standard deviation across the five validation folds. Precision is the share of predicted churners who left. Recall is the share of actual churners the classifier caught. F1 is the harmonic mean of precision and recall. These three metrics use each classifier's standard predictions. ROC-AUC measures how well a model ranks churners ahead of stayers across thresholds, using probabilities or the SVM decision score. A constant ranking scores 0.500. Precision is reported as zero when a model predicts no churners.

Random Forest had the highest mean F1 and ROC-AUC. KNN had the highest mean recall, and SVM had the highest mean precision while catching fewer than half of churners. These are training-partition CV results.

### Failed trials and setup notes

All six model trials completed across all five folds. The initial environment setup attempts failed because the `py` launcher had no registered interpreter, the default package-index attempt did not find scikit-learn in the sandbox, and a temporary install location was inaccessible to the verification process. The recorded run used bundled Python and an isolated workspace install from PyPI. Joblib fell back to logical core detection on Windows and completed the run.

## Trial 2 · Revised grouped split

The split groups rows by the exact raw CSV values of the ten retained inputs. Churn labels guide stratification. They have no role in defining the groups. All rows and labels are preserved, including mixed-label groups. The split uses five shuffled stratified group folds with seed 42 and chooses the fold whose stayed and churned row fractions are closest to 20% of their respective totals, based on the sum of absolute deviations. Ties use the earliest fold. This choice uses only counts and group membership.

Fold 2 was selected. All 3,150 rows are assigned exactly once, with zero overlapping profiles. The saved indices are zero-based, with index 0 referring to the first data row after the header. The JSON records the source path and SHA-256 fingerprint alongside the split settings.

| Partition | Rows | Stayed | Churned | Churn rate |
| --- | ---: | ---: | ---: | ---: |
| Full CSV | 3,150 | 2,655 | 495 | 15.71% |
| Training | 2,514 | 2,118 | 396 | 15.75% |
| Holdout | 636 | 537 | 99 | 15.57% |

The holdout is 20.19% of the source rows. It was reserved after the split and was excluded from the rerun.

### Revised training audit

- **Missingness.** Zero missing values across all 14 columns. Fold-local imputation remains in the pipelines.
- **Class imbalance.** The positive class remains `Churn = 1` at 15.75% of the training rows. Class weights and sampling settings are unchanged.
- **Repeated records.** There are 239 extra exact repeats including the label, 250 extra repeats on all source inputs, and 258 extra repeats on the selected inputs. The ten selected inputs form 2,256 training profiles, including 17 with conflicting labels. CV keeps matching profiles in the same fold.
- **Leakage and redundancy.** Active `Status` appears for 1,790 stayers and 99 churners. Non-active status appears for 328 stayers and 297 churners. The snapshot timing is still unclear. `Age Group` codes 1–5 still map one-to-one to `Age` values 15, 25, 30, 45, and 55. The ten inputs and all inclusion decisions in the [data dictionary](data_dictionary.md) still apply.
- **Feature types.** Modeling uses seven numeric inputs, including the ordered charge band, and three categorical inputs (complaint flag, age group, and tariff plan). The categorical columns are integer-coded in the CSV.

| Numeric field screened | Observed range | Rows outside 1.5 × IQR fences |
| --- | ---: | ---: |
| Call Failure | 0–35 | 32 |
| Subscription Length | 3–47 | 218 |
| Charge Amount | 0–10 | 296 |
| Seconds of Use | 0–16,980 | 165 |
| Frequency of use | 0–254 | 99 |
| Frequency of SMS | 0–522 | 313 |
| Distinct Called Numbers | 0–97 | 57 |
| Customer Value | 0–2,165.28 | 97 |

Flagged values are kept. Five training rows use the undocumented charge code 10.

### Revised cross-validation results

The six pipelines use the same model and preprocessing settings as Trial 1. They share five stratified group folds with seed 42 on the revised training rows. The validation folds have 512, 502, 496, 501, and 503 rows, with 70, 80, 85, 91, and 70 churners, respectively. The run used Python 3.12.16 and the pinned packages in `requirements.txt`. All six models completed all folds.

| Model | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Dummy (most frequent) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| KNN | 0.818 ± 0.053 | 0.771 ± 0.053 | 0.793 ± 0.049 | 0.958 ± 0.009 |
| Logistic Regression | 0.828 ± 0.080 | 0.412 ± 0.059 | 0.550 ± 0.071 | 0.926 ± 0.008 |
| Decision Tree | 0.764 ± 0.059 | 0.743 ± 0.078 | 0.752 ± 0.062 | 0.879 ± 0.033 |
| Random Forest | 0.856 ± 0.043 | 0.740 ± 0.061 | 0.793 ± 0.048 | 0.979 ± 0.004 |
| SVM | 0.936 ± 0.026 | 0.458 ± 0.058 | 0.612 ± 0.054 | 0.944 ± 0.023 |

At the displayed precision, KNN and Random Forest both have mean F1 of 0.793. KNN has the highest mean recall, Random Forest has the highest mean ROC-AUC, and SVM has the highest mean precision. These results supersede Trial 1. The new holdout remains reserved for final evaluation.

## Phase 3 · NumPy KNN verification

From the project root in PowerShell, with the pinned requirements installed:

```powershell
py -3.12 verify_knn.py
```

`KNNClassifier(k=5)` accepts any positive integer `k` up to the number of fitted rows. For each query it computes the square root of the sum of squared feature differences, takes the `k` nearest rows, and gives each neighbor one vote. Equal computed distances are ordered by the original fit row order. When classes receive the same number of votes, the smallest sorted label wins.

### Hand example

Fit rows at coordinates 0, 2, 5, and 9 have labels 0, 0, 1, and 1. Both implementations see these same one-dimensional values directly.

| Query | Distances in fit row order | Three nearest labels | Expected prediction |
| --- | --- | --- | ---: |
| 1 | 1, 1, 4, 8 | 0, 0, 1 | 0 |
| 8 | 8, 6, 3, 1 | 1, 1, 0 | 1 |

The tie check uses fit coordinates 0 and 2 with labels 1 and 0. Query 1 is one unit from both. With `k=2`, their votes tie and the prediction is 0. With `k=1`, the NumPy implementation selects the earlier fit row and predicts 1.

### Grouped validation fold

The script reuses the first of the five Phase 2 stratified group validation folds (seed 42). It fits the Phase 2 preprocessor on the 2,002 fit rows and uses that same fitted transform for the 512 validation rows. Both classifiers receive the same transformed fit and validation arrays, with `k=5`, Euclidean distance, and uniform voting. The 636 holdout rows remain reserved.

| Check | k | Matching predictions | Agreement |
| --- | ---: | ---: | ---: |
| Hand example | 3 | 2/2 | 100.00% |
| Hand vote tie | 2 | 1/1 | 100.00% |
| Grouped validation fold 1 | 5 | 512/512 | 100.00% |

Both classifiers matched the hand calculations. There were zero prediction differences in the grouped fold. Scikit-learn can select a different neighbor when equal distances straddle the cutoff, so exact agreement depends on which neighbors get to vote in that case. The separate NumPy cutoff check passed.
