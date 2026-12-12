# Phase 2 experiment log

**Historical record:** The dated trials and their instructions below describe work at the time they were written. Later sections supersede earlier results and setup advice. The saved holdout has since been evaluated and is not an untouched final test. For current commands, use [README.md](README.md); do not regenerate the saved split merely to reproduce the reported analysis.

## Run instructions

From the project root in PowerShell, use Python 3.12:

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 compare_models.py
```

The split script regenerates `data/split_indices.json` for the source CSV. If the saved split is already present, run only the comparison script after installing dependencies. It checks the CSV SHA-256 against the saved fingerprint and uses only the saved training indices for the audit and cross-validation. The later holdout evaluation is recorded below; the holdout is no longer untouched.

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

## Phase 4 · Model and threshold selection

Run from the project root in PowerShell with the pinned requirements installed:

```powershell
py -3.12 model_selection.py
```

All candidates use the same five shuffled stratified group folds (seed 42) on the 2,514 saved training rows. Grouping uses all ten eligible raw inputs, including when a classifier uses fewer inputs. All preprocessing and feature selection are fitted on each fold's fit rows. The 636 holdout rows remain reserved for Phase 5.

### Experiment settings

- **Scaling.** Compare KNN with `k=5`, uniform voting, and Euclidean distance (Minkowski with `p=2`) with and without `StandardScaler`. Both versions still use median imputation for numeric inputs and most-frequent imputation and one-hot encoding for categoricals.
- **Feature selection.** Compare scaled KNN with `k=5` using all ten inputs against the same classifier using the top six original inputs. Rank inputs by the ANOVA F statistic between each processed feature and the binary churn label in the fit rows. For a one-hot encoded input, use its highest individual indicator score and retain all its indicators if selected. Constant columns receive zero. Ties follow the original feature order. The subset is learned separately in each fold.
- **Tuning.** Compare scaled KNN with `k` of 1, 3, 5, 11, and 21 and Random Forest with `max_depth` of 3, 6, 12, and unlimited. These candidates use all ten inputs. Each forest uses 100 trees, seed 42, and the pinned scikit-learn defaults for other settings.
- **Cost assumption.** An unnecessary outreach (false positive) costs 1 unit and a missed churner (false negative) costs 5 units. These are illustrative relative weights. The objective assigns zero penalty to correct decisions and assumes no outreach capacity limit.

### Fit versus validation

These are unweighted means of five fold scores using the default class decision. The next table pools one out-of-fold prediction per row, so pooled F1 and AUC can differ from the fold means.

| Candidate | Fit F1 | Validation F1 | Fit AUC | Validation AUC |
| --- | ---: | ---: | ---: | ---: |
| KNN k=5, scaled | 0.859 | 0.793 | 0.989 | 0.958 |
| KNN k=5, unscaled | 0.607 | 0.414 | 0.932 | 0.797 |
| KNN k=5, scaled, top 6 | 0.793 | 0.749 | 0.982 | 0.935 |
| KNN k=1, scaled | 0.955 | 0.784 | 0.980 | 0.875 |
| KNN k=3, scaled | 0.890 | 0.790 | 0.992 | 0.934 |
| KNN k=11, scaled | 0.817 | 0.759 | 0.983 | 0.965 |
| KNN k=21, scaled | 0.754 | 0.720 | 0.974 | 0.959 |
| Random Forest depth=3 | 0.531 | 0.520 | 0.926 | 0.914 |
| Random Forest depth=6 | 0.750 | 0.666 | 0.974 | 0.949 |
| Random Forest depth=12 | 0.954 | 0.768 | 0.999 | 0.979 |
| Random Forest depth=None | 0.964 | 0.793 | 0.999 | 0.979 |

- **Scaling.** Scaling raised mean validation F1 from 0.414 to 0.793 and mean validation ROC-AUC from 0.797 to 0.958. Without scaling, large-unit inputs such as seconds of use can dominate Euclidean distance. On the pooled validation rows, scaling reduced missed churners from 257 to 89 and false flags from 137 to 68.
- **Subset.** Each of the five folds independently selected the same six inputs: `Complains`, `Frequency of use`, `Seconds of Use`, `Distinct Called Numbers`, `Frequency of SMS`, and `Charge  Amount`. Keeping all ten improved mean validation F1 (0.793 versus 0.749) and AUC (0.958 versus 0.935).
- **KNN tuning.** At `k=1`, fit F1 was 0.955 while validation F1 was 0.784, and validation AUC fell to 0.875. The large gap is consistent with overfitting. Fit rows also serve as their own neighbors, which makes the fit scores optimistic. At `k=21`, fit and validation F1 both fell compared with `k=5`, which is consistent with oversmoothing at the default decision rule. Validation AUC stayed close, so evidence of underfitting across thresholds is weaker.
- **Forest tuning.** Depth 3 had low fit and validation F1 and lower AUC in both partitions of the folds, consistent with underfitting. Deeper trees widened the fit–validation gap. Even so, validation performance improved with depth in this grid, so the gap alone does not show that capping depth improved generalization.

### Pooled out-of-fold metrics at the default decision

The positive class is `Churn=1`. For the default decision, scores strictly above 0.5 predict churn, with exact ties assigned to class 0. The validation confusion matrices are shown as TN, FP, FN, TP. Cost is `FP + 5 × FN`.

| Candidate | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KNN k=5, scaled | 0.819 | 0.775 | 0.796 | 0.958 | 2050 | 68 | 89 | 307 | 513 |
| KNN k=5, unscaled | 0.504 | 0.351 | 0.414 | 0.793 | 1981 | 137 | 257 | 139 | 1422 |
| KNN k=5, scaled, top 6 | 0.776 | 0.725 | 0.749 | 0.935 | 2035 | 83 | 109 | 287 | 628 |
| KNN k=1, scaled | 0.774 | 0.795 | 0.785 | 0.876 | 2026 | 92 | 81 | 315 | 497 |
| KNN k=3, scaled | 0.810 | 0.775 | 0.792 | 0.935 | 2046 | 72 | 89 | 307 | 517 |
| KNN k=11, scaled | 0.829 | 0.710 | 0.765 | 0.965 | 2060 | 58 | 115 | 281 | 633 |
| KNN k=21, scaled | 0.840 | 0.636 | 0.724 | 0.959 | 2070 | 48 | 144 | 252 | 768 |
| Random Forest depth=3 | 0.919 | 0.374 | 0.531 | 0.912 | 2105 | 13 | 248 | 148 | 1253 |
| Random Forest depth=6 | 0.816 | 0.571 | 0.672 | 0.949 | 2067 | 51 | 170 | 226 | 901 |
| Random Forest depth=12 | 0.844 | 0.712 | 0.773 | 0.979 | 2066 | 52 | 114 | 282 | 622 |
| Random Forest depth=None | 0.858 | 0.745 | 0.797 | 0.979 | 2069 | 49 | 101 | 295 | 554 |

### Threshold and pipeline choice

For each candidate, test every distinct out-of-fold churn score as an inclusive threshold, plus the all-negative decision. Minimize the assumed cost, break ties by fewer missed churners, and then take the higher threshold within the candidate. Across candidates, break remaining cost and missed-churn ties by higher pooled ROC-AUC. The same CV predictions guide model and threshold selection, so these metrics describe the selection run and can be optimistic. Phase 5 will use the reserved holdout for the final evaluation.

| Candidate | Threshold | Cost | FN |
| --- | ---: | ---: | ---: |
| KNN k=5, scaled | 0.2 | 338 | 18 |
| KNN k=5, unscaled | 0.2 | 1020 | 58 |
| KNN k=5, scaled, top 6 | 0.2 | 466 | 29 |
| KNN k=1, scaled | 1.0 | 497 | 81 |
| KNN k=3, scaled | 0.3333333333333333 | 362 | 36 |
| KNN k=11, scaled | 0.18181818181818182 | 353 | 19 |
| KNN k=21, scaled | 0.23809523809523808 | 378 | 29 |
| Random Forest depth=3 | 0.1821961628003209 | 695 | 90 |
| Random Forest depth=6 | 0.13022683893826248 | 547 | 35 |
| Random Forest depth=12 | 0.2188690840235245 | 231 | 18 |
| Random Forest depth=None | 0.23 | 226 | 20 |

**Selected pipeline.** Use `candidate_pipelines()["Random Forest depth=None"]` from `model_selection.py`. It uses all ten eligible inputs, no feature selector, seven median-imputed and standardized numeric inputs, and three most-frequent-imputed, one-hot encoded categorical inputs. The forest has 100 trees, unlimited depth, Gini splits, square-root feature sampling, bootstrap sampling, no class weighting, and `random_state=42`. Use the `predict_proba` score for class `1` and predict churn when the score is **at least 0.23**. This score is the model's probability estimate and was not separately calibrated.

| Decision for selected forest | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 0.858 | 0.745 | 0.797 | 0.979 | 2069 | 49 | 101 | 295 | 554 |
| Threshold 0.23 | 0.749 | 0.949 | 0.837 | 0.979 | 1992 | 126 | 20 | 376 | 226 |

Under the assumed costs, the threshold trades 77 extra false alarms for 81 fewer missed churners. ROC-AUC is unchanged because the ranking scores are unchanged.

**Failed trials and reproducibility.** All 11 candidates completed all five folds with the pinned dependencies on Python 3.12.16. A rerun initially returned slightly different KNN metrics under a different thread configuration. The script now limits native thread pools to one thread during scoring, and the tables record that run. The forest and its selected threshold were unchanged.

## Phase 5 · Final holdout evaluation

Run from the project root in PowerShell with the pinned requirements installed:

```powershell
py -3.12 evaluate_model.py
```

The saved grouped split supplies 2,514 fit rows and 636 holdout rows (537 stayed and 99 churned). The loader checks the source CSV SHA-256 against the split before using the saved indices. The pipeline is fitted once on all fit rows using the exact Phase 4 Random Forest candidate: 100 trees, unlimited depth, Gini splits, square-root feature sampling, bootstrap sampling, no class weights, and seed 42. It retains all ten inputs and reuses the Phase 4 preprocessing, with no feature selector. Churn is flagged when the class-1 `predict_proba` score is at least **0.23**. The same fitted pipeline and threshold are used for every check.

### Robustness settings

Each scenario starts from the original holdout inputs and preserves all 636 labels. Perturbations are independent across scenarios.

- **Missing inputs.** NumPy seed 42 uniformly masks 636 of 6,360 input cells (10%) without replacement across all ten inputs. The saved training medians and modes fill the missing numeric and categorical values.
- **Numeric noise.** NumPy seed 43 adds independent zero-mean Gaussian noise to the seven numeric inputs. Its standard deviation is 10% of the respective input's population standard deviation in training. Values are rounded back to integers and floored at zero. Charge codes are also capped at the highest training code (10). Categorical inputs remain as recorded.
- **Reduced voice usage.** Simulate a systematic decline in measured voice activity by halving `Seconds of Use`, `Frequency of use`, and `Distinct Called Numbers` for every holdout row, rounding down. Remaining inputs and labels stay as recorded.

The cost remains illustrative, at five units per missed churner and one per unnecessary outreach. A false positive is a stayer flagged for outreach, which can consume staff time, an incentive, or a limited contact slot. A false negative is a churner who receives no flag, which can leave the team without a chance to intervene.

### Results on the holdout

Precision, recall, and F1 use the frozen decision threshold. ROC-AUC uses the underlying class-1 scores. Cost is `5 × FN + FP`.

| Scenario | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP | Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean holdout | 0.808 | 0.980 | 0.886 | 0.992 | 514 | 23 | 2 | 97 | 33 |
| Missing inputs | 0.709 | 0.960 | 0.815 | 0.984 | 498 | 39 | 4 | 95 | 59 |
| Numeric noise | 0.746 | 0.949 | 0.836 | 0.985 | 505 | 32 | 5 | 94 | 57 |
| Reduced voice usage | 0.432 | 0.899 | 0.584 | 0.945 | 420 | 117 | 10 | 89 | 167 |

Clean confusion matrix with actual labels as rows and predicted labels as columns:

| Actual / Predicted | Stayed (0) | Churned (1) |
| --- | ---: | ---: |
| Stayed (0) | 514 | 23 |
| Churned (1) | 2 | 97 |

- **Clean.** The pipeline flagged 97 of 99 churners and 23 of 537 stayers, for 33 cost units.
- **Missing inputs.** Compared with the clean holdout, there were 16 more false positives and two more false negatives. F1 fell from 0.886 to 0.815, and cost rose from 33 to 59.
- **Numeric noise.** There were nine more false positives and three more false negatives. F1 fell to 0.836, and cost rose to 57.
- **Reduced voice usage.** There were 94 more false positives and eight more false negatives. F1 fell to 0.584, and cost rose to 167. The model flagged substantially more stayers in this scenario, which could stretch outreach capacity.

### Saved model

`churn_random_forest.joblib` contains the fitted `pipeline`, inclusive `threshold` (0.23), `feature_columns` in expected order, `positive_label` (1), and `score_method` (`predict_proba`). The future app can pass raw inputs to the saved pipeline using the exact feature headers. The run used Python 3.12.16 with the pinned requirements. All four evaluations completed.

## Phase 6–11 · Reproducibility rerun, evaluation, plots, app tests, and report preparation

### Environment and reproducibility check

The saved split was checked without regenerating or changing it. The normalized CSV fingerprint is `72a4a660cba4166bab4f0c24e930d5453d1917e208c9ce2ed16b841347350dd3`, matching the value in `data/split_indices.json`. The CSV contains 3,150 rows; the split has 2,514 training rows and 636 holdout rows, disjoint indices, complete row coverage, and zero shared selected-input profiles. The five current grouped folds also have zero shared input profiles across their fit/validation partitions. The training feature columns and optional feature selector remain inside the fold-local scikit-learn pipelines.

`verify_knn.py` passed its hand examples and matched all 503 validation predictions in the first grouped fold. In that fold, 90 queries had equal-distance neighbors crossing the `k=5` cutoff; the neighbor order differed for 196 queries and the neighbor sets differed for 45, all at tied cutoffs. None changed the predicted class. The script reports those differences and does not force the libraries to select the same neighbor. The baseline audit still finds no missing values in the 14 training columns, 258 repeated selected-input rows, 17 duplicate profiles with conflicting labels, and 84.25%/15.75% stayed/churned class proportions.

Only Python 3.14.7 was available in this workspace; the earlier recorded run used Python 3.12.16. Current package versions were Python 3.14.7, NumPy 2.5.1, pandas 3.0.5, SciPy 1.18.0, scikit-learn 1.9.0, joblib 1.5.3, threadpoolctl 3.6.0, and Matplotlib 3.11.1. Streamlit is declared as 1.58.0 but is not installed in this interpreter. `pip check` reported no broken installed requirements.

The checked-in artifact was not overwritten. A direct load attempt under scikit-learn 1.9.0 emitted the version warning and failed because `sklearn.compose._column_transformer._RemainderColsList` is unavailable; the artifact was created with scikit-learn 1.6.1. Use the pinned Python 3.12 environment to run the Streamlit app. For the plots only, the frozen model configuration was re-fit from the saved training partition under the current runtime and used for reporting-only holdout figures; it did not alter model/threshold selection or the saved artifact.

### Grouped comparison rerun

The five folds contained 503/79, 499/77, 500/78, 504/80, and 508/82 validation rows/churners. These fold sizes differ from the earlier log, so the new results are retained as a separate rerun, not substituted for the original experiment. Fold means and population standard deviations are reported separately from pooled out-of-fold (OOF) metrics.

| Model | Fold-mean precision | Fold-mean recall | Fold-mean F1 | Fold-mean ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Dummy (most frequent) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| KNN | 0.824 ± 0.024 | 0.786 ± 0.070 | 0.802 ± 0.041 | 0.957 ± 0.012 |
| Logistic Regression | 0.837 ± 0.065 | 0.421 ± 0.064 | 0.556 ± 0.055 | 0.927 ± 0.008 |
| Decision Tree | 0.771 ± 0.016 | 0.737 ± 0.033 | 0.753 ± 0.019 | 0.873 ± 0.015 |
| Random Forest | 0.881 ± 0.029 | 0.752 ± 0.027 | 0.811 ± 0.015 | 0.978 ± 0.006 |
| SVM | 0.937 ± 0.034 | 0.452 ± 0.055 | 0.606 ± 0.046 | 0.949 ± 0.011 |

| Model | Pooled OOF precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (most frequent) | 0.000 | 0.000 | 0.000 | 0.500 | 2118 | 0 | 396 | 0 |
| KNN | 0.823 | 0.785 | 0.804 | 0.956 | 2051 | 67 | 85 | 311 |
| Logistic Regression | 0.827 | 0.422 | 0.559 | 0.927 | 2083 | 35 | 229 | 167 |
| Decision Tree | 0.770 | 0.737 | 0.754 | 0.873 | 2031 | 87 | 104 | 292 |
| Random Forest | 0.879 | 0.753 | 0.811 | 0.978 | 2077 | 41 | 98 | 298 |
| SVM | 0.932 | 0.452 | 0.609 | 0.947 | 2105 | 13 | 217 | 179 |

The SVM ROC-AUC uses its continuous `decision_function` score. Results are exported to `results/model_comparison.csv`, `results/fold_metrics.csv`, and `results/oof_predictions.csv`. The first execution of the new evaluator failed because Python lists do not support NumPy-array index assignment; the OOF buffers were changed to NumPy arrays and the full comparison then passed.

### Tuning and threshold rerun

The current-runtime tuning grid still shows scaling matters: KNN `k=5` fold-mean F1/AUC was 0.804/0.957 scaled and 0.417/0.788 unscaled. All ten features beat the selected six on fold-mean F1, 0.804 versus 0.737. KNN `k=1` has a large fit/validation F1 gap (0.955/0.802), while Random Forest depth 3 has low scores in both (0.531/0.527); these support overfitting and underfitting examples respectively. Unlimited-depth forest validation F1 was 0.811, with fit F1 0.964.

The new grouped-CV cost search preferred Random Forest depth 12 at threshold 0.246512 (OOF cost 248); for unlimited depth it preferred 0.22 (cost 257). Neither replaces the previously frozen unlimited-depth model and threshold 0.23. Rechecking that frozen threshold on this rerun's OOF rows gives TN=1998, FP=120, FN=28, TP=368, precision 0.754, recall 0.929, F1 0.833, ROC-AUC 0.978, and cost 260. At the default 0.5 decision, the same forest had FP=41 and FN=98 (cost 531). The lower threshold adds 79 false flags and catches 70 additional churners in these OOF results. These costs depend on the assumed 1:5 error ratio and the OOF results are part of the selection process.

### Figures and reporting-only holdout results

`generate_plots.py` completed and wrote computed figures under `results/figures/`; training features, fold metrics, OOF predictions, tuning candidates, and the frozen model configuration are its sources. It also wrote the feature-outlier, threshold-cost, and robustness CSV tables. It creates separate grouped-validation and holdout-reporting plots.

The reporting-only holdout reproduction under the newer runtime returned the same metrics as the earlier frozen-model log: clean holdout precision 0.808, recall 0.980, F1 0.886, ROC-AUC 0.992, TN=514, FP=23, FN=2, TP=97. Missing-input, numeric-noise, and reduced-voice scenarios returned F1 0.815, 0.836, and 0.584 respectively. Reduced voice use remains the largest degradation, with 117 false positives. These are not new independent test results and were not used for choosing a model or threshold.

### Application checks and deliverables

Five `unittest` cases pass for feature order, the inclusive threshold, below-threshold behavior, missing/extra/invalid input rejection, and artifact feature-order mismatch. The prediction helper reports scores as uncalibrated. A full Streamlit launch was not possible in the current interpreter because Streamlit is absent and the saved artifact is incompatible with its scikit-learn version; use the pinned Python 3.12 / scikit-learn 1.6.1 environment for that check.

Added `README.md`, `.gitignore`, `contribution_statement_template.md`, `report_outline.md`, and `generate_plots.py`; the actual results tables and figures are linked from the outline. The contribution template deliberately leaves individual ownership details for the contributors to confirm. Earlier trials and failed setup records above remain unchanged.

### Remaining limitations

- Verify the Streamlit app end-to-end in the pinned Python 3.12 environment.
- Confirm ambiguous feature timing with the dataset source/operational owner before deployment.
- The cost ratio, target population, intervention value, calibration, fairness, and real distribution drift remain unvalidated.
- Complete the contribution statement with confirmed names and course-policy-compliant AI disclosure.

## Final verification · Python 3.12 pinned environment · 2026-12-10

### Environment and frozen files

After confirming no Python 3.12 runtime was installed, the user approved installing Python 3.12.10 x64 and creating an isolated environment. VS Code/Pylance now selects `.venv312\Scripts\python.exe` (Python 3.12.10); the earlier `.venv` (Python 3.14.11) was left untouched. All eight direct packages in `requirements.txt` match their pins exactly: pandas 3.0.1, NumPy 2.2.6, SciPy 1.15.3, joblib 1.5.1, threadpoolctl 3.6.0, scikit-learn 1.6.1, Streamlit 1.58.0, and Matplotlib 3.11.1. `pip check` found no broken requirements, and Pylance found no unresolved imports or workspace diagnostics.

The original `churn_random_forest.joblib` loaded successfully in this environment. It contains the original `RandomForestClassifier(random_state=42)` pipeline and threshold 0.23; prediction helper validation confirmed the ten expected columns and order. The holdout indices and dataset were not changed. The new `.venv312/` is ignored by Git.

### Reproduced experiments

Commands run in `.venv312`:

```powershell
& '.venv312\Scripts\python.exe' -m unittest discover -s tests -v
& '.venv312\Scripts\python.exe' verify_knn.py
& '.venv312\Scripts\python.exe' compare_models.py
& '.venv312\Scripts\python.exe' model_selection.py
& '.venv312\Scripts\python.exe' generate_plots.py
```

All five unit tests passed. The scratch KNN matched scikit-learn on all 512 grouped validation examples. 83 query points had equal-distance neighbors crossing the k=5 cutoff; 37 of those had different neighbor sets, but none changed the predicted class. The script documents the tie behavior without manufacturing identical neighbor choices.

The pinned grouped validation fold sizes/churn counts are (512,70), (502,80), (496,85), (501,91), and (503,70). With the comparison run limited to one native thread, its fold-averaged precision, recall, F1, and ROC-AUC reproduce the revised grouped-CV comparison already recorded under Trial 2. The new pooled OOF results are in `results/model_comparison.csv`, `results/fold_metrics.csv`, and `results/oof_predictions.csv`. For the selected Random Forest at the default 0.5 decision, pooled OOF metrics are precision 0.858, recall 0.745, F1 0.797, ROC-AUC 0.979, with TN=2069, FP=49, FN=101, TP=295.

The threshold rerun preserved Random Forest depth=None and inclusive threshold 0.23 as the minimum-cost candidate: cost 226 (FP=126, FN=20), compared with cost 554 at the default 0.5 threshold. The threshold adds 77 false positives while reducing false negatives by 81 under the assumed cost ratio. Exact confusion counts are computed at each distinct inclusive score threshold. This differs slightly from the earlier KNN k=21 threshold cost (current 383 versus earlier 378, with the same reported threshold and FN); the updated routine counts FP/FN directly instead of reconstructing integer counts from rounded ROC rates.

### Comparison with the Python 3.14 rerun

Before regenerating final outputs, the earlier Python 3.14 rerun was copied to `results/python314_rerun/` (seven CSVs and 13 figures). Its validation fold sizes were 503/79, 499/77, 500/78, 504/80, and 508/82, rather than the pinned fold assignment above. The rerun used Python 3.14.7, pandas 3.0.5, NumPy 2.5.1, and scikit-learn 1.9.0. The Python/pandas/scikit-learn stack changed the grouped-CV assignments and predictions; the size and churn-count changes show why its model metrics and exploratory winner differed. It selected Random Forest depth=12 at about 0.2465 (cost 248), while the pinned run selects the frozen unlimited-depth forest at 0.23 (cost 226). The pinned run is the final reproducibility result; the archived output and prior log entries are retained as history, not silently replaced.

### Results and application verification

`generate_plots.py` completed under the pinned environment. It writes seven computed CSV tables and 13 non-empty PNG figures. CSV row counts were: model comparison 6, fold metrics 30, pooled OOF predictions 15,084 (6 × 2,514), tuning experiments 11, holdout scenarios 4, and feature-outlier summary 7; all contain zero missing table cells. Each figure was opened and its dimensions verified. Holdout plots use the original loaded artifact with the fixed threshold and are reporting-only; no holdout score was used to tune or select a model. The saved artifact, split JSON, and source CSV hashes remained unchanged.

The Streamlit server started with the pinned environment and returned HTTP 200 from `/_stcore/health`. The integrated browser loaded the actual form. Submitting the representative valid profile returned class-1 score 0.380 and “Flag for outreach”; clearing a required field and resubmitting showed the missing-input warning and removed the previous score. A negative numeric input was also rejected by the prediction helper. Streamlit `AppTest` independently ran the app script for both empty and valid forms with no app exceptions. The separate Playwright debug helper could not launch because its Chromium executable was not installed; no browser download was requested, and the integrated browser was used instead.

`evaluate_model.py` was deliberately not run because it rewrites the saved model artifact. The original model and threshold were tested directly and left unchanged.

### Submission gaps at the time of the earlier verification

- The repository contains a report outline and verified evidence, but not the complete instructor-required 6–10-page technical report.
- Fill in the contribution names and confirm Phase 1–5 ownership with the teammate; Git history alone does not establish personal authorship.
- The AI-assistance disclosure now names GitHub Copilot/Copilot SDK in VS Code and summarizes assistance; review it against the course's exact disclosure format and add any other tools used.
- Clarify source-field timing (especially tenure and `Charge Amount` code 10), operational costs, outreach capacity, and deployment population before making real-world claims.

## Submission review · 2026-12-10 · Python 3.12.10

The saved split covered all 3,150 rows once, with no identical ten-feature profile crossing either the partition boundary or any of the five fit/validation boundaries. Fold sizes and positive counts were (512,70), (502,80), (496,85), (501,91) and (503,70). The normalized source SHA-256 is 72a4a660cba4166bab4f0c24e930d5453d1917e208c9ce2ed16b841347350dd3. The eight installed versions matched requirements.txt and pip check passed.

**Threshold accounting.** Recomputed all 231 inclusive forest boundaries from the stored OOF scores. The default forest rule uses score > 0.50: TN=2069, FP=49, FN=101, TP=295, cost 554. At score ≥ 0.50 the counts are 2069,49,99,297 and cost 544. Two churners scored exactly 0.50. At score ≥ 0.23 the counts are 1992,126,20,376 and cost 226. The drop from the default decision is 328 illustrative units.

**Investigation of k=21.** Refit the scaled k=21 candidate on the saved training folds, with the experiment's single-thread limit. At the exact threshold 5/21, direct predictions gave TN=1880, FP=238, FN=29 and TP=367. Current cost is 238 + 5 × 29 = 383. Reconstructing counts from the historical roc_curve routine with drop_intermediate=False and rounding the rates on these same scores also yielded FP=238 and FN=29. This rules out ROC rounding alone on the current predictions. The earlier Phase 4 row of 378 with 29 misses implies 233 false positives. The older per-row k=21 scores are unavailable. The five-count difference is unresolved. Both records are retained.

**Reconciliation.** Checked every saved fold and pooled comparison metric against the 15,084 OOF predictions, row labels and validation assignments. Verified the seven IQR summaries and all four frozen-model robustness rows. The current tables contain 6 models, 30 model-folds, 15,084 predictions, 11 settings, 231 forest thresholds, 7 numerical fields and 4 holdout scenarios. The earlier Python 3.14 archive remains separate. Its re-fit holdout figures have historical status.

**Implementation and demonstration.** The evaluation command now loads the original model for reporting. Optional reproduction requires a new output filename. The CLI and plots share holdout scoring. Restored the SVM panel labels and improved count contrast on confusion matrices. The NumPy checker now reuses the shared fold generator and treats near-equal distances consistently when counting ties. Verification gave 512/512 matching class predictions, 82 near-equal boundary ties and 23 differing neighbor sets in this run. Neighbor order may depend on the runtime. The two confirmed app scores were 0.380 (flag) and 0.020 (no flag). A subsequent incomplete form cleared the score. The live Streamlit server returned HTTP 200 with body “ok”.

**Submission outputs.** Added the technical report in Markdown, Word and eight-page PDF, verified form examples, practical defense guide, requirements checklist and individual contribution statement. Six tests passed, including a real Streamlit form test. The team still needs to fill the student details and confirm personal contributions and any additional AI use. The report describes documented limitations in source timing, charge code 10, calibration, relative costs, capacity and generalizability.

## Final verification of the k=21 discrepancy

Using only the saved training rows, the pinned environment refitted the scaled k=21 candidate independently in each shared fold. The table counts predictions at the inclusive threshold 5/21. Every row at that boundary has exactly five churn votes among its 21 neighbors.

| Validation fold | TN | FP | FN | TP | Stayers exactly at cutoff | Churners exactly at cutoff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 380 | 62 | 7 | 63 | 5 | 4 |
| 2 | 374 | 48 | 6 | 74 | 6 | 3 |
| 3 | 371 | 40 | 7 | 78 | 6 | 4 |
| 4 | 370 | 40 | 5 | 86 | 4 | 3 |
| 5 | 385 | 48 | 4 | 66 | 17 | 3 |
| **Pooled** | **1880** | **238** | **29** | **367** | **38** | **17** |

The inclusive cost is 238 + 5 × 29 = **383**. The original implementation at commit `a9ee7f3` used `roc_curve(drop_intermediate=False)` with rounded rates. Applying that method to the same scores gives FP=238 and FN=29. Replacing the inclusive decision with a strict one drops 38 stayers and 17 churners from the queue, giving TN=1918, FP=200, FN=46, TP=350 and cost **430**. The historical record of cost **378** and FN=29 implies FP=233, TN=1885 and TP=367 using 2,118 stayers and 396 churners. Those historical counts are inferred. The missing historical per-row scores prevent identifying the affected records or establishing a cause. The current comparison OOF file stores the k=5 KNN. The k=21 aggregate appears in tuning_experiments.csv.

To reproduce the counts in memory, run the setup under “Five practical exercises” in defense_notes.md, then:

```python
scores = compare(candidates["KNN k=21, scaled"]).scores
for _, valid in folds:
    print(confusion_matrix(y[valid], scores[valid] >= 5/21, labels=[0, 1]))
```

## Submission verification

All nine tests passed in .venv312, including five original inference unit tests, the real Streamlit form test, two frozen-evaluation regression tests and a KNN tie regression. The NumPy checker returned 512/512 matching grouped-fold decisions. Both live-form test profiles returned the recorded scores (0.380 and 0.020). Recalculation from the baseline-comparison OOF CSV matched the 30 fold records, six pooled summaries and all 231 forest threshold rows. Reporting reproduced all four rows in holdout_robustness_metrics.csv.

Microsoft Word repaginated the DOCX to eight pages with five tables and three figures. The PDF rendered from the same Markdown was independently read back as eight pages, each containing text. Its figures appear on pages 4, 5 and 6. The final page includes the contribution and AI disclosure.

| Protected file | SHA-256 of file bytes before and after verification |
| --- | --- |
| churn_random_forest.joblib | `96e672eaa978e6949b4975d55ee31d23712a891e9d8f72c45e59044be148745a` |
| data/Customer Churn.csv | `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1` |
| data/split_indices.json | `bfe26208e75efb77a264f71ad0fd631285c70aa39f8a482e0963cad9d7ad34ad` |

The CSV hash above covers the physical file including its local line endings. The split JSON stores the separate normalized fingerprint used by the loader.

**Protected files.** Raw SHA-256 hashes on this Windows checkout (the CSV fingerprint above normalizes line endings):

| File | SHA-256 |
| --- | --- |
| data/Customer Churn.csv | 90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1 |
| data/split_indices.json | bfe26208e75efb77a264f71ad0fd631285c70aa39f8a482e0963cad9d7ad34ad |
| churn_random_forest.joblib | 96e672eaa978e6949b4975d55ee31d23712a891e9d8f72c45e59044be148745a |
