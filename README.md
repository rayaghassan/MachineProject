# Customer Churn Prediction

## Team

- Raya Barakat — University ID: 12217279
- Insherah Dwikat — University ID: 12217332

## Objective

This semester project builds a machine-learning decision-support prototype for prioritizing telecom customer-retention outreach. It predicts the binary `Churn` outcome and flags a customer when the model score reaches the selected threshold. A flag is only an aid for a human outreach decision, not a guarantee that a customer will leave.

## Official instructor specification

The official specification has now confirmed: at most two students; a real binary decision-support system with an intended user and error costs; a documented dataset of at least 2,000 records and 10 meaningful inputs; missing-value, outlier, imbalance and leakage checks; a fixed stratified or justified grouped holdout; training-fold-only preprocessing and selection; comparison of at least five listed classifiers against a baseline; NumPy from-scratch KNN or Gini tree verification; a working application; five controlled experiment areas; and the listed reproducibility/report/delivery artifacts.

The detailed PASS/WARNING/UNVERIFIED map is in [requirements_checklist.md](requirements_checklist.md). As of the 2026-12-16 pinned-environment verification, 12 unit/integration tests passed, NumPy KNN matched the library implementation on 512/512 grouped validation predictions, `pip check` found no broken dependencies, and the Streamlit server returned HTTP 200. The PDF report has eight pages.

The 636-row holdout is fixed but is no longer an untouched test. It was preserved during model and threshold selection, then evaluated later for reporting and robustness. [evaluate_model.py](evaluate_model.py) still prohibits holdout scoring in normal reporting and only reports from the frozen artifact; [experiment_log.md](experiment_log.md) records the historical evaluation timeline and unresolved k=21 discrepancy.

## Dataset and method

The project uses the Iranian Churn dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset), DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), licensed CC BY 4.0. It has 3,150 records; ten retained input features are documented in [data_dictionary.md](data_dictionary.md). The working assumption is that those predictors describe the first nine months and churn is observed at month 12. Several source-field timing definitions remain unverified.

The saved split groups identical ten-feature profiles so they cannot cross the train/holdout boundary. Five-fold `StratifiedGroupKFold` uses the training partition only. Imputation, scaling, one-hot encoding, and the optional feature selector are inside scikit-learn pipelines and fit separately within each training fold.

The final recorded configuration is a 100-tree, unlimited-depth Random Forest with `random_state=42`. Its class-1 `predict_proba` score is compared inclusively against **0.23**. The assumed error costs are 1 for an unnecessary outreach (false positive) and 5 for a missed churner (false negative). These are illustrative weights, not measured business costs. The score is **uncalibrated** and should not be read as a guaranteed real-world probability.

The report follows CRISP-DM: business understanding (section 1), data understanding (section 2), data preparation (section 3), modeling (sections 4–5), evaluation (sections 6–8), and deployment and limitations (section 9). The stages are iterative; the interface is a prototype, not evidence of an operational deployment.

## Files

| Path | Purpose |
| --- | --- |
| `data/Customer Churn.csv` | Source dataset |
| `data/split_indices.json` | Fingerprinted, grouped train/holdout row indices |
| `data_dictionary.md` | Feature meanings, timing assumptions, and exclusions |
| `split_dataset.py` | Deterministic grouped split generation |
| `compare_models.py` | Training audit, shared grouped folds, pooled OOF predictions and metrics |
| `knn.py`, `verify_knn.py` | NumPy KNN implementation and comparison with scikit-learn |
| `model_selection.py` | Scaling, feature-subset, KNN, forest-depth, and threshold experiments |
| `evaluate_model.py` | Frozen-artifact reporting and optional training to a new file |
| `churn_prediction.py`, `churn_app.py` | Input validation, inference, and Streamlit interface |
| `generate_plots.py` | Recompute validation/reporting evidence and save figures |
| `results/` | Computed CSV tables and report figures |
| `experiment_log.md` | Earlier trials, unsuccessful setup attempts, and current rerun notes |
| `report_outline.md` | Report structure and verified evidence |
| `contribution_statement_template.md` | Blank template; the project-specific statement is linked below |

## Environment and reproduction

Use **Python 3.12** with the pinned packages. The selected VS Code environment for this workspace is `.venv312` (Python 3.12.10), and the original saved model artifact was verified to load with scikit-learn 1.6.1. The artifact is not portable across arbitrary scikit-learn versions: a separate Python 3.14/scikit-learn 1.9 environment could not load its internal `_RemainderColsList` class.

From a fresh clone, open PowerShell in the repository root. On Windows with Python 3.12 registered, create the environment once. If the launcher is unavailable, substitute the full path to the installed Python 3.12 executable. In the existing workspace skip setup.

~~~powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
~~~

Launch the app using the environment that contains the dependencies. Enter either profile in demo_examples.md and press **Analyze Customer**.

~~~powershell
& '.venv312\Scripts\python.exe' -m streamlit run churn_app.py
~~~

Check the environment, tests, NumPy KNN and previously evaluated holdout from the repository root.

~~~powershell
.\.venv312\Scripts\python.exe -m pip check
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
.\.venv312\Scripts\python.exe verify_knn.py
.\.venv312\Scripts\python.exe evaluate_model.py
~~~

The evaluation command loads the original artifact and reports four holdout scenarios at its saved threshold, including accuracy alongside precision, recall, F1 and AUC. The comparison command reports pooled validation accuracy as well. To fit the recorded configuration on the training partition alone, use a new filename. An existing destination is refused.

```powershell
& '.venv312\Scripts\python.exe' evaluate_model.py --fit-copy churn_reproduction.joblib
```

To regenerate all seven tables and thirteen figures, run the following once in the pinned environment. It includes the classifier comparison and candidate search. Running compare_models.py or model_selection.py individually also prints their diagnostics.

~~~powershell
.\.venv312\Scripts\python.exe generate_plots.py
~~~

Use the supplied CSV, split JSON and fitted joblib. Running split_dataset.py rewrites the saved indices and is unnecessary for reproducing the analysis. The holdout has already been evaluated. Use training-partition validation for exercises and model choices.

## Submission materials

- [Eight-page report (PDF)](technical_report.pdf) · [Editable Word edition](technical_report.docx) · [Markdown source](technical_report.md)
- [Requirements and supporting evidence](requirements_checklist.md)
- [Verified app examples](demo_examples.md) · [Individual practical defense](defense_notes.md)
- [Contribution statement and AI disclosure](contribution_statement.md) — complete the student details and confirm attribution before handing in.

Before submitting, visually check the final Word document: this review inspected all PDF pages but could not render the edited Word file. The instructor's original brief was unavailable, so confirm its page limit and other submission rules.

## Current reporting outputs

The experiment records and generated outputs keep fold-averaged validation results separate from pooled out-of-fold results. See `results/model_comparison.csv`, `results/fold_metrics.csv`, and `results/oof_predictions.csv`. Figures are under `results/figures/`; the holdout confusion and robustness plots use the frozen artifact and are reporting-only, not evidence that the holdout remains unseen. `results/python314_rerun/` preserves the earlier, non-pinned Python 3.14 tables and figures for comparison.

## Limitations

- One regional dataset is not evidence of performance in another operator, time period, or population.
- The source does not establish exact availability cutoffs for every retained feature; `Charge Amount` code 10 is undocumented.
- Repeated input profiles have conflicting churn labels, and no customer identifier is supplied.
- The cost ratio is hypothetical; outreach capacity, intervention effectiveness, calibration, fairness, and drift have not been established.
- Missingness, noise, and reduced voice use were simulated scenarios, not a substitute for prospective validation.
- High accuracy alone does not establish deployment reliability; use human review and validate on appropriately timed, representative data before operational use.

## References

- UCI Machine Learning Repository, [Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset), DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z).
- scikit-learn documentation, [Pipeline and composite estimators](https://scikit-learn.org/stable/modules/compose.html) and [model persistence](https://scikit-learn.org/stable/model_persistence.html).
