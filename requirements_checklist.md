# Submission requirements and evidence

**Official specification status (confirmed 2026-12-16):** The instructor specification now replaces the earlier unconfirmed brief. The matrix below was checked against source code, saved experiment outputs and pinned-environment execution.

| Official requirement | Compliance | Exact evidence |
| --- | --- | --- |
| Maximum two students per group | PASS | `contribution_statement.md` confirms Raya Barakat (12217279) and Insherah Dwikat (12217332) and records their confirmed contribution areas. Personal defense understanding still requires student confirmation. |
| Real binary decision-support system with defined decision, intended user and error costs | PASS | `technical_report.md` §1 defines month-9 retention outreach and §7 uses FP + 5 × FN. [churn_prediction.py](churn_prediction.py) applies the inclusive 0.23 decision. |
| Real dataset with at least 2,000 records and 10 meaningful inputs | PASS | `data/Customer Churn.csv` has 3,150 rows; `data_dictionary.md` documents ten retained inputs and three exclusions. |
| Missing values, outliers, class imbalance and leakage | PASS | `compare_models.py:83-103` audits missing cells, IQR outliers and class counts; `data_dictionary.md` and `compare_models.py:34-67` address exclusions and profile leakage. |
| Fixed stratified or justified grouped/time holdout | PASS | `split_dataset.py:30-75` and `data/split_indices.json` fix a 2,514/636 stratified grouped split with seed 42 and no shared profiles. |
| Preprocessing and feature selection fitted only on training folds | PASS | `compare_models.py:106-129,168-205` and `model_selection.py:62-69,104-128` fit the pipeline per CV fit partition. |
| Test set untouched until final evaluation | WARNING | The fixed holdout was preserved during model/threshold selection, but `experiment_log.md` and `technical_report.md` §8 confirm it was later evaluated for robustness/reporting and is not untouched. No evidence here assigns a later holdout use to model selection. |
| At least five listed classifiers plus a simple baseline | PASS | `compare_models.py:131-140` implements Dummy, KNN, Logistic Regression, Decision Tree, Random Forest and RBF SVM. Execution produced six comparison rows. |
| NumPy scratch KNN or Gini scratch decision tree, plus library verification | PASS | `knn.py:6-55` implements NumPy KNN. `verify_knn.py` matched library predictions 512/512 on grouped fold 1 and hand examples. |
| Functional app with inputs, predictions, supported confidence and honest limitations | PASS | `churn_app.py:155-236` and `churn_prediction.py:20-95` provide inputs, class-1 score and inclusive decision. The score is explicitly uncalibrated. Pinned run returned HTTP 200; 12 tests passed. |
| Controlled experiment: raw vs scaled distance features | PASS | `model_selection.py:73-91`; rerun F1 0.414 unscaled vs 0.793 scaled at k=5. |
| Controlled experiment: all features vs subset/PCA | PASS | `model_selection.py:26-60,73-91`; ten vs six inputs gave validation F1 0.793 vs 0.749. |
| Controlled experiment: hyperparameters/CV and under/overfitting | PASS | `model_selection.py:104-128,145-176`; forest depth 3 0.531/0.520 fit/validation F1 and unlimited depth 0.964/0.793 demonstrate capacity effects; k=1 gave 0.955/0.784. |
| Controlled experiment: precision, recall, F1, ROC-AUC, confusion matrices and CV threshold cost | PASS | `compare_models.py:153-166,168-227`, `model_selection.py:131-143`, `results/fold_metrics.csv`, `results/model_comparison.csv`, and `results/threshold_cost.csv`. |
| Controlled experiment: missingness, noise and distribution shift robustness | PASS | `evaluate_model.py:20-69` implements 10% missing, 10%-of-SD noise and reduced voice use. Execution: clean F1 0.886, missing 0.815, noise 0.836, voice shift 0.584. |
| Original dataset/stable source link | PASS | `data/Customer Churn.csv` and UCI DOI 10.24432/C5JW3Z in `technical_report.md` and `README.md`. |
| Data dictionary | PASS | `data_dictionary.md`. |
| Preprocessing pipeline | PASS | `compare_models.py:106-129` and `model_selection.py:62-69`. |
| Reproducible code, dependencies and fixed seeds | PASS | `requirements.txt`, `split_dataset.py:12-22`, seed 42, fixed split JSON and pinned Python 3.12.10 execution. |
| Technical report 6–10 pages | PASS | `technical_report.pdf` is exactly eight pages under the pinned verification. |
| Working application | PASS | Streamlit run returned HTTP 200 and `tests/test_streamlit_app.py` passed both demo profiles and incomplete-form behavior. |
| Experiment log with unsuccessful trials | PASS | `experiment_log.md` documents split, runtime, setup, k=21 and earlier failed attempts. |
| Git history | PASS | Git log contains the project commits and authorship history. |
| Individual contribution statement | PASS | `contribution_statement.md` lists confirmed names, IDs and contribution areas. Raya has 7 Git commits across refs (4 substantive, 3 merge). Insherah has 14 (4 substantive, 10 automated checkpoints), not contribution percentages. |
| AI assistance disclosure | PASS | `contribution_statement.md` and the final report disclose GitHub Copilot/Copilot SDK and ChatGPT/Codex. Course-policy review remains the students' responsibility. |

## Pinned-environment execution evidence

- `python -m pip check`: No broken requirements.
- `python -m unittest discover -s tests -v`: 12 tests passed.
- `python verify_knn.py`: hand and grouped comparisons passed; 512/512 grouped labels matched. 37/512 neighbor sets differed on tied cutoff distances, without changing labels in this fold.
- `python evaluate_model.py`: reproduced clean/missing/noise/reduced-voice holdout counts and scores.
- `python compare_models.py`: reproduced six classifiers and 15,084 OOF predictions.
- `python model_selection.py`: reproduced the 11-candidate tuning table and threshold search.
- `python generate_plots.py`: regenerated the computed tables and report figures.
- Streamlit: HTTP 200 at `/_stcore/health`.
- PDF: eight pages.

This map uses the course requirements recorded in the project materials and the completion request. A separate original instructor brief was unavailable for a line-by-line audit. Current scientific results use Python 3.12.10 and scikit-learn 1.6.1. Model and threshold choices use training-partition validation.

| Requirement | Implementation or experiment | Verified evidence | Status and limitation |
| --- | --- | --- | --- |
| Real binary decision support | churn_app.py main, technical_report.md §1 | Month-9 inputs identify month-12 churn risk for retention staff | Verified. Intervention benefit unknown. |
| Documented dataset, ≥2,000 rows and ≥10 meaningful inputs | data_dictionary.md, split_dataset.py FEATURES, data/Customer Churn.csv | UCI Iranian Churn, DOI 10.24432/C5JW3Z, 3,150 × 14 source table, ten retained inputs | Verified. Single operator. |
| Missingness, outliers and imbalance | compare_models.py audit_training_rows, generate_plots.py plot_feature_distributions | Zero missing training cells, 396/2,514 churners, seven IQR summaries in results/training_feature_outliers.csv | Verified. Outlier flags retained. |
| Leakage investigation | data_dictionary.md, compare_models.py load_saved_partitions and make_grouped_folds | Three excluded fields, 258 extra repeated training rows, 17 conflicting profiles | Verified. Customer identity and exact measurement dates unavailable. |
| Fixed justified holdout | split_dataset.py main, data/split_indices.json | 2,514 train / 636 holdout, all rows assigned once, zero shared profiles, saved CSV fingerprint | Verified. Grouping approximates stratification. |
| Train-only preprocessing and selection | compare_models.py make_preprocessor, model_selection.py make_candidate and evaluate_candidate | Fresh fitted imputer, scaler, encoder and optional selector per fold, zero profile overlap at all five fit/validation boundaries | Verified. Selector learns with fit labels only. |
| Five classifiers and a baseline | compare_models.py classifiers/evaluate_classifiers | 6 comparison rows, 30 fold records and 15,084 OOF predictions in results/ | Verified. Identical shared folds. |
| NumPy algorithm | knn.py KNNClassifier | Euclidean distance, stable neighbor selection, uniform vote, smallest-label vote tie | Verified. Brute-force search. |
| Library comparison | verify_knn.py verify_by_hand and verify_grouped_fold | Hand classifications and 512/512 matching real-fold labels at k=5 | Verified for tested inputs. Neighbor sets can differ at ties. |
| Raw vs scaled distance features | model_selection.py candidate_pipelines | k=5 validation fold-mean F1 0.414 raw, 0.793 scaled | Verified. Other pipeline steps fixed. |
| All inputs vs selected subset | model_selection.py SelectInputGroups | 10 versus 6 inputs, k=5 validation fold-mean F1 0.793 versus 0.749 | Verified. This trial used grouped ANOVA selection. |
| Hyperparameter tuning using CV | model_selection.py run_candidate_experiments | Five k values, four forest depths, eleven total configurations including ablations in results/tuning_experiments.csv | Verified. Finite grid. |
| Underfitting and overfitting | model_selection.py evaluate_candidate, forest-depth and k figures | Forest depth 3 fit/validation F1 0.531/0.520, unlimited 0.964/0.793, k=1 0.955/0.784 | Verified. Deepest forest still improved validation F1 on this grid. |
| Precision, recall, F1, AUC and confusion matrices | compare_models.py binary_metrics and positive_class_scores, generate_plots.py plot_model_comparison | Recalculated pooled and fold results from OOF scores, SVM uses decision margin, six labeled confusion panels | Verified. Default classifier decisions differ from optimized threshold decisions. |
| Cost-sensitive validation threshold | model_selection.py find_threshold, results/threshold_cost.csv | FP + 5 × FN, forest default 554, inclusive 0.50 costs 544, inclusive 0.23 costs 226 | Verified. Costs illustrative, selection reuses OOF rows. |
| Robustness to missingness, noise and shift | evaluate_model.py holdout_results, results/holdout_robustness_metrics.csv | Original artifact: clean F1 0.886, missing 0.815, noise 0.836, reduced voice 0.584 | Verified for deterministic reporting simulations on previously evaluated holdout. |
| Working interface and verified examples | churn_app.py, churn_prediction.py, tests/test_streamlit_app.py, demo_examples.md | Real form returned 0.380 flagged and 0.020 unflagged. Incomplete submission cleared the prior score. Server health HTTP 200. | Verified. Complete form required, scores uncalibrated. |
| Reproducibility, fixed seeds and data source | README.md, requirements.txt, split_dataset.py, original joblib | Seed 42, eight matching pins, pip check passed, protected-file hashes in experiment_log.md | Verified in existing environment. Python 3.14 archive retained separately. |
| Experiment log including unsuccessful trials | experiment_log.md, results/python314_rerun/ | Superseded row split, raw/selected KNN, incompatible runtime and unresolved historical k=21 difference | Verified. Historical per-row k=21 scores unavailable. |
| Academic report and page limit | technical_report.md, technical_report.docx and technical_report.pdf | The PDF has eight pages, five tables and three figures. Its rendered pages were inspected. | The official page limit is unverified; the edited Word layout could not be visually inspected in this session. |
| Git history and individual contributions | Git history, contribution_statement.md | Three scoped commits credited to the recorded author; later AI-assisted changes documented separately | Git evidence verified. Students must confirm personal contributions and IDs. |
| Honest AI disclosure | contribution_statement.md, technical_report.md final section | GitHub Copilot and OpenAI ChatGPT/Codex work described | Documented. Students must confirm any additional use. |
| Individual practical defense | defense_notes.md, demo_examples.md | Code, configuration, dataset, CSV, figure and document guide, 32 answered questions, six worked examples and five training-only exercises | Materials complete. Each student must rehearse personally. |
| Frozen evaluation and optional separate fit | evaluate_model.py, tests/test_evaluate_model.py | Default reporting reproduced all four rows from the saved CSV with fitting and serialization disabled. Explicit fit produced a loadable copy with scoring disabled and rejected occupied paths. | Verified. Dataset, split and original artifact hashes matched before and after testing. |
| Runnable commands and repository hygiene | README.md, .gitignore | Explicit .venv312 Streamlit command. Git ignore checks matched environments, IDE files, temporary files, local secrets and the Modernize runtime directory. | Verified. Local extension files retained on disk. |
| Exact k=21 error accounting | experiment_log.md final verification, technical_report.md §7 | Fold matrices sum to TN=1880, FP=238, FN=29, TP=367 at 5/21. Historical cost and misses imply 1885, 233, 29, 367. | Reproduced cost 383. Historical row-level cause unresolved. |
| Focused regression and integration tests | tests/test_evaluate_model.py, tests/test_verify_knn.py, tests/test_churn_prediction.py, tests/test_streamlit_app.py, verify_knn.py | All 12 tests passed in Python 3.12.10; NumPy matched scikit-learn on the hand examples and all 512 grouped validation labels. | Verified. The KNN regression rejects an incorrect vote even at a tied cutoff. |

The official specification is now confirmed. The technical report maps the work to CRISP-DM and remains an eight-page PDF. `compare_models.py` and `evaluate_model.py` display accuracy calculated from confusion counts alongside the required metrics. Plot generation uses a non-interactive backend so it can run without Tcl/Tk.

The Word document was checked structurally with `python-docx`: the team names, university IDs and AI disclosure are present. A visual Word render is not available in this environment, so final pagination and visual overflow remain a manual submission check.

Scientific and implementation findings:

- **No new model change is justified by this audit.** The frozen 100-tree forest and 0.23 threshold are explicitly reporting/deployment artifacts, not newly selected by the later holdout.
- **Holdout status is WARNING.** It is fixed and was not used for the cross-validation model/threshold choice, but it has subsequently been scored and is no longer an untouched final test.
- **Threshold-selection optimism remains.** The 0.23 rule is chosen by reused training-partition OOF scores, so it is a validation-selected operating point rather than an unbiased holdout estimate.
- **k=21 history remains unresolved.** Current refitting gives cost 383 and FP=238/FN=29; the older log's cost 378/233 false positives conflicts. The unresolved historical row-level scores are retained and disclosed.
- **Robustness is limited to deterministic simulations.** Missingness, Gaussian noise and reduced voice use are not evidence of real distribution drift or intervention effect.
- **Calibration is unverified.** The app score is a class score, not a calibrated probability.
