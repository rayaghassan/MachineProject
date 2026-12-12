# Two live outreach decisions

Run the Streamlit application from the project root, enter a column below and press **Analyze Customer**. Both columns were submitted to the real form with the original saved pipeline in Python 3.12.10. A is the representative input from the inference tests. B is training-partition position 0 (zero-based). These examples demonstrate the interface and carry no claim of independent predictive accuracy.

| Form input | A · Flagged | B · No flag |
| --- | ---: | ---: |
| Failed calls | 2 | 0 |
| Total call time (seconds) | 400 | 318 |
| Total calls | 30 | 5 |
| Text messages sent | 15 | 7 |
| Distinct calling activity | 8 | 4 |
| Subscription length (months) | 12 | 39 |
| Charge band | 5 | 0 |
| Complaint recorded | No (0) | No (0) |
| Age group | 3 | 2 |
| Tariff plan | Pay as you go (1) | Pay as you go (1) |
| Displayed class-1 score | **0.380** | **0.020** |
| Expected recommendation | **Flag for outreach** | **No outreach flag** |

For A the comparison is `0.380 >= 0.23`, so the analyst sees a flag. For B it is `0.020 >= 0.23`, which is false. Both use the class-1 column from the frozen forest's `predict_proba`. The model score is uncalibrated. The threshold minimizes training-partition validation cost under the illustrative assumption that a missed churner costs five times an unnecessary flag. A retention analyst makes the actual outreach decision.

To reproduce both submissions and the incomplete-form check, run the following from the repository root.

```powershell
& '.venv312\Scripts\python.exe' -m unittest discover -s tests -p test_streamlit_app.py -v
```
