# Iranian Churn data dictionary

The local file, `data/Customer Churn.csv`, contains 3,150 customer records from an Iranian telecom company. UCI describes the predictors as first-nine-month data and the target as the customer's state at the end of month 12. The dataset is licensed under CC BY 4.0. [UCI Iranian Churn](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset) · [Dataset DOI](https://doi.org/10.24432/C5JW3Z)

The table preserves the local headers, including doubled spaces. Inclusion assumes the source's nine-month observation window. Each timing condition describes what would need to be true at scoring time. The grouped CV results use all ten retained source inputs before encoding.

| CSV header | Feature type and meaning | Phase 2 decision and availability |
| --- | --- | --- |
| `Call  Failure` | Count of call failures | Include. Count failures logged through month 9. |
| `Complains` | Binary complaint flag (0 = no, 1 = yes) | Include. Use complaints logged by month 9. |
| `Subscription  Length` | Tenure in months | Include. Compute tenure as of month 9 using the subscription start date. Confirm the archived field uses that cutoff before deployment. |
| `Charge  Amount` | Ordinal charge band, with 0 lowest. UCI lists 9 as highest. | Include as an ordered numeric input. Training data also contains code 10, whose meaning needs verification. Use charges recorded through month 9. |
| `Seconds of Use` | Total call time in seconds | Include. Sum usage through month 9. |
| `Frequency of use` | Call count | Include. Count calls through month 9. |
| `Frequency of SMS` | Text message count | Include. Count messages through month 9. |
| `Distinct Called Numbers` | Count of distinct calling activity. The header suggests unique numbers and UCI describes distinct phone calls. | Include. The exact counting rule is unspecified. Derive using records through month 9. |
| `Age Group` | Ordered age group from 1 (younger) to 5 (older). Band boundaries are unspecified. | Include and one-hot encode. Use the group recorded or derived by month 9. |
| `Tariff Plan` | Plan category (1 = pay as you go, 2 = contractual) | Include. Use the plan known at the month-9 cutoff. |
| `Status` | Account status (1 = active, 2 = non-active) | Exclude. The exact snapshot and status rule are unclear. Late inactivity or an outcome-derived status could leak churn. |
| `Age` | Numeric age field. UCI does not separately specify its unit or coding. | Exclude. Training rows show a one-to-one correspondence with `Age Group`. |
| `Customer Value` | Numeric calculated customer value. Formula and units are unspecified. | Exclude pending confirmation that all inputs are available by month 9. |
| `Churn` | Binary outcome (0 = stayed, 1 = left) at month 12. The operational churn rule is unspecified. | Target. It becomes available after the three-month prediction window. |
