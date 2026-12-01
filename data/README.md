# Data

## Source file

`Churn_Modelling.csv` — 10,000 bank customers, 14 columns.

Place the file in `data/raw/`. It is listed in `.gitignore`, so it is
not committed to version control.

## Columns

| Column | Description |
| --- | --- |
| RowNumber | Row index |
| CustomerId | Customer identifier |
| Surname | Customer surname |
| CreditScore | Credit score (350–850) |
| Geography | France, Germany or Spain |
| Gender | Female or Male |
| Age | Age in years |
| Tenure | Years with the bank |
| Balance | Account balance |
| NumOfProducts | Number of bank products held |
| HasCrCard | Has a credit card (1/0) |
| IsActiveMember | Active member (1/0) |
| EstimatedSalary | Estimated annual salary |
| Exited | Target: left the bank (1) or stayed (0) |

## Notes

- There are no missing values in this file.
- 2,037 customers (20.37%) left the bank, so the target is imbalanced.
- `RowNumber`, `CustomerId` and `Surname` identify a customer rather
  than describing them, so they are dropped before modelling
  (see `src/preprocessing.py`).
