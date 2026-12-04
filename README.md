# Early-Stage-Diabetes-Risk-Prediction

Exploratory analysis and a classifier on questionnaire data about early diabetes symptoms.

> **Not a medical tool.** This is a learning exercise. Do not use it to assess anyone's health.

**Data:** [Early Stage Diabetes Risk Prediction on Kaggle](https://www.kaggle.com/datasets/abdelazizsami/early-stage-diabetes-risk-prediction/data), included as `diabetes_data_upload.csv`.

- 520 rows: 320 positive, 200 negative
- Age, gender and 14 yes/no symptoms
- No missing values
- **269 rows are exact repeats**; only 251 are distinct

## Run it

```bash
pip install -r requirements.txt
jupyter notebook main_eda.ipynb
```

## Results

XGBoost, 5-fold cross-validation, macro F1 averaged over 5 shuffles:

| Model | Random folds | Grouped folds |
|---|---|---|
| Three features (gender, polyuria, polydipsia) | 0.885 | 0.885 |
| All sixteen features | 0.972 | **0.912** |
| Rule: polyuria or polydipsia (no training) | 0.864 | |

- **Random folds overstate the full model**, because copies of a row land in both training and testing. Grouped folds keep copies together and are the better estimate.
- The three-feature model has only eight possible inputs, so duplicates make little difference to it. It is only slightly better than the simple rule.

## Limitations

- The data is small, and the repeats are unexplained.
- About 62% of rows are positive, far above the rate in the general population, so predicted risks would not carry over.
- Symptoms are yes/no answers with no measure of severity or timing. The data does not show how early they appeared.
- No tuning and no test on data from another source.

## Changes from the earlier notebook

- Cross-validation, grouped by identical rows, replaces a single random split (previously F1 0.917 with three features).
- The classifier was set to three classes; the data has two.
- Removed a failing feature importance cell and fixed the t-SNE labels.
