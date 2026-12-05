# titanic-survival-ml-pipeline
End-to-end ML pipeline predicting Titanic survival: raw data to model, with error analysis and a write-up of assumptions and limits.
# Titanic Survival Prediction: End-to-End ML Pipeline

A runnable machine learning pipeline that goes from raw data to prediction, with error analysis and a write-up of assumptions and limits. Built as a capstone project.

## Problem

Predict whether a Titanic passenger survived (binary classification) from passenger details such as class, sex, age, fare and family size.

## How to run

```bash
pip install -r requirements.txt
python titanic_pipeline.py train
python titanic_pipeline.py predict --input data/raw/titanic.csv
```

- The first `train` run downloads the dataset from OpenML and caches it to `data/raw/titanic.csv`.
- `train` writes the model, metrics and error analysis to `outputs/`.
- `predict` reads raw rows from a CSV and writes `outputs/predictions.csv`.

## Project structure

```
titanic_pipeline.py   # the full pipeline
requirements.txt
data/raw/             # raw data (created on first run)
outputs/              # model.joblib, metrics.json, errors.csv, predictions.csv
```

## What the pipeline does

1. **Load raw data** and drop leaky columns.
2. **Feature engineering:** title extracted from name, family size, cabin deck.
3. **Preprocessing:** median/most-frequent imputation, scaling and one-hot encoding, all inside a scikit-learn `Pipeline` so there is no train/test leakage.
4. **Model selection:** logistic regression vs. gradient boosting, compared with 5-fold cross-validation (ROC-AUC).
5. **Evaluation** on a held-out 20% test set.
6. **Error analysis** on misclassified passengers.

## Decisions

- **Dropped `boat` and `body`:** they are recorded after the outcome, so they leak the answer.
- **Simple baselines first:** two standard models, chosen by cross-validation, rather than heavy tuning.
- **Stratified split with a fixed seed** for reproducibility.
- **Threshold of 0.5**, since classes are only moderately imbalanced.

## Results

| Metric | Value |
|---|---|
| Chosen model | _fill in_ |
| Accuracy | _fill in_ |
| F1 | _fill in_ |
| ROC-AUC | _fill in_ |
| Majority-class baseline accuracy | _fill in_ |

## Error analysis

Misclassified test rows are saved to `outputs/errors.csv`, sorted by model confidence.

Key findings:

- _Which groups have the highest error rate (by sex, class, age group)?_
- _What do the most confident mistakes have in common?_
- _What might fix them (more features, more data), and what is not fixable?_

## Assumptions and limits

- Assumes the 1912 patterns in this dataset (class, sex, age) are the signal being learned. The model says nothing about survival in other disasters.
- Small dataset (about 1,300 rows), so metrics vary with the split; no confidence intervals beyond the CV spread.
- Missing age and cabin values are imputed, which adds noise.
- Passenger names are used only to extract titles.
- Not intended for any real decision-making.

## Possible next steps

- Hyperparameter tuning and repeated cross-validation
- Probability calibration
- Per-group fairness checks
