# Diabetes Diagnosis ML Project

A supervised machine learning model trained to predict diabetes risk from
patient health indicators, with a focus on interpretability.

> **Note on data:** This project uses the **Pima Indians Diabetes dataset**,
> a well-known, publicly available benchmark dataset (originally from the
> National Institute of Diabetes and Digestive and Kidney Diseases). It
> contains health measurements for 768 female patients of Pima Indian
> heritage, age 21+. This is real, widely-used data — not synthetic — though
> it's a standard teaching/benchmark dataset, not a live clinical system.
> Source: [jbrownlee/Datasets on GitHub](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv).

## 1. The ML problem

Given a patient's health measurements, predict whether they have diabetes.
This is a **binary classification** problem.

## 2. Target variable

`outcome` — a binary label (1 = diabetic, 0 = not diabetic), as originally
recorded in the dataset.

## 3. Evaluation metric

**F1 score** was chosen as the primary metric (with accuracy, precision,
recall, and ROC-AUC also reported). In a diagnostic context, missing an
actual diabetes case (false negative) is generally more costly than a false
alarm (false positive) — so recall matters a lot here, and F1 balances that
against precision rather than optimizing accuracy alone, which would be
misleading on this dataset (65% of patients are non-diabetic, so a model
that never predicts diabetes still scores 65% accuracy while being useless).

## 4. Baseline model

Two baselines were built for comparison:

- **Naive baseline** — always predicts the majority class (no diabetes).
  Scores 0 on precision/recall/F1 because it never predicts the positive
  class — this is the floor a real model needs to beat.
- **Logistic Regression** — the actual baseline model, chosen specifically
  for interpretability: its coefficients can be read directly as "this
  factor raises or lowers risk," which fits the assignment's focus.
  Features used: `pregnancies`, `glucose`, `blood_pressure`,
  `skin_thickness`, `insulin`, `bmi`, `diabetes_pedigree`, `age`.

**Data cleaning note:** this dataset has a known quirk — physiologically
impossible zero values (e.g. 0 blood pressure, 0 BMI) are used as a
missing-data placeholder. Up to 48.7% of `insulin` values were affected.
These were replaced with the column median rather than trained on silently.
See `prepare_data.py`.

Data was split 75/25 into train/test, stratified by outcome, and features
were standardized before training (logistic regression is scale-sensitive).

## 5. Evaluation results

| Metric | Naive baseline | Logistic Regression |
|---|---|---|
| Accuracy | 0.651 | **0.729** |
| Precision | 0.000 | **0.636** |
| Recall | 0.000 | **0.522** |
| F1 score | 0.000 | **0.574** |
| ROC-AUC | — | **0.824** |

The model clearly beats the naive baseline and achieves a strong ROC-AUC
(0.824), meaning it separates diabetic from non-diabetic patients well
across thresholds. Recall (0.522) is the weakest spot — it currently misses
about half of actual diabetes cases, which matters most in a diagnostic
setting and would be the first thing to improve before any real use.

**Confusion matrix** (test set, n=192):

|  | Predicted: No diabetes | Predicted: Diabetes |
|---|---|---|
| **Actual: No diabetes** | 105 | 20 |
| **Actual: Diabetes** | 32 | 35 |

See `confusion_matrix.png`.

**Feature importance** (standardized coefficients — the core interpretability result):

| Feature | Coefficient | Effect |
|---|---|---|
| `glucose` | +1.161 | Strongest predictor — higher glucose sharply raises predicted risk |
| `bmi` | +0.724 | Higher BMI raises predicted risk |
| `pregnancies` | +0.440 | More pregnancies raises predicted risk |
| `diabetes_pedigree` | +0.212 | Stronger family history raises predicted risk |
| `age` | +0.126 | Older age slightly raises predicted risk |
| `skin_thickness` | −0.058 | Negligible effect |
| `blood_pressure` | −0.057 | Negligible effect |
| `insulin` | −0.031 | Negligible effect (also the most imputed feature, so weak signal here is expected) |

This matches clinical intuition — glucose level is well known as the single
strongest indicator of diabetes — which is a good sanity check that the
model learned something real rather than a spurious pattern. See
`feature_importance.png`.

## 6. Documentation & next steps

Honest limitations of this baseline:

- Trained on a public benchmark dataset from a specific demographic group
  (female, Pima heritage, age 21+) — it would not generalize to a broader
  population without retraining on more representative data.
- Recall of 0.522 is the main weakness for a diagnostic use case; a next
  iteration should explore adjusting the classification threshold to favor
  recall, since missing a true positive is costlier here than a false alarm.
- Nearly half of `insulin` values were imputed (originally recorded as 0),
  which likely explains why it shows almost no predictive signal — a real
  next step would be sourcing a dataset with more complete lab values.
- Only logistic regression was tried, kept deliberately simple for
  interpretability. A tree-based model might score higher but would trade
  away the clean "coefficient = effect size" readability.

## Files in this project

- `prepare_data.py` — downloads and cleans the dataset
- `diabetes_raw.csv` / `diabetes_clean.csv` — raw and cleaned data
- `train_model.py` — trains and evaluates the model
- `confusion_matrix.png`, `feature_importance.png` — visual results
- `README.md` — this write-up
