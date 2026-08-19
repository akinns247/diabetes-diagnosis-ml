"""
Loads the Pima Indians Diabetes dataset — a well-known, publicly available
benchmark dataset (originally from the National Institute of Diabetes and
Digestive and Kidney Diseases). All patients here are female, age 21+, of
Pima Indian heritage. This is real, widely-used data, not synthetic.

Source: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
"""

import pandas as pd

COLUMNS = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree", "age", "outcome",
]

df = pd.read_csv("diabetes_raw.csv", header=None, names=COLUMNS)

# Known data quality issue with this dataset: 0 is used as a missing-value
# placeholder for physiologically impossible zeros (you can't have 0 blood
# pressure or 0 BMI while alive). Documenting and handling this honestly
# rather than training on it silently.
ZERO_AS_MISSING = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]

print("Rows with impossible zero values (treated as missing):")
for col in ZERO_AS_MISSING:
    n_zero = (df[col] == 0).sum()
    print(f"  {col}: {n_zero} ({n_zero/len(df):.1%})")

# Replace zeros with NaN, then impute with the median (simple, transparent approach for a baseline)
for col in ZERO_AS_MISSING:
    df[col] = df[col].replace(0, pd.NA)
    df[col] = pd.to_numeric(df[col])
    df[col] = df[col].fillna(df[col].median())

df.to_csv("diabetes_clean.csv", index=False)
print(f"\nSaved cleaned dataset: {len(df)} rows, {df['outcome'].mean():.1%} positive (diabetic)")
