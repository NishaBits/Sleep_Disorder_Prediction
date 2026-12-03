

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from scipy.stats import chi2_contingency
from sklearn.feature_selection import mutual_info_classif

INPUT_FILE = Path("data/processed/sleep_health_cleaned.csv")
OUTPUT_DIR = Path("screenshots/eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)
sns.set_theme(style="whitegrid")

print("=" * 65)
print("ADVANCED EXPLORATORY DATA ANALYSIS")
print("=" * 65)

# --------------------------------------------------
# 1. CATEGORICAL FEATURE ASSOCIATIONS
# --------------------------------------------------

categorical_columns = [
    "Gender",
    "Occupation",
    "BMI Category",
    "Sleep Disorder"
]

def cramers_v(x, y):
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table, correction=False)[0]

    n = table.to_numpy().sum()
    rows, cols = table.shape

    if n == 0 or min(rows - 1, cols - 1) == 0:
        return 0

    return np.sqrt(chi2 / (n * min(rows - 1, cols - 1)))

association = pd.DataFrame(
    index=categorical_columns,
    columns=categorical_columns,
    dtype=float
)

for col1 in categorical_columns:
    for col2 in categorical_columns:
        association.loc[col1, col2] = cramers_v(
            df[col1], df[col2]
        )

print("\n1. Categorical association (Cramer's V):")
print(association.round(3))

plt.figure(figsize=(8, 6))
sns.heatmap(
    association.astype(float),
    annot=True,
    cmap="Blues",
    vmin=0,
    vmax=1,
    fmt=".2f"
)
plt.title("Categorical Feature Association - Cramer's V")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "09_categorical_association.png", dpi=300)
plt.close()

# --------------------------------------------------
# 2. BINNING: AGE GROUPS
# --------------------------------------------------

df["Age Group"] = pd.cut(
    df["Age"],
    bins=[19, 29, 39, 49, 59],
    labels=["20-29", "30-39", "40-49", "50-59"]
)

print("\n2. Age group distribution:")
print(df["Age Group"].value_counts().sort_index())

age_table = pd.crosstab(
    df["Age Group"],
    df["Sleep Disorder"]
)

print("\nSleep disorder distribution by age group:")
print(age_table)

# --------------------------------------------------
# 3. BINNING: SLEEP DURATION
# --------------------------------------------------

df["Sleep Duration Band"] = pd.cut(
    df["Sleep Duration"],
    bins=[0, 6, 7, 8, 10],
    labels=["Below 6 hours", "6 to below 7",
            "7 to below 8", "8 hours or more"],
    right=False
)

print("\n3. Sleep duration band distribution:")
print(df["Sleep Duration Band"].value_counts().sort_index())

sleep_table = pd.crosstab(
    df["Sleep Duration Band"],
    df["Sleep Disorder"]
)

print("\nSleep disorder distribution by sleep duration:")
print(sleep_table)

# Chart: age groups
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="Age Group",
    hue="Age Group",
    legend=False
)
plt.title("Participant Distribution by Age Group")
plt.xlabel("Age Group (years)")
plt.ylabel("Number of Participants")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "10_age_group_distribution.png", dpi=300)
plt.close()

# Chart: sleep duration bands
plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    x="Sleep Duration Band",
    hue="Sleep Duration Band",
    legend=False
)
plt.title("Participant Distribution by Sleep Duration")
plt.xlabel("Sleep Duration Band")
plt.ylabel("Number of Participants")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "11_sleep_duration_bands.png", dpi=300)
plt.close()

# --------------------------------------------------
# 4. CATEGORICAL ENCODING
# --------------------------------------------------

features = df.drop(
    columns=["Sleep Disorder", "Age Group", "Sleep Duration Band"]
)

categorical_features = features.select_dtypes(
    include=["str", "object", "category"]
).columns.tolist()

encoded_df = pd.get_dummies(
    features,
    columns=categorical_features,
    dtype=int
)

print("\n4. Categorical encoding:")
print("Original feature count:", features.shape[1])
print("Encoded feature count:", encoded_df.shape[1])
print("\nEncoded feature names:")
print(encoded_df.columns.tolist())

encoded_df.to_csv(
    "data/processed/sleep_health_eda_encoded.csv",
    index=False
)

print("\nEncoded analysis dataset saved successfully.")

# --------------------------------------------------
# 5. EXPLORATORY FEATURE IMPORTANCE
# --------------------------------------------------

target = df["Sleep Disorder"].astype(str)
target_encoded = pd.factorize(target)[0]

# Mark one-hot encoded categorical columns as discrete
discrete_mask = [
    any(col.startswith(cat + "_") for cat in categorical_features)
    for col in encoded_df.columns
]

mi_scores = mutual_info_classif(
    encoded_df,
    target_encoded,
    discrete_features=discrete_mask,
    random_state=42
)

importance = pd.DataFrame({
    "Feature": encoded_df.columns,
    "Mutual Information": mi_scores
}).sort_values(
    by="Mutual Information",
    ascending=False
)

print("\n5. Exploratory feature importance:")
print(importance.head(15).to_string(index=False))

plt.figure(figsize=(10, 7))
sns.barplot(
    data=importance.head(15),
    x="Mutual Information",
    y="Feature"
)
plt.title("Top 15 Features - Mutual Information")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "12_mutual_information.png", dpi=300)
plt.close()

# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\nAdditional EDA charts generated:")
for file in sorted(OUTPUT_DIR.glob("*.png")):
    print(file)

print("\nAdvanced EDA completed successfully.")




