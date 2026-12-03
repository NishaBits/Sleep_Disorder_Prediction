import pandas as pd

# Load the original dataset
file_path = "data/raw/Sleep_health_and_lifestyle_dataset.csv"
df = pd.read_csv(file_path)

print("=" * 60)
print("1. DATASET OVERVIEW")
print("=" * 60)
print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\n" + "=" * 60)
print("2. DATA TYPES")
print("=" * 60)
print(df.dtypes)

print("\n" + "=" * 60)
print("3. MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())
print("\nMissing-value percentage:")
print((df.isnull().mean() * 100).round(2))

print("\n" + "=" * 60)
print("4. DUPLICATE RECORDS")
print("=" * 60)
print("Duplicate rows:", df.duplicated().sum())

print("\n" + "=" * 60)
print("5. SLEEP DISORDER DISTRIBUTION")
print("=" * 60)
print(df["Sleep Disorder"].value_counts(dropna=False))

print("\n" + "=" * 60)
print("6. NUMERIC SUMMARY STATISTICS")
print("=" * 60)
print(df.describe())

print("\n" + "=" * 60)
print("7. CATEGORICAL COLUMN SUMMARY")
print("=" * 60)
print(df.describe(include="object"))

print("\n" + "=" * 60)
print("8. UNIQUE VALUES IN CATEGORICAL COLUMNS")
print("=" * 60)

categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False))

print("\nDataset inspection completed.")
