
import pandas as pd
from pathlib import Path


# Find the project root, regardless of the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def preprocess_dataset(input_file=None, output_file=None):
    """
    Load, clean, validate and save the sleep health dataset.
    Returns the path of the cleaned dataset.
    """

    if input_file is None:
        input_file = (
            PROJECT_ROOT
            / "data/raw/Sleep_health_and_lifestyle_dataset.csv"
        )

    if output_file is None:
        output_file = (
            PROJECT_ROOT
            / "data/processed/sleep_health_cleaned.csv"
        )

    input_file = Path(input_file)
    output_file = Path(output_file)

    print("=" * 60)
    print("SLEEP HEALTH DATA PREPROCESSING")
    print("=" * 60)

    # Check that the original dataset exists.
    if not input_file.exists():
        raise FileNotFoundError(
            f"Original dataset not found: {input_file}"
        )

    # Load original dataset.
    df = pd.read_csv(input_file)

    print("\nOriginal dataset shape:", df.shape)

    # Project assumption: blank target means no recorded disorder.
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna(
        "No Disorder"
    )

    # Standardize BMI categories.
    df["BMI Category"] = df["BMI Category"].replace({
        "Normal Weight": "Normal"
    })

    # Split blood pressure into numerical columns.
    blood_pressure = df["Blood Pressure"].str.extract(
        r"^\s*(\d+)\s*/\s*(\d+)\s*$"
    )

    df["Systolic BP"] = pd.to_numeric(
        blood_pressure[0], errors="coerce"
    )

    df["Diastolic BP"] = pd.to_numeric(
        blood_pressure[1], errors="coerce"
    )

    # Remove original blood pressure and identifier columns.
    df = df.drop(
        columns=["Blood Pressure", "Person ID"]
    )

    # Validate preprocessing.
    print("\nCleaned dataset shape:", df.shape)

    print("\nSleep Disorder distribution:")
    print(df["Sleep Disorder"].value_counts())

    print("\nMissing values after preprocessing:")
    print(df.isnull().sum())

    # Save cleaned dataset.
    output_file.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(output_file, index=False)

    print("\nCleaned dataset saved to:", output_file)
    print("\nPreprocessing completed successfully.")

    return str(output_file)


if __name__ == "__main__":
    preprocess_dataset()
