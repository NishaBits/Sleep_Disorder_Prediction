
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# Find project root independently of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_eda(input_file=None, output_dir=None):
    """
    Perform exploratory data analysis and generate eight charts.
    Returns chart paths and dataset information.
    """

    if input_file is None:
        input_file = (
            PROJECT_ROOT
            / "data/processed/sleep_health_cleaned.csv"
        )

    if output_dir is None:
        output_dir = (
            PROJECT_ROOT
            / "data/processed/eda"
        )

    input_file = Path(input_file)
    output_dir = Path(output_dir)

    if not input_file.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {input_file}. "
            "Run preprocessing first."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_file)

    sns.set_theme(style="whitegrid")

    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print("\n1. Dataset shape:")
    print(df.shape)

    print("\n2. Numerical summary statistics:")
    print(df.describe())

    categorical_columns = df.select_dtypes(
        include=["str", "object", "category"]
    ).columns

    print("\n3. Categorical summary:")
    for column in categorical_columns:
        print(f"\n{column}:")
        print(df[column].value_counts())

    print("\n4. Missing-value check:")
    print(df.isnull().sum())

    # Chart 1: Sleep disorder distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(
        data=df,
        x="Sleep Disorder",
        hue="Sleep Disorder",
        legend=False
    )
    plt.title("Distribution of Sleep Disorder Categories")
    plt.xlabel("Sleep Disorder")
    plt.ylabel("Number of Records")
    plt.tight_layout()
    plt.savefig(
        output_dir / "01_sleep_disorder_distribution.png",
        dpi=300
    )
    plt.close()

    # Chart 2: Age distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="Age", bins=10, kde=True)
    plt.title("Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(
        output_dir / "02_age_distribution.png",
        dpi=300
    )
    plt.close()

    # Chart 3: Sleep duration distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(
        data=df, x="Sleep Duration", bins=12, kde=True
    )
    plt.title("Sleep Duration Distribution")
    plt.xlabel("Sleep Duration (hours)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(
        output_dir / "03_sleep_duration_distribution.png",
        dpi=300
    )
    plt.close()

    # Chart 4: Sleep quality by disorder
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=df, x="Sleep Disorder", y="Quality of Sleep"
    )
    plt.title("Sleep Quality by Sleep Disorder Category")
    plt.tight_layout()
    plt.savefig(
        output_dir / "04_sleep_quality_by_disorder.png",
        dpi=300
    )
    plt.close()

    # Chart 5: Stress by disorder
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=df, x="Sleep Disorder", y="Stress Level"
    )
    plt.title("Stress Level by Sleep Disorder Category")
    plt.tight_layout()
    plt.savefig(
        output_dir / "05_stress_by_disorder.png",
        dpi=300
    )
    plt.close()

    # Chart 6: Numerical correlation heatmap
    numeric_df = df.select_dtypes(include="number")
    correlation = numeric_df.corr()

    plt.figure(figsize=(11, 8))
    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Correlation Heatmap of Numerical Features")
    plt.tight_layout()
    plt.savefig(
        output_dir / "06_correlation_heatmap.png",
        dpi=300
    )
    plt.close()

    # Chart 7: Sleep duration by disorder
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=df, x="Sleep Disorder", y="Sleep Duration"
    )
    plt.title("Sleep Duration by Sleep Disorder Category")
    plt.tight_layout()
    plt.savefig(
        output_dir / "07_sleep_duration_by_disorder.png",
        dpi=300
    )
    plt.close()

    # Chart 8: BMI category distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(
        data=df,
        x="BMI Category",
        hue="BMI Category",
        legend=False
    )
    plt.title("Distribution of BMI Categories")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(
        output_dir / "08_bmi_distribution.png",
        dpi=300
    )
    plt.close()

    chart_files = sorted(output_dir.glob("*.png"))

    print("\n5. EDA charts generated:")
    for file in chart_files:
        print(file)

    print("\nEDA completed successfully.")

    return {
        "dataset_shape": df.shape,
        "chart_count": len(chart_files),
        "chart_files": [str(file) for file in chart_files]
    }


if __name__ == "__main__":
    run_eda()
