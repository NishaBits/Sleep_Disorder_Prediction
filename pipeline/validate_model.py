
import pandas as pd
from pathlib import Path

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Load cleaned dataset
df = pd.read_csv("data/processed/sleep_health_cleaned.csv")

X = df.drop(columns=["Sleep Disorder"])
y = df["Sleep Disorder"]

# Identify feature types
numeric_features = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42
    )
}

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro"
}

results = []

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False
    )

    result = {"Model": name}

    print("\n", "=" * 55)
    print(name)

    for metric in scoring:
        values = scores["test_" + metric]
        mean = values.mean()
        std = values.std()

        result[metric] = mean
        result[metric + "_std"] = std

        print(
            f"{metric}: {mean:.4f} "
            f"(standard deviation: {std:.4f})"
        )

    results.append(result)

# Save results
results_df = pd.DataFrame(results)

output_dir = Path("screenshots/04_model")
output_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    output_dir / "cross_validation_results.csv",
    index=False
)

print("\nCross-validation results:")
print(results_df.to_string(index=False))

print("\nResults saved to:")
print(output_dir / "cross_validation_results.csv")

print("\nCROSS-VALIDATION COMPLETED SUCCESSFULLY.")


