
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

INPUT_FILE = Path("data/processed/sleep_health_cleaned.csv")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("screenshots/04_model")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

print("=" * 65)
print("SLEEP DISORDER PREDICTION - MODEL TRAINING")
print("=" * 65)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

X = df.drop(columns=["Sleep Disorder"])
y = df["Sleep Disorder"]

print("\nDataset shape:", df.shape)
print("Feature count:", X.shape[1])
print("\nTarget distribution:")
print(y.value_counts())

# --------------------------------------------------
# 3. IDENTIFY FEATURE TYPES
# --------------------------------------------------

numeric_features = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\nNumerical features:", numeric_features)
print("\nCategorical features:", categorical_features)

# --------------------------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------------------------
# 5. PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# --------------------------------------------------
# 6. DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )
}

results = []
trained_models = {}

# --------------------------------------------------
# 7. TRAIN AND EVALUATE
# --------------------------------------------------

for model_name, classifier in models.items():

    print("\n" + "-" * 65)
    print("Training:", model_name)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": f1
    })

    trained_models[model_name] = pipeline

    print("\nAccuracy:", round(accuracy, 4))
    print("Macro Precision:", round(precision, 4))
    print("Macro Recall:", round(recall, 4))
    print("Macro F1:", round(f1, 4))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Save confusion matrix for each model
    labels = pipeline.named_steps["classifier"].classes_

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")
    plt.savefig(
        OUTPUT_DIR / f"{filename}_confusion_matrix.png",
        dpi=300
    )
    plt.close()

# --------------------------------------------------
# 8. MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

# Select best model using macro F1
best_model_name = results_df.sort_values(
    by="Macro F1",
    ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest model:", best_model_name)

# --------------------------------------------------
# 9. SAVE BEST MODEL
# --------------------------------------------------

model_path = MODEL_DIR / "sleep_disorder_model.joblib"

joblib.dump(best_model, model_path)

print("\nBest model saved to:", model_path)

# --------------------------------------------------
# 10. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

rf_pipeline = trained_models["Random Forest"]

rf_classifier = rf_pipeline.named_steps["classifier"]
rf_preprocessor = rf_pipeline.named_steps["preprocessor"]

feature_names = rf_preprocessor.get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_classifier.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Random Forest features:")
print(importance_df.head(15).to_string(index=False))

importance_df.to_csv(
    OUTPUT_DIR / "random_forest_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 7))
sns.barplot(
    data=importance_df.head(15),
    x="Importance",
    y="Feature"
)
plt.title("Top 15 Random Forest Feature Importances")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "random_forest_feature_importance.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 11. FINAL STATUS
# --------------------------------------------------

print("\nGenerated model artifacts:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print(file)

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY.")


