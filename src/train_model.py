import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/processed/cleaned_sample.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "rf_model.joblib"
FEATURES_PATH = MODEL_DIR / "feature_names.json"


def train_and_evaluate():
    print(f"Loading cleaned dataset from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Label"])
    y = df["Label"]

    # 1. Split train/test BEFORE any resampling or balancing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train shape: {X_train.shape[0]:,} rows | Test shape: {X_test.shape[0]:,} rows")

    # 2. Train Random Forest (using class_weight="balanced" instead of oversampling)
    print("\nTraining Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # 3. Evaluate on unseen test set
    y_pred = model.predict(X_test)
    labels = sorted(y.unique())

    print("\n=== Per-Class Precision, Recall & F1-Score ===")
    print(classification_report(y_test, y_pred, target_names=labels, digits=4))

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual_{lbl}" for lbl in labels],
        columns=[f"Pred_{lbl}" for lbl in labels],
    )
    print("=== Confusion Matrix ===")
    print(cm_df)

    # 4. Data Leakage Check
    accuracy = float((y_pred == y_test).mean())
    importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)

    print("\n=== Leakage Check: Top 10 Most Important Features ===")
    for feat, score in importances.head(10).items():
        print(f"  {feat:<35} {score:.4f}")

    if accuracy >= 0.995:
        print(
            f"\n[LEAKAGE WARNING] Accuracy is very high ({accuracy:.4%}). "
            "Check if a single feature (like Destination Port) dominates, or if lab-captured "
            "CICIDS2017 DDoS traffic is unusually clean. Remember: this is a prototype, "
            "not proof against real-world attacks."
        )

    # 5. Save model and feature list for Dashboard & SHAP
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(FEATURES_PATH, "w") as f:
        json.dump(list(X.columns), f, indent=2)

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved feature list to: {FEATURES_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
