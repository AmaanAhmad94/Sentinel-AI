import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.explainability import explain_single_flow, get_explainer

MODEL_PATH = Path("models/rf_model.joblib")
FEATURES_PATH = Path("models/feature_names.json")


def test_model_and_features_exist():
    assert MODEL_PATH.exists(), "Trained model file is missing."
    assert FEATURES_PATH.exists(), "Feature names JSON is missing."


def test_model_prediction_and_shap():
    model = joblib.load(MODEL_PATH)
    with open(FEATURES_PATH, "r") as f:
        feature_names = json.load(f)

    dummy_row = pd.DataFrame([np.zeros(len(feature_names))], columns=feature_names)
    pred = model.predict(dummy_row)[0]
    probs = model.predict_proba(dummy_row)[0]

    assert pred in model.classes_
    assert np.isclose(probs.sum(), 1.0)

    explainer = get_explainer(model)
    shap_df = explain_single_flow(explainer, model, dummy_row, pred, top_n=5)
    assert len(shap_df) == 5
    assert list(shap_df.columns) == ["Feature", "Flow Value", "SHAP Impact"]
