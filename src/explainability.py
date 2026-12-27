import numpy as np
import pandas as pd
import shap


def get_explainer(model):
    return shap.TreeExplainer(model)


def explain_single_flow(explainer, model, flow_df: pd.DataFrame, predicted_label: str, top_n: int = 8) -> pd.DataFrame:
    """Return the top_n SHAP feature contributions for a single-row DataFrame."""
    shap_values = explainer.shap_values(flow_df)
    classes = list(model.classes_)
    class_idx = classes.index(predicted_label)

    # Handle both newer shap (3D ndarray: samples x features x classes) and older shap (list of 2D arrays)
    if isinstance(shap_values, list):
        vals = np.asarray(shap_values[class_idx])[0]
    else:
        arr = np.asarray(shap_values)
        vals = arr[0, :, class_idx] if arr.ndim == 3 else arr[0]

    explanation = pd.DataFrame(
        {
            "Feature": flow_df.columns,
            "Flow Value": flow_df.iloc[0].values,
            "SHAP Impact": np.round(vals, 4),
            "Abs Impact": np.abs(vals),
        }
    )
    explanation = explanation.sort_values("Abs Impact", ascending=False).head(top_n)
    return explanation.drop(columns=["Abs Impact"]).reset_index(drop=True)
