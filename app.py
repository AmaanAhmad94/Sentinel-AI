import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/rf_model.joblib")
FEATURES_PATH = Path("models/feature_names.json")
SAMPLE_DATA_PATH = Path("data/processed/cleaned_sample.csv")

st.set_page_config(page_title="SentinelAI — Cyber Threat Prototype", layout="wide")


@st.cache_resource
def load_model_and_features():
    model = joblib.load(MODEL_PATH)
    with open(FEATURES_PATH, "r") as f:
        feature_names = json.load(f)
    return model, feature_names


@st.cache_data
def load_sample_data():
    if SAMPLE_DATA_PATH.exists():
        return pd.read_csv(SAMPLE_DATA_PATH)
    return None


def get_severity(label: str, confidence: float) -> str:
    if label == "BENIGN":
        return "Low"
    if confidence >= 0.90:
        return "Critical"
    if confidence >= 0.70:
        return "High"
    return "Medium"


def prepare_features(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing {len(missing)} required columns (e.g., {missing[:3]}).")
    return df[feature_names]


def run_predictions(df: pd.DataFrame, model, feature_names: list[str]) -> pd.DataFrame:
    X = prepare_features(df, feature_names)
    preds = model.predict(X)
    probs = model.predict_proba(X).max(axis=1)

    results = pd.DataFrame(
        {
            "Timestamp": datetime.now().strftime("%H:%M:%S"),
            "Prediction": preds,
            "Confidence": np.round(probs * 100, 2),
            "Severity": [get_severity(p, c) for p, c in zip(preds, probs)],
            "Destination Port": X["Destination Port"].values if "Destination Port" in X.columns else "N/A",
            "Flow Duration": X["Flow Duration"].values if "Flow Duration" in X.columns else "N/A",
        }
    )
    return results


# --- Session State ---
if "alert_history" not in st.session_state:
    st.session_state.alert_history = pd.DataFrame(
        columns=["Timestamp", "Prediction", "Confidence", "Severity", "Destination Port", "Flow Duration"]
    )
if "all_scanned" not in st.session_state:
    st.session_state.all_scanned = pd.DataFrame(
        columns=["Timestamp", "Prediction", "Confidence", "Severity", "Destination Port", "Flow Duration"]
    )

# --- Header ---
st.title("SentinelAI — Cyber Threat Detection Prototype")
st.caption(
    "Prototype trained on a CICIDS2017 sample using Random Forest. "
    "For educational and demonstration purposes only — not proof against real-world attacks."
)

model, feature_names = load_model_and_features()
sample_df = load_sample_data()

# --- Sidebar Controls ---
st.sidebar.header("Traffic Controls")
mode = st.sidebar.radio("Input Mode", ["Replay Sample Traffic", "Upload CSV"])

if mode == "Replay Sample Traffic":
    batch_size = st.sidebar.slider("Flows per replay batch", min_value=5, max_value=100, value=25, step=5)
    if st.sidebar.button("Replay Traffic Batch", type="primary"):
        if sample_df is None:
            st.error("Sample file not found at data/processed/cleaned_sample.csv.")
        else:
            batch = sample_df.sample(n=batch_size)
            res = run_predictions(batch, model, feature_names)
            st.session_state.all_scanned = pd.concat([res, st.session_state.all_scanned], ignore_index=True)
            alerts = res[res["Prediction"] != "BENIGN"]
            if not alerts.empty:
                st.session_state.alert_history = pd.concat(
                    [alerts, st.session_state.alert_history], ignore_index=True
                )
else:
    uploaded_file = st.sidebar.file_uploader("Upload network flow CSV", type=["csv"])
    if uploaded_file is not None and st.sidebar.button("Scan Uploaded CSV", type="primary"):
        try:
            up_df = pd.read_csv(uploaded_file, low_memory=False)
            res = run_predictions(up_df, model, feature_names)
            st.session_state.all_scanned = pd.concat([res, st.session_state.all_scanned], ignore_index=True)
            alerts = res[res["Prediction"] != "BENIGN"]
            if not alerts.empty:
                st.session_state.alert_history = pd.concat(
                    [alerts, st.session_state.alert_history], ignore_index=True
                )
            st.sidebar.success(f"Scanned {len(res):,} flows ({len(alerts):,} threats detected).")
        except Exception as e:
            st.sidebar.error(f"Error scanning CSV: {e}")

if st.sidebar.button("Clear History"):
    st.session_state.alert_history = st.session_state.alert_history.iloc[0:0]
    st.session_state.all_scanned = st.session_state.all_scanned.iloc[0:0]
    st.rerun()

# --- KPI Metrics ---
scanned = st.session_state.all_scanned
alerts = st.session_state.alert_history

total_flows = len(scanned)
total_threats = len(alerts)
critical_count = int((alerts["Severity"] == "Critical").sum()) if total_threats else 0
benign_count = total_flows - total_threats

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Flows Scanned", f"{total_flows:,}")
col2.metric("Threats Detected", f"{total_threats:,}")
col3.metric("Critical Alerts", f"{critical_count:,}")
col4.metric("Benign Traffic", f"{benign_count:,}")

st.divider()

# --- Charts ---
if total_flows > 0:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Traffic Breakdown")
        st.bar_chart(scanned["Prediction"].value_counts())
    with c2:
        st.subheader("Severity Distribution")
        st.bar_chart(scanned["Severity"].value_counts())
else:
    st.info("Click **Replay Traffic Batch** in the sidebar (or upload a CSV) to start scanning traffic.")

# --- Alert History ---
st.subheader("Alert History (Flagged Threats)")
if total_threats > 0:
    st.dataframe(alerts.head(100), use_container_width=True)
else:
    st.write("No threats flagged yet.")
