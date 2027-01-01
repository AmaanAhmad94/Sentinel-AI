import base64
import json
import os
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.auth import (
    authenticate_user,
    get_storage_backend,
    init_auth_db,
    load_audit_events,
    register_user,
    save_audit_event,
)
from src.explainability import explain_single_flow, get_explainer
from src.incident_report import generate_incident_report
from src.soc_features import ask_soc_copilot, map_mitre_attack

load_dotenv()

MODEL_PATH = Path("models/rf_model.joblib")
FEATURES_PATH = Path("models/feature_names.json")
SAMPLE_DATA_PATH = (
    Path("data/processed/cleaned_sample.csv")
    if Path("data/processed/cleaned_sample.csv").exists()
    else Path("demo_sample.csv")
)

st.set_page_config(
    page_title="SentinelAI | SOC Threat Command",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def setup_database():
    init_auth_db()
    return True


setup_database()


def apply_soc_background(image_path: str = "assets/bg.jpg"):
    bg_css = ""
    img_file = Path(image_path)
    if img_file.exists():
        encoded = base64.b64encode(img_file.read_bytes()).decode()
        bg_css = f"""
        .stApp {{
            background-image:
                linear-gradient(rgba(11, 15, 25, 0.78), rgba(11, 15, 25, 0.88)),
                url("data:image/jpeg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        """

    st.markdown(
        f"""
        <style>
        {bg_css}
        [data-testid="stHeader"] {{
            background: rgba(0, 0, 0, 0);
        }}
        section[data-testid="stSidebar"] {{
            background-color: rgba(17, 24, 39, 0.85);
            backdrop-filter: blur(10px);
        }}
        .hero-box {{
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.82) 0%, rgba(15, 23, 42, 0.78) 60%, rgba(11, 37, 58, 0.82) 100%);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(0, 229, 255, 0.3);
            border-radius: 12px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.2rem;
        }}
        .hero-title {{
            font-size: 2rem;
            font-weight: 700;
            color: #F9FAFB;
            margin: 0;
            letter-spacing: 0.5px;
        }}
        .hero-sub {{
            color: #9CA3AF;
            font-size: 0.95rem;
            margin-top: 0.35rem;
        }}
        .status-pill {{
            display: inline-block;
            background: rgba(16, 185, 129, 0.15);
            color: #34D399;
            border: 1px solid rgba(52, 211, 153, 0.4);
            border-radius: 999px;
            padding: 0.2rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.6rem;
        }}
        .analyst-card {{
            background: rgba(0, 229, 255, 0.08);
            border: 1px solid rgba(0, 229, 255, 0.28);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.6rem;
        }}
        div[data-testid="stMetric"] {{
            background-color: rgba(17, 24, 39, 0.82);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-left: 4px solid #00E5FF;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
        }}
        div[data-testid="stMetricValue"] {{
            font-size: 1.8rem;
            font-weight: 700;
            color: #F9FAFB;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_soc_background("assets/bg.jpg")


def get_configured_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:
        return None


@st.cache_resource
def load_model_and_explainer():
    model = joblib.load(MODEL_PATH)
    with open(FEATURES_PATH, "r") as f:
        feature_names = json.load(f)
    explainer = get_explainer(model)
    return model, feature_names, explainer


@st.cache_data
def load_sample_data():
    if SAMPLE_DATA_PATH.exists():
        return pd.read_csv(SAMPLE_DATA_PATH)
    return None


def log_audit_event(action: str, details: str):
    """Append a timestamped event to both session state and persistent DB."""
    user = st.session_state.get("auth_user")
    username = user["username"] if user else "system"
    analyst_tag = f"{user['username']} ({user['role']})" if user else "system"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    st.session_state.audit_log.insert(
        0,
        {
            "Timestamp": timestamp,
            "Analyst": analyst_tag,
            "Action": action,
            "Details": details,
        },
    )
    try:
        save_audit_event(timestamp, username, analyst_tag, action, details)
    except Exception:
        pass


def set_alert_verdict(alert_id: str, verdict: str):
    """Update a single alert's verdict by Alert ID before the UI rerenders."""
    mask = st.session_state.alert_history["Alert ID"] == alert_id
    if not mask.any():
        return
    row_idx = int(st.session_state.alert_history.index[mask][0])
    alert_row = st.session_state.alert_history.loc[row_idx]
    flow_row = st.session_state.alert_features.iloc[row_idx]

    st.session_state.alert_history.loc[row_idx, "Analyst Verdict"] = verdict

    row_dict = flow_row.to_dict()
    row_dict["Alert ID"] = alert_id
    row_dict["Original Prediction"] = alert_row["Prediction"]
    row_dict["Corrected Label"] = (
        alert_row["Prediction"] if verdict == "Confirmed Threat" else "BENIGN"
    )
    row_dict["Analyst Verdict"] = verdict
    st.session_state.feedback_records[alert_id] = row_dict

    log_audit_event(
        "FEEDBACK_LOGGED",
        f"{alert_id} marked as {verdict} (Label: {row_dict['Corrected Label']}).",
    )


def get_severity(label: str, confidence: float) -> str:
    if label == "BENIGN":
        return "Low"
    if confidence >= 0.90:
        return "Critical"
    if confidence >= 0.70:
        return "High"
    return "Medium"


def style_severity(val: str) -> str:
    colors = {
        "Critical": "background-color: rgba(239, 68, 68, 0.2); color: #F87171; font-weight: 700;",
        "High": "background-color: rgba(249, 115, 22, 0.2); color: #FB923C; font-weight: 700;",
        "Medium": "background-color: rgba(234, 179, 8, 0.2); color: #FACC15; font-weight: 700;",
        "Low": "background-color: rgba(16, 185, 129, 0.2); color: #34D399; font-weight: 600;",
    }
    return colors.get(val, "")


def style_verdict(val: str) -> str:
    colors = {
        "Confirmed Threat": "background-color: rgba(239, 68, 68, 0.2); color: #FCA5A5; font-weight: 600;",
        "False Positive": "background-color: rgba(59, 130, 246, 0.2); color: #93C5FD; font-weight: 600;",
        "Pending Review": "color: #9CA3AF;",
    }
    return colors.get(val, "")


def prepare_features(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(
            f"Uploaded CSV is missing {len(missing)} required columns (e.g., {missing[:3]})."
        )
    return df[feature_names]


def run_predictions(df: pd.DataFrame, model, feature_names: list[str]):
    X = prepare_features(df, feature_names).reset_index(drop=True)
    preds = model.predict(X)
    probs = model.predict_proba(X).max(axis=1)

    mitre_info = [map_mitre_attack(p) for p in preds]
    alert_ids = []
    for p in preds:
        if p != "BENIGN":
            st.session_state.alert_counter += 1
            alert_ids.append(f"ALT-{st.session_state.alert_counter:04d}")
        else:
            alert_ids.append("-")

    results = pd.DataFrame(
        {
            "Alert ID": alert_ids,
            "Timestamp": datetime.now().strftime("%H:%M:%S"),
            "Prediction": preds,
            "Confidence": np.round(probs * 100, 2),
            "Severity": [get_severity(p, c) for p, c in zip(preds, probs)],
            "MITRE Tactic": [m["tactic"] for m in mitre_info],
            "MITRE Technique": [m["technique"] for m in mitre_info],
            "Destination Port": (
                X["Destination Port"].values if "Destination Port" in X.columns else "N/A"
            ),
            "Flow Duration": (
                X["Flow Duration"].values if "Flow Duration" in X.columns else "N/A"
            ),
            "Analyst Verdict": [
                "Pending Review" if p != "BENIGN" else "Benign" for p in preds
            ],
        }
    )
    return results, X


# --- Session State Initialization ---
COLUMNS = [
    "Alert ID",
    "Timestamp",
    "Prediction",
    "Confidence",
    "Severity",
    "MITRE Tactic",
    "MITRE Technique",
    "Destination Port",
    "Flow Duration",
    "Analyst Verdict",
]


def reset_live_telemetry():
    st.session_state.alert_counter = 0
    st.session_state.alert_history = pd.DataFrame(columns=COLUMNS)
    st.session_state.alert_features = pd.DataFrame()
    st.session_state.all_scanned = pd.DataFrame(columns=COLUMNS)
    st.session_state.incident_reports = {}
    st.session_state.feedback_records = {}
    st.session_state.copilot_messages = []
    st.session_state.last_inspected_alert = None
    st.session_state.pop("selected_alert_id", None)


if "auth_user" not in st.session_state:
    st.session_state.auth_user = None
if "audit_log" not in st.session_state:
    st.session_state.audit_log = []
if "alert_history" not in st.session_state:
    reset_live_telemetry()


# --- Authentication Gate (Sign In / Sign Up) ---
def render_auth_gate():
    st.write("")
    _, center, _ = st.columns([1, 1.5, 1])
    with center:
        st.markdown(
            """
            <div class="hero-box" style="text-align: center;">
                <div class="status-pill">🔒 SECURE SOC ACCESS PORTAL</div>
                <h1 class="hero-title" style="font-size: 1.85rem;">🛡️ SentinelAI</h1>
                <div class="hero-sub">
                    Authenticate to access live intrusion telemetry, SHAP analysis, and Gemini SOC Copilot.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            tab_signin, tab_signup = st.tabs(["🔐 Sign In", "📝 Create Account"])

            with tab_signin:
                with st.form("login_form"):
                    username = st.text_input("Username", placeholder="analyst")
                    password = st.text_input("Password", type="password", placeholder="••••••••")
                    submitted = st.form_submit_button(
                        "Sign In to Command Center", type="primary", width="stretch"
                    )
                if submitted:
                    user = authenticate_user(username, password)
                    if user:
                        st.session_state.auth_user = user
                        reset_live_telemetry()
                        st.session_state.audit_log = load_audit_events(user["username"])
                        log_audit_event(
                            "USER_LOGIN",
                            f"Signed in as {user['full_name']} ({user['role']}).",
                        )
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

                st.caption(
                    f"Demo Access — Username: **`analyst`** | Password: **`sentinel123`**  \n"
                    f"Storage: **{get_storage_backend()}**"
                )

            with tab_signup:
                with st.form("signup_form"):
                    full_name = st.text_input("Full Name", placeholder="e.g., Amaan Ahmad")
                    new_username = st.text_input("Username", placeholder="min 3 chars, no spaces")
                    role = st.selectbox(
                        "SOC Role",
                        ["SOC Analyst", "Incident Responder", "Threat Hunter", "Security Admin"],
                    )
                    new_password = st.text_input(
                        "Password", type="password", placeholder="min 6 characters"
                    )
                    confirm_password = st.text_input("Confirm Password", type="password")
                    created = st.form_submit_button(
                        "Create Analyst Account", type="primary", width="stretch"
                    )
                if created:
                    if new_password != confirm_password:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = register_user(new_username, full_name, role, new_password)
                        if ok:
                            clean_u = new_username.strip().lower()
                            st.session_state.auth_user = {
                                "username": clean_u,
                                "full_name": full_name.strip(),
                                "role": role,
                            }
                            reset_live_telemetry()
                            st.session_state.audit_log = []
                            log_audit_event(
                                "USER_SIGNUP",
                                f"Registered new {role} account '{clean_u}'.",
                            )
                            st.rerun()
                        else:
                            st.error(msg)


if st.session_state.auth_user is None:
    render_auth_gate()
    st.stop()

# ======================== AUTHENTICATED SOC DASHBOARD ========================
current_user = st.session_state.auth_user
model, feature_names, explainer = load_model_and_explainer()
sample_df = load_sample_data()

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-box">
        <div class="status-pill">● SYSTEM ONLINE &nbsp;|&nbsp; RANDOM FOREST + SHAP + MITRE ATT&CK + GEMINI 3.5 FLASH-LITE</div>
        <h1 class="hero-title">🛡️ SentinelAI — Cyber Threat Command Center</h1>
        <div class="hero-sub">
            AI-powered network intrusion detection &amp; real-time SOC threat intelligence.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar: Analyst Profile & Sign Out ---
st.sidebar.markdown(
    f"""
    <div class="analyst-card">
        <div style="font-size: 0.75rem; color: #38BDF8; font-weight: 600; text-transform: uppercase;">Active Session</div>
        <div style="font-size: 1rem; color: #F9FAFB; font-weight: 700;">👤 {current_user['full_name']}</div>
        <div style="font-size: 0.82rem; color: #9CA3AF;">@{current_user['username']} &bull; {current_user['role']}</div>
        <div style="font-size: 0.72rem; color: #34D399; margin-top: 0.3rem;">🗄️ {get_storage_backend()}</div>
    </div>
    """,
    unsafe_allow_html=True,
)
if st.sidebar.button("🚪 Sign Out", width="stretch"):
    log_audit_event("USER_LOGOUT", f"{current_user['username']} signed out.")
    st.session_state.auth_user = None
    st.session_state.audit_log = []
    reset_live_telemetry()
    st.rerun()

st.sidebar.divider()

# --- Sidebar Controls ---
st.sidebar.markdown("## 🎛️ Traffic Controls")
mode = st.sidebar.radio("Input Source", ["Replay Sample Traffic", "Upload CSV"])

if mode == "Replay Sample Traffic":
    batch_size = st.sidebar.slider("Flows per batch", min_value=5, max_value=100, value=25, step=5)
    if st.sidebar.button("▶ Replay Traffic Batch", type="primary", width="stretch"):
        if sample_df is None:
            st.sidebar.error("No sample dataset found (cleaned_sample.csv or demo_sample.csv).")
        else:
            batch = sample_df.sample(n=min(batch_size, len(sample_df)))
            res, X_batch = run_predictions(batch, model, feature_names)
            st.session_state.all_scanned = pd.concat(
                [res, st.session_state.all_scanned], ignore_index=True
            )

            threat_mask = res["Prediction"] != "BENIGN"
            if threat_mask.any():
                st.session_state.alert_history = pd.concat(
                    [res[threat_mask], st.session_state.alert_history], ignore_index=True
                )
                st.session_state.alert_features = pd.concat(
                    [X_batch[threat_mask], st.session_state.alert_features], ignore_index=True
                )

            threat_cnt = int(threat_mask.sum())
            log_audit_event(
                "BATCH_SCANNED",
                f"Replayed {len(res)} sample flows — {threat_cnt} threats flagged.",
            )
            st.sidebar.success(f"Scanned {len(res)} flows — {threat_cnt} threats flagged.")
else:
    uploaded_file = st.sidebar.file_uploader("Upload network flow CSV", type=["csv"])
    if uploaded_file is not None and st.sidebar.button(
        "🔍 Scan Uploaded CSV", type="primary", width="stretch"
    ):
        try:
            up_df = pd.read_csv(uploaded_file, low_memory=False)
            res, X_batch = run_predictions(up_df, model, feature_names)
            st.session_state.all_scanned = pd.concat(
                [res, st.session_state.all_scanned], ignore_index=True
            )

            threat_mask = res["Prediction"] != "BENIGN"
            if threat_mask.any():
                st.session_state.alert_history = pd.concat(
                    [res[threat_mask], st.session_state.alert_history], ignore_index=True
                )
                st.session_state.alert_features = pd.concat(
                    [X_batch[threat_mask], st.session_state.alert_features], ignore_index=True
                )

            threat_cnt = int(threat_mask.sum())
            log_audit_event(
                "CSV_UPLOADED",
                f"Scanned '{uploaded_file.name}' ({len(res):,} flows, {threat_cnt:,} threats).",
            )
            st.sidebar.success(f"Scanned {len(res):,} flows ({threat_cnt:,} threats detected).")
        except Exception as e:
            st.sidebar.error(f"Error scanning CSV: {e}")

if st.sidebar.button("🗑️ Clear Live Telemetry", width="stretch"):
    reset_live_telemetry()
    log_audit_event("SESSION_CLEARED", "Cleared live scanned telemetry, alerts, and reports.")
    st.rerun()

st.sidebar.divider()
st.sidebar.markdown("## 🤖 Gemini AI Settings")
configured_api_key = get_configured_api_key()
if configured_api_key:
    st.sidebar.success("GEMINI_API_KEY active from .env / Secrets")
    active_api_key = configured_api_key
else:
    active_api_key = st.sidebar.text_input("Gemini API Key", type="password") or None

# --- KPI Metrics ---
scanned = st.session_state.all_scanned
alerts = st.session_state.alert_history

total_flows = len(scanned)
total_threats = len(alerts)
critical_count = int((alerts["Severity"] == "Critical").sum()) if total_threats else 0
reviewed_count = (
    int((alerts["Analyst Verdict"] != "Pending Review").sum()) if total_threats else 0
)
threat_rate = (total_threats / total_flows * 100) if total_flows else 0.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Flows Scanned", f"{total_flows:,}")
col2.metric("Threats Detected", f"{total_threats:,}", f"{threat_rate:.1f}% of traffic")
col3.metric("Critical Alerts", f"{critical_count:,}")
col4.metric("Analyst Reviewed", f"{reviewed_count:,} / {total_threats:,}")

st.write("")

# --- Main Tabs ---
tab_overview, tab_alerts, tab_analyst, tab_audit = st.tabs(
    [
        "📊 Overview & Telemetry",
        "🚨 Threat Alerts & Logs",
        "🧠 AI SOC Analyst & What-If",
        "📋 Audit Log & Compliance",
    ]
)

# ======================== TAB 1: OVERVIEW & MITRE ATT&CK ========================
with tab_overview:
    if total_flows > 0:
        st.caption(
            f"Current Threat Ratio: **{threat_rate:.1f}%** ({total_threats:,} / {total_flows:,} flows)"
        )
        st.progress(min(threat_rate / 100.0, 1.0))
        st.write("")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Traffic Classification Breakdown")
            st.bar_chart(scanned["Prediction"].value_counts(), color="#00E5FF")
        with c2:
            st.subheader("Alert Severity Distribution")
            st.bar_chart(scanned["Severity"].value_counts(), color="#F87171")

        st.divider()
        st.subheader("🎯 MITRE ATT&CK Technique Breakdown")
        if total_threats > 0:
            m1, m2 = st.columns(2)
            with m1:
                st.caption("Detected Techniques")
                st.bar_chart(alerts["MITRE Technique"].value_counts(), color="#A78BFA")
            with m2:
                st.caption("Tactic & Technique Summary")
                mitre_summary = (
                    alerts.groupby(["MITRE Tactic", "MITRE Technique"])
                    .size()
                    .reset_index(name="Alert Count")
                )
                st.dataframe(mitre_summary, width="stretch", hide_index=True)
        else:
            st.info("No malicious MITRE ATT&CK techniques detected in scanned traffic yet.")
    else:
        st.info(
            "👈 Click **▶ Replay Traffic Batch** in the sidebar (or upload a CSV) to start live threat telemetry."
        )

# ======================== TAB 2: ALERTS & RETRAINING EXPORT ========================
with tab_alerts:
    if total_threats > 0:
        f1, f2, f3 = st.columns([2, 2, 2])
        with f1:
            sev_filter = st.multiselect(
                "Filter by Severity",
                options=["Critical", "High", "Medium"],
                default=["Critical", "High", "Medium"],
            )
        with f2:
            verdict_filter = st.multiselect(
                "Filter by Analyst Verdict",
                options=["Pending Review", "Confirmed Threat", "False Positive"],
                default=["Pending Review", "Confirmed Threat", "False Positive"],
            )
        with f3:
            st.write("")
            btn_c1, btn_c2 = st.columns(2)
            with btn_c1:
                st.download_button(
                    "⬇️ Alerts CSV",
                    data=alerts.to_csv(index=False).encode("utf-8"),
                    file_name="sentinel_ai_alerts.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with btn_c2:
                feedback_count = len(st.session_state.feedback_records)
                if feedback_count > 0:
                    fb_df = pd.DataFrame(list(st.session_state.feedback_records.values()))
                    st.download_button(
                        f"⬇️ Retrain CSV ({feedback_count})",
                        data=fb_df.to_csv(index=False).encode("utf-8"),
                        file_name="sentinel_retraining_feedback.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                else:
                    st.button(
                        "⬇️ Retrain CSV (0)",
                        disabled=True,
                        width="stretch",
                        help="Confirm or mark alerts as False Positive in the Analyst tab to enable.",
                    )

        filtered_alerts = alerts[
            alerts["Severity"].isin(sev_filter) & alerts["Analyst Verdict"].isin(verdict_filter)
        ].head(100)
        styled_df = filtered_alerts.style.map(style_severity, subset=["Severity"]).map(
            style_verdict, subset=["Analyst Verdict"]
        )

        st.dataframe(
            styled_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence (%)",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%",
                ),
            },
        )
    else:
        st.info("No threats flagged yet. Run a traffic batch from the sidebar.")

# ======================== TAB 3: ANALYST, HITL, WHAT-IF & COPILOT ========================
with tab_analyst:
    if total_threats > 0:
        alert_ids_list = alerts["Alert ID"].head(50).tolist()

        if (
            "selected_alert_id" not in st.session_state
            or st.session_state.selected_alert_id not in alert_ids_list
        ):
            st.session_state.selected_alert_id = alert_ids_list[0]

        def format_alert_option(aid: str) -> str:
            row = alerts.loc[alerts["Alert ID"] == aid].iloc[0]
            return (
                f"{aid}  |  {row['Prediction']} ({row['Confidence']}%)  |  "
                f"{row['Severity']}  |  {row['MITRE Technique']}  |  [{row['Analyst Verdict']}]"
            )

        alert_id = st.selectbox(
            "Select a flagged alert to investigate:",
            options=alert_ids_list,
            format_func=format_alert_option,
            key="selected_alert_id",
        )

        selected_idx = int(alerts.index[alerts["Alert ID"] == alert_id][0])
        flow_row = st.session_state.alert_features.iloc[[selected_idx]]
        alert_row = alerts.loc[selected_idx]

        if st.session_state.last_inspected_alert != alert_id:
            st.session_state.last_inspected_alert = alert_id
            log_audit_event(
                "ALERT_INSPECTED",
                f"Inspected {alert_id} ({alert_row['Prediction']}, {alert_row['Severity']}, Port {alert_row['Destination Port']}).",
            )

        # --- MITRE Banner + Human-in-the-Loop Feedback ---
        mitre_details = map_mitre_attack(alert_row["Prediction"])
        st.info(
            f"**MITRE ATT&CK Mapping:** `{mitre_details['tactic']}` → `{mitre_details['technique']}` ({mitre_details['subtechnique']})"
        )

        st.markdown("### 1. Human-in-the-Loop Analyst Verdict")
        fb_col1, fb_col2, fb_col3 = st.columns([1.2, 1.2, 2.6])
        with fb_col1:
            st.button(
                "✅ Confirm Threat",
                width="stretch",
                key=f"confirm_{alert_id}",
                on_click=set_alert_verdict,
                args=(alert_id, "Confirmed Threat"),
            )
        with fb_col2:
            st.button(
                "❌ Mark False Positive",
                width="stretch",
                key=f"fp_{alert_id}",
                on_click=set_alert_verdict,
                args=(alert_id, "False Positive"),
            )
        with fb_col3:
            st.caption(
                f"Current Status for **{alert_id}**: **{alert_row['Analyst Verdict']}** — Logged overrides export with all 69 features in the Alerts tab."
            )

        st.divider()

        # --- SHAP Feature Attribution ---
        shap_df = explain_single_flow(explainer, model, flow_row, alert_row["Prediction"], top_n=8)
        st.markdown("### 2. SHAP Feature Attribution")
        left, right = st.columns(2)
        with left:
            st.caption("Top feature drivers (positive = pushes toward threat)")
            st.bar_chart(shap_df.set_index("Feature")["SHAP Impact"], color="#00E5FF")
        with right:
            st.caption("Exact flow values & SHAP impact")
            st.dataframe(shap_df, width="stretch", hide_index=True)

        st.divider()

        # --- What-If / Evasion Simulator ---
        st.markdown("### 3. What-If / Evasion Simulator")
        st.caption(
            "Adjust the top 4 SHAP features below to see how much an attacker would need to alter this flow to evade Random Forest detection."
        )
        top_4_features = shap_df["Feature"].head(4).tolist()
        modified_row = flow_row.copy()

        sim_cols = st.columns(2)
        for idx, feat in enumerate(top_4_features):
            orig_val = float(flow_row[feat].iloc[0])
            if sample_df is not None and feat in sample_df.columns:
                col_series = pd.to_numeric(sample_df[feat], errors="coerce").dropna()
                min_v = float(min(col_series.min(), orig_val))
                max_v = float(max(col_series.max(), orig_val))
            else:
                min_v = float(min(0.0, orig_val * 2))
                max_v = float(max(abs(orig_val) * 2, 100.0))

            if min_v >= max_v:
                max_v = min_v + 100.0

            with sim_cols[idx % 2]:
                new_val = st.slider(
                    label=f"{feat} (orig: {orig_val:,.2f})",
                    min_value=min_v,
                    max_value=max_v,
                    value=orig_val,
                    key=f"whatif_{alert_id}_{feat}",
                )
                modified_row[feat] = new_val

        sim_pred = model.predict(modified_row)[0]
        sim_conf = float(model.predict_proba(modified_row).max() * 100)

        m_orig, m_sim = st.columns(2)
        m_orig.metric("Original Prediction", f"{alert_row['Prediction']} ({alert_row['Confidence']}%)")
        m_sim.metric(
            "Simulated Prediction",
            f"{sim_pred} ({sim_conf:.2f}%)",
            delta=f"{sim_conf - float(alert_row['Confidence']):+.2f}% conf",
        )

        if sim_pred == "BENIGN":
            st.warning(
                "⚠️ **Evasion Successful:** Under these modified traffic values, the Random Forest classifier flips its verdict to **BENIGN**."
            )
            if st.button("📝 Log Evasion Finding to Audit Trail", key=f"log_ev_{alert_id}"):
                log_audit_event(
                    "EVASION_SIMULATED",
                    f"What-If tweak on {alert_id} flipped prediction from {alert_row['Prediction']} to BENIGN ({sim_conf:.2f}%).",
                )
                st.success("Evasion finding logged to Audit Trail.")
        else:
            st.success("🛡️ **Detection Held:** Model still flags this flow as malicious.")

        st.divider()

        # --- Gemini Incident Report ---
        st.markdown("### 4. AI SOC Incident Report (Gemini 3.5 Flash-Lite)")
        if st.button("⚡ Generate Incident Report", type="primary"):
            with st.spinner("Analyzing SHAP features with Gemini 3.5 Flash-Lite..."):
                try:
                    report = generate_incident_report(
                        prediction=alert_row["Prediction"],
                        confidence=alert_row["Confidence"],
                        severity=alert_row["Severity"],
                        dest_port=alert_row["Destination Port"],
                        flow_duration=alert_row["Flow Duration"],
                        shap_df=shap_df,
                        api_key=active_api_key,
                    )
                    st.session_state.incident_reports[alert_id] = report
                    log_audit_event(
                        "REPORT_GENERATED",
                        f"Generated Gemini 3.5 Flash-Lite incident report for {alert_id}.",
                    )
                except Exception as e:
                    st.error(f"Could not generate report: {e}")

        if alert_id in st.session_state.incident_reports:
            report_md = st.session_state.incident_reports[alert_id]
            with st.container(border=True):
                st.markdown(report_md)
            st.write("")
            st.download_button(
                "⬇️ Download Report (.md)",
                data=report_md.encode("utf-8"),
                file_name=f"sentinel_incident_{alert_id}.md",
                mime="text/markdown",
            )
    else:
        st.info("No threats flagged yet. Run a traffic batch to unlock SHAP, Feedback & What-If analysis.")

    # --- Interactive SOC Copilot Chat ---
    st.divider()
    st.markdown("### 5. 💬 Interactive SOC Copilot Chat (Gemini 3.5 Flash-Lite)")
    st.caption(
        "Ask follow-up questions about your live session alerts, top risks, MITRE tactics, or draft incident messages."
    )

    q1, q2, q3 = st.columns(3)
    quick_prompt = None
    if q1.button("📌 Summarize top 3 risks", width="stretch"):
        quick_prompt = "Summarize the top 3 security risks in this session's alerts."
    if q2.button("📣 Draft urgent Slack alert", width="stretch"):
        quick_prompt = "Draft a concise, urgent Slack message for the network engineering team based on the current alerts."
    if q3.button("🛡️ Suggest firewall rules", width="stretch"):
        quick_prompt = "Based on the targeted destination ports and MITRE techniques in this session, recommend immediate firewall mitigation rules."

    for msg in st.session_state.copilot_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    with st.form("copilot_chat_form", clear_on_submit=True):
        user_q = st.text_input(
            "Ask SentinelAI Copilot...",
            placeholder="e.g., Which destination port is getting hit the hardest right now?",
        )
        submitted = st.form_submit_button("Send", type="primary")

    active_question = quick_prompt or (user_q.strip() if submitted and user_q.strip() else None)
    if active_question:
        st.session_state.copilot_messages.append({"role": "user", "content": active_question})
        with st.spinner("SOC Copilot is analyzing session telemetry..."):
            try:
                reply = ask_soc_copilot(
                    question=active_question,
                    alerts_df=alerts,
                    scanned_df=scanned,
                    chat_history=st.session_state.copilot_messages[:-1],
                    api_key=active_api_key,
                )
                st.session_state.copilot_messages.append({"role": "assistant", "content": reply})
                log_audit_event("COPILOT_QUERY", f"Asked SOC Copilot: '{active_question[:80]}'")
                st.rerun()
            except Exception as e:
                st.error(f"Copilot error: {e}")

# ======================== TAB 4: AUDIT LOG & COMPLIANCE ========================
with tab_audit:
    st.subheader("📋 Persistent Analyst Audit Trail & Compliance Export")
    if st.session_state.audit_log:
        audit_df = pd.DataFrame(st.session_state.audit_log)

        a1, a2, a3 = st.columns([3, 1, 1])
        with a1:
            action_types = sorted(audit_df["Action"].unique().tolist())
            selected_actions = st.multiselect(
                "Filter by Action Type", options=action_types, default=action_types
            )
        with a2:
            st.write("")
            st.download_button(
                "⬇️ Export CSV",
                data=audit_df.to_csv(index=False).encode("utf-8"),
                file_name="sentinel_audit_log.csv",
                mime="text/csv",
                width="stretch",
            )
        with a3:
            st.write("")
            st.download_button(
                "⬇️ Export JSON",
                data=json.dumps(st.session_state.audit_log, indent=2).encode("utf-8"),
                file_name="sentinel_audit_log.json",
                mime="application/json",
                width="stretch",
            )

        filtered_audit = audit_df[audit_df["Action"].isin(selected_actions)]
        st.dataframe(filtered_audit, width="stretch", hide_index=True)
    else:
        st.info("No actions recorded yet. Scan a traffic batch to start your persistent audit trail.")