import os
import pandas as pd
from google import genai
from google.genai import types

MITRE_MAP = {
    "DDOS": {
        "tactic": "TA0040: Impact",
        "technique": "T1498: Network Denial of Service",
        "subtechnique": "T1498.001: Direct Network Flood",
    },
    "DOS": {
        "tactic": "TA0040: Impact",
        "technique": "T1499: Endpoint Denial of Service",
        "subtechnique": "T1499.002: Service Exhaustion Flood",
    },
    "PORTSCAN": {
        "tactic": "TA0043: Reconnaissance",
        "technique": "T1595: Active Scanning",
        "subtechnique": "T1595.001: Scanning IP Blocks",
    },
    "BRUTE": {
        "tactic": "TA0006: Credential Access",
        "technique": "T1110: Brute Force",
        "subtechnique": "T1110.001: Password Guessing",
    },
    "BOT": {
        "tactic": "TA0011: Command and Control",
        "technique": "T1071: Application Layer Protocol",
        "subtechnique": "T1071.001: Web Protocols",
    },
    "WEB": {
        "tactic": "TA0001: Initial Access",
        "technique": "T1190: Exploit Public-Facing Application",
        "subtechnique": "N/A",
    },
}


def map_mitre_attack(prediction: str) -> dict:
    """Map a predicted network label to its MITRE ATT&CK tactic and technique."""
    label = str(prediction).strip().upper()
    if label == "BENIGN":
        return {
            "tactic": "None (Benign)",
            "technique": "None",
            "subtechnique": "N/A",
        }

    for key, info in MITRE_MAP.items():
        if key in label:
            return info

    return {
        "tactic": "TA0040: Impact",
        "technique": "T1498: Network Denial of Service",
        "subtechnique": "Unmapped Anomaly",
    }


def ask_soc_copilot(
    question: str,
    alerts_df: pd.DataFrame,
    scanned_df: pd.DataFrame,
    chat_history: list[dict],
    api_key: str | None = None,
) -> str:
    """Answer analyst questions grounded in live session telemetry using Gemini 3.5 Flash-Lite."""
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Missing GEMINI_API_KEY. Add it to .env or enter it in the sidebar.")

    total_flows = len(scanned_df)
    total_threats = len(alerts_df)

    if total_threats > 0:
        sev_counts = alerts_df["Severity"].value_counts().to_dict()
        verdict_counts = alerts_df["Analyst Verdict"].value_counts().to_dict()
        mitre_counts = alerts_df["MITRE Technique"].value_counts().to_dict()
        top_ports = alerts_df["Destination Port"].value_counts().head(5).to_dict()
        sample_alerts = alerts_df.head(10)[
            [
                "Alert ID",
                "Timestamp",
                "Prediction",
                "Confidence",
                "Severity",
                "MITRE Technique",
                "Destination Port",
                "Analyst Verdict",
            ]
        ].to_string(index=False)
    else:
        sev_counts, verdict_counts, mitre_counts, top_ports = {}, {}, {}, {}
        sample_alerts = "No threats detected yet in this session."

    history_text = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in chat_history[-6:]
    )

    prompt = f"""You are SentinelAI's Senior SOC Copilot assisting a cybersecurity analyst.
Use ONLY the live session telemetry below to answer the analyst's request concisely, accurately, and practically.

=== LIVE SESSION TELEMETRY ===
Total Flows Scanned: {total_flows}
Total Threats Flagged: {total_threats}
Severity Breakdown: {sev_counts}
Analyst Verdicts: {verdict_counts}
MITRE ATT&CK Techniques: {mitre_counts}
Top Targeted Destination Ports: {top_ports}

Recent Flagged Alerts (up to 10):
{sample_alerts}

=== RECENT CONVERSATION ===
{history_text}

=== ANALYST REQUEST ===
{question}
"""

    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3),
    )
    return response.text