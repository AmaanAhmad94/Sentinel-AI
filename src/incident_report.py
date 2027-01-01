import os
import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()


def generate_incident_report(
    prediction: str,
    confidence: float,
    severity: str,
    dest_port,
    flow_duration,
    shap_df: pd.DataFrame,
    api_key: str | None = None,
) -> str:
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError(
            "GEMINI_API_KEY not found. Add it to your .env file or paste it in the sidebar."
        )

    top_features_text = "\n".join(
        f"- {row['Feature']}: value={row['Flow Value']}, SHAP impact={row['SHAP Impact']}"
        for _, row in shap_df.iterrows()
    )

    prompt = f"""You are a SOC (Security Operations Center) analyst assistant for SentinelAI, an educational cyber threat detection prototype.

Analyze this flagged network flow and write a concise, structured incident report:
- Predicted Threat: {prediction}
- Confidence: {confidence}%
- Severity: {severity}
- Destination Port: {dest_port}
- Flow Duration: {flow_duration}

Top SHAP Feature Drivers (positive impact pushed the model toward flagging this threat):
{top_features_text}

Format your response with exactly these 3 short sections:
1. **Incident Summary** (2-3 sentences explaining what was detected)
2. **Why It Was Flagged** (translate the top 3-4 SHAP features into plain networking terms)
3. **Recommended Remediation Steps** (3-4 concrete, actionable defensive steps for a network/cloud engineer)

Keep the tone professional, concise, and clear."""

    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text
