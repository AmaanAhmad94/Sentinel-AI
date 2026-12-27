# SentinelAI - AI-Based Cyber Threat Detection Framework

> **Prototype Disclaimer:** SentinelAI is an educational and demonstration prototype trained on a lab-captured CICIDS2017 DDoS sample. High benchmark accuracy on lab datasets does not guarantee real-world intrusion detection performance.

SentinelAI is an end-to-end Machine Learning, Explainable AI (SHAP), Generative AI (Gemini Flash), and Cloud/DevOps prototype for analyzing network flow traffic, flagging DDoS threats, explaining model decisions, and generating structured SOC incident reports.

## Architecture

1. **Data Cleaning (`src/data_cleaning.py`):** Drops IDs, IPs, NaNs, Infs, duplicates, and constant columns (69 features, 50,000-row stratified sample).
2. **ML Model (`src/train_model.py`):** 80/20 stratified split + Random Forest (`class_weight="balanced"`), saved to `models/rf_model.joblib`.
3. **Dashboard (`app.py`):** Streamlit UI with traffic replay, CSV upload, KPIs, charts, and alert history.
4. **Explainability (`src/explainability.py`):** SHAP TreeExplainer showing top feature drivers per flagged alert.
5. **AI Incident Reports (`src/incident_report.py`):** Gemini 2.5 Flash generating SOC summaries and remediation steps.
6. **DevOps & Cloud:** pytest unit tests, GitHub Actions CI, Dockerfile, and Terraform config for Google Cloud Run.

## Model Performance (CICIDS2017 Friday DDoS Sample)

Evaluated on an unseen **10,000-row stratified test split** (40,000 train / 10,000 test):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| BENIGN | 0.9986 | 1.0000 | 0.9993 | 4,262 |
| DDoS | 1.0000 | 0.9990 | 0.9995 | 5,738 |
| **Overall Accuracy** | - | - | **0.9994** | **10,000** |

* **Confusion Matrix:** 4,262 true benign (0 false positives), 5,732 true DDoS (6 false negatives).
* **Leakage Check:** No single feature dominates (`Avg Fwd Segment Size` at 10.4%, `Destination Port` at 4.4%).

## Quickstart

### Run Locally / Codespaces
```bash
pip install -r requirements.txt
echo 'GEMINI_API_KEY="your_api_key_here"' > .env
streamlit run app.py
```

### Run Unit Tests
```bash
pytest -v
```

### Run with Docker
```bash
docker build -t sentinel-ai .
docker run -p 8080:8080 -e GEMINI_API_KEY="your_api_key_here" sentinel-ai
```

### Deploy to Google Cloud Run (Terraform)
```bash
cd terraform
terraform init
terraform apply -var="project_id=YOUR_GCP_PROJECT" -var="image_url=YOUR_ARTIFACT_REGISTRY_IMAGE"
```
