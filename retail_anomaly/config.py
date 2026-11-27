"""Central paths, constants and default settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
TRANSACTIONS = DATA_DIR / "transactions.csv"
SCORED = OUTPUT_DIR / "scored_transactions.csv"
ALERTS = OUTPUT_DIR / "alerts.csv"
FEEDBACK = OUTPUT_DIR / "review_feedback.csv"
MODEL = OUTPUT_DIR / "engine.joblib"
METRICS_JSON = OUTPUT_DIR / "model_metrics.json"
DB_PATH = OUTPUT_DIR / "retail_security.db"
SETTINGS = OUTPUT_DIR / "settings.json"
OUTBOX = OUTPUT_DIR / "email_outbox"

# Real Delhi neighbourhoods so the interactive map is meaningful (lat, lon, area).
STORES = {
    "DEL-NORTH": (28.7380, 77.0822, "Rohini"),
    "DEL-SOUTH": (28.5245, 77.2066, "Saket"),
    "DEL-EAST": (28.6304, 77.2773, "Laxmi Nagar"),
    "DEL-WEST": (28.6219, 77.0878, "Janakpuri"),
    "DEL-CENTRAL": (28.6315, 77.2167, "Connaught Place"),
}

# Risk score is 0-100. Bands used everywhere (dashboard, emails, reports).
RISK_BANDS = [(75, "Critical"), (55, "High"), (30, "Medium"), (0, "Low")]
BAND_COLORS = {"Critical": "#e5484d", "High": "#f76b15", "Medium": "#f5c518", "Low": "#30a46c"}

DEFAULT_SETTINGS = {
    "alert_risk": 55.0,            # transactions with risk >= this become alerts
    "critical_risk": 75.0,         # risk >= this is "Critical" and can trigger emails
    "contamination": 0.01,
    "review_cost": 60.0,           # Rs per alert reviewed (used by weekly threshold tuning)
    "loss_per_fraud": 1800.0,      # Rs average loss per true anomaly
    "email_auto": True,            # automatically email/outbox new critical alerts
    "email_min_risk": 75.0,
    "email_throttle_minutes": 5,
    "smtp_host": "", "smtp_port": 587, "smtp_user": "", "smtp_password": "", "smtp_tls": True,
    "email_from": "", "email_to": "",
    "claude_model": "claude-sonnet-5-5",
    "last_email_ts": 0.0,
}


def band(risk: float) -> str:
    for cut, name in RISK_BANDS:
        if risk >= cut:
            return name
    return "Low"
