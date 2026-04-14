from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from joblib import load
from pathlib import Path
import numpy as np
from collections import Counter

# ---------------- Models ----------------
class LogEntry(BaseModel):
    ip: str
    api_calls: int
    file_ops: int
    reg_ops: int
    net_ops: int
    is_anomaly: Optional[bool] = None

class MetricsResponse(BaseModel):
    total_logs: int
    total_anomalies: int
    top_ips: List[str]

# ---------------- App ----------------
app = FastAPI(title="Cloud Security Backend")

# AFTER
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "null",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

LOGS: List[LogEntry] = []

# ---------------- Load model ----------------
MODEL = None
model_path = Path(__file__).parent / "model_iforest.pkl"
if model_path.exists():
    MODEL = load(model_path)
    print("✅ ML model loaded from", model_path)
else:
    print("⚠️ model_iforest.pkl not found – anomalies will be False")

def predict_anomaly(entry: LogEntry) -> bool:
    if MODEL is None:
        return False
    x = np.array([[entry.api_calls, entry.file_ops, entry.reg_ops, entry.net_ops]])
    pred = MODEL.predict(x)  # -1 = anomaly, 1 = normal
    return bool(pred[0] == -1)

# ---------------- Endpoints ----------------
@app.get("/")
def root():
    return {"status": "ok", "message": "Cloud Security Backend running"}

@app.get("/metrics", response_model=MetricsResponse)
def get_metrics():
    total_logs = len(LOGS)
    total_anomalies = sum(1 for log in LOGS if log.is_anomaly)

    anomaly_ips = [log.ip for log in LOGS if log.is_anomaly]
    counter = Counter(anomaly_ips)
    top_ips = [ip for ip, _ in counter.most_common(5)]

    return MetricsResponse(
        total_logs=total_logs,
        total_anomalies=total_anomalies,
        top_ips=top_ips,
    )

@app.get("/logs", response_model=List[LogEntry])
def get_logs():
    return LOGS

@app.post("/add-log", response_model=LogEntry)
def add_log(entry: LogEntry):
    entry.is_anomaly = predict_anomaly(entry)
    LOGS.append(entry)
    return entry
