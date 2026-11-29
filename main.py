import hashlib
import json
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, Field

import baf_utils  # memastikan modul clean() terdeteksi saat joblib.load

# 1. Static Security Key (Header: x-api-key)
API_KEY = "rahasia-baf-2026"
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing x-api-key",
        )
    return api_key


# 2. Load model .joblib & metadata
MODEL_PATH = Path("models/baf_lgbm_pipeline.joblib")
META_PATH = Path("models/metadata.json")

model = joblib.load(MODEL_PATH)
meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}

MODEL_NAME = meta.get("model_name", "baf-lgbm")
# Ambil versi dari metadata, atau otomatis pakai 12 karakter hash file .joblib
MODEL_VERSION = meta.get(
    "model_version",
    hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12],
)
THRESHOLD = float(meta.get("threshold", 0.05))

app = FastAPI(
    title="BAF Fraud Detection API",
    description="API deteksi penipuan pembukaan rekening (Kasus A - BAF Base)",
    version=MODEL_VERSION,
)


# 3. Skema Input (24 Mandatory + 6 Optional sesuai baf_utils.py)
class ApplicationInput(BaseModel):
    # --- 24 Mandatory Features ---
    income: float = Field(..., examples=[0.8])
    name_email_similarity: float = Field(..., examples=[0.55])
    customer_age: int = Field(..., examples=[30])
    days_since_request: float = Field(..., examples=[0.01])
    payment_type: str = Field(..., examples=["AA"])
    zip_count_4w: int = Field(..., examples=[1200])
    velocity_6h: float = Field(..., examples=[5000.0])
    velocity_24h: float = Field(..., examples=[4500.0])
    velocity_4w: float = Field(..., examples=[4000.0])
    bank_branch_count_8w: int = Field(..., examples=[10])
    date_of_birth_distinct_emails_4w: int = Field(..., examples=[2])
    employment_status: str = Field(..., examples=["CA"])
    credit_risk_score: int = Field(..., examples=[150])
    email_is_free: int = Field(..., examples=[1])
    housing_status: str = Field(..., examples=["BA"])
    phone_home_valid: int = Field(..., examples=[1])
    phone_mobile_valid: int = Field(..., examples=[1])
    has_other_cards: int = Field(..., examples=[0])
    proposed_credit_limit: float = Field(..., examples=[500.0])
    foreign_request: int = Field(..., examples=[0])
    source: str = Field(..., examples=["INTERNET"])
    device_os: str = Field(..., examples=["windows"])
    keep_alive_session: int = Field(..., examples=[1])
    device_fraud_count: int = Field(..., examples=[0])

    # --- 6 Optional Features (kode kosong = -1 di baf_utils.py) ---
    intended_balcon_amount: Optional[float] = Field(-1.0, examples=[-1.0])
    prev_address_months_count: Optional[int] = Field(-1, examples=[-1])
    bank_months_count: Optional[int] = Field(-1, examples=[-1])
    current_address_months_count: Optional[int] = Field(-1, examples=[24])
    session_length_in_minutes: Optional[float] = Field(-1.0, examples=[5.5])
    device_distinct_emails_8w: Optional[int] = Field(-1, examples=[1])


# 4. Skema Output (sesuai Response case_A)
class PredictionResponse(BaseModel):
    model_name: str
    model_version: str
    fraud_score: float
    is_fraud: bool
    threshold: float


# 5. Endpoint /predict
@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: ApplicationInput,
    _: str = Depends(verify_api_key),
):
    data = payload.model_dump()

    # Antisipasi jika user mengirim null (None) pada field optional
    optional_cols = baf_utils.MISSING_IS_MINUS1 + baf_utils.MISSING_IF_NEGATIVE
    for col in optional_cols:
        if data[col] is None:
            data[col] = -1

    df = pd.DataFrame([data])
    score = float(model.predict_proba(df)[:, 1][0])

    return PredictionResponse(
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        fraud_score=score,
        is_fraud=score >= THRESHOLD,
        threshold=THRESHOLD,
    )