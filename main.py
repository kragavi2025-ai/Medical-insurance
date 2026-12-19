from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = BASE_DIR / "insurance_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

USD_TO_INR = 84.0
VALID_REGIONS = {"northeast", "northwest", "southeast", "southwest"}

# -----------------------------------------------------------------------------
# FastAPI App
# -----------------------------------------------------------------------------
app = FastAPI(title="MediCost Pro", version="1.0.0")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# -----------------------------------------------------------------------------
# Load Existing ML Artifacts
# -----------------------------------------------------------------------------
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    LOAD_ERROR = None
except Exception as exc:
    model = None
    scaler = None
    LOAD_ERROR = str(exc)


# -----------------------------------------------------------------------------
# Request Schema
# -----------------------------------------------------------------------------
class PredictionRequest(BaseModel):
    age: int = Field(..., ge=18, le=65)
    gender: str
    bmi: float = Field(..., ge=10.0, le=60.0)
    children: int = Field(..., ge=0, le=5)
    smoker: bool
    region: str
    currency: Literal["USD", "INR"] = "USD"

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, value: str) -> str:
        norm = value.strip().lower()
        if norm not in {"male", "female"}:
            raise ValueError("gender must be 'Male' or 'Female'")
        return norm

    @field_validator("region")
    @classmethod
    def validate_region(cls, value: str) -> str:
        norm = value.strip().lower()
        if norm not in VALID_REGIONS:
            raise ValueError(f"region must be one of {sorted(VALID_REGIONS)}")
        return norm


# -----------------------------------------------------------------------------
# Inference Helper (Exact Feature Engineering Preserved)
# -----------------------------------------------------------------------------
def predict_annual_usd(
    age: int,
    sex_num: int,
    bmi: float,
    children: int,
    smoker_num: int,
    region: str,
) -> float:
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifacts failed to load: {LOAD_ERROR}",
        )

    obese = 1 if bmi >= 30 else 0
    smoker_obese = smoker_num * obese

    df_in = pd.DataFrame(
        {
            "age": age,
            "sex": sex_num,
            "bmi": bmi,
            "children": children,
            "smoker": smoker_num,
            "region_northwest": 1 if region == "northwest" else 0,
            "region_southeast": 1 if region == "southeast" else 0,
            "region_southwest": 1 if region == "southwest" else 0,
            "obese": obese,
            "smoker_obese": smoker_obese,
        },
        index=[0],
    )
    df_in[["age", "bmi", "children"]] = scaler.transform(
        df_in[["age", "bmi", "children"]]
    )
    return max(1200.0, float(model.predict(df_in)[0]))


def get_risk_status(annual_usd: float) -> str:
    if annual_usd < 10000.0:
        return "Low"
    if annual_usd < 25000.0:
        return "Moderate"
    return "High"


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def read_root():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(str(index_path), media_type="text/html")


@app.get("/health")
async def health():
    return {
        "status": "ok" if model is not None and scaler is not None else "error",
        "artifacts_loaded": model is not None and scaler is not None,
    }


@app.post("/predict")
async def predict(payload: PredictionRequest):
    sex_num = 1 if payload.gender == "male" else 0
    smoker_num = 1 if payload.smoker else 0

    annual_usd = predict_annual_usd(
        age=payload.age,
        sex_num=sex_num,
        bmi=payload.bmi,
        children=payload.children,
        smoker_num=smoker_num,
        region=payload.region,
    )
    monthly_usd = annual_usd / 12.0

    annual_inr = annual_usd * USD_TO_INR
    monthly_inr = monthly_usd * USD_TO_INR

    is_inr = payload.currency == "INR"
    annual_cost = annual_inr if is_inr else annual_usd
    monthly_cost = monthly_inr if is_inr else monthly_usd

    return {
        "annual_cost": round(annual_cost, 2),
        "monthly_cost": round(monthly_cost, 2),
        "annual_cost_usd": round(annual_usd, 2),
        "monthly_cost_usd": round(monthly_usd, 2),
        "annual_cost_inr": round(annual_inr, 2),
        "monthly_cost_inr": round(monthly_inr, 2),
        "currency": payload.currency,
        "risk_status": get_risk_status(annual_usd),
    }
