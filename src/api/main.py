
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ==========================================
# 1. CONFIGURACION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "random.joblib"

FEATURE_NAMES = [
    "age",
    "default",
    "cons.price.idx",
    "cons.conf.idx",
    "y"
]

# ==========================================
# 2. CARGAR MODELO
# ==========================================

if not MODEL_PATH.exists():
    raise RuntimeError(f"Modelo no encontrado: {MODEL_PATH}")

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
threshold = artifact["threshold"]
model_version = artifact["model_version"]

# ==========================================
# 3. CREAR APLICACION
# ==========================================

app = FastAPI(
    title="Fraud AI API",
    description="API para detección de fraude en seguros",
    version="1.0.0"
)

# ==========================================
# 4. DEFINIR ESTRUCTURA DE ENTRADA
# ==========================================

class ClaimRequest(BaseModel):

    claim_id: str = Field(min_length=1, max_length=50)

    claim_amount: float = Field(gt=0)

    vehicle_age: int = Field(ge=0, le=100)

    days_to_report: int = Field(ge=0, le=365)

    previous_claims: int = Field(ge=0)

    policy_tenure: int = Field(ge=0)

    repair_cost_ratio: float = Field(ge=0)

    police_report: int = Field(ge=0, le=1)


# ==========================================
# 5. ENDPOINT HEALTH
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_version": model_version
    }


# ==========================================
# 6. INFORMACION DEL MODELO
# ==========================================

@app.get("/model-info")
def model_info():

    return {
        "model_type": artifact["model_type"],
        "model_version": model_version,
        "threshold": threshold,
        "features": FEATURE_NAMES
    }


# ==========================================
# 7. PREDICCION
# ==========================================

@app.post("/predict")
def predict(claim: ClaimRequest):

    try:

        input_data = pd.DataFrame(
            [{
                feature: getattr(claim, feature)
                for feature in FEATURE_NAMES
            }]
        )

        # Obtener probabilidad
        probability = model.predict_proba(
            input_data
        )[0][1]

        # Aplicar umbral seleccionado
        prediction = int(
            probability >= threshold
        )

        decision = (
            "FRAUD_ALERT"
            if prediction == 1
            else "NO_FRAUD_ALERT"
        )

        return {
            "claim_id": claim.claim_id,
            "fraud_probability": round(
                float(probability), 4
            ),
            "threshold": threshold,
            "prediction": prediction,
            "decision": decision,
            "model_version": model_version
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )
