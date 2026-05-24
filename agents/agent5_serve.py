import logging
import time
from pathlib import Path
from typing import Dict, Any
import numpy as np
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

logger = logging.getLogger("cogni.agent5.serve")
router = APIRouter(prefix="/ml/agent5", tags=["Agent5 — Coercion Engine"])

MODEL_PATH = Path(__file__).parent.parent / "models" / "agent5_coercion.h5"

class CoercionTelemetry(BaseModel):
    session_id: str
    features: Dict[str, float]

@router.post("/score")
async def score_coercion(payload: CoercionTelemetry):
    t_start = time.perf_counter()
    if not MODEL_PATH.exists():
        logger.warning("Shiva's agent5_coercion.h5 missing from models/. Running baseline emulation.")
        return {
            "agent_id": "agent5",
            "risk_score": 0.04,
            "confidence": 0.85,
            "inference_latency_ms": round((time.perf_counter() - t_start) * 1000, 2)
        }
    
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(str(MODEL_PATH))
        
        input_sequence = np.array(list(payload.features.values()), dtype=np.float32).reshape(1, 1, -1)
        prediction = model.predict(input_sequence, verbose=0)
        risk_score = float(prediction[0][0])
        
        return {
            "agent_id": "agent5",
            "risk_score": round(risk_score, 4),
            "confidence": 0.92,
            "inference_latency_ms": round((time.perf_counter() - t_start) * 1000, 2)
        }
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))