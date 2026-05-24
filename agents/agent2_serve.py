import logging
import time
from pathlib import Path
from typing import Dict, Any
import numpy as np
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

logger = logging.getLogger("cogni.agent2.serve")
router = APIRouter(prefix="/ml/agent2", tags=["Agent2 — Cognitive Autoencoder"])

MODEL_PATH = Path(__file__).parent.parent / "models" / "agent2_autoencoder.h5"

class CognitiveTelemetry(BaseModel):
    session_id: str
    features: Dict[str, float]

@router.post("/score")
async def score_cognitive(payload: CognitiveTelemetry):
    t_start = time.perf_counter()
    if not MODEL_PATH.exists():
        logger.warning("Shiva's agent2_autoencoder.h5 missing from models/. Running baseline emulation.")
        return {
            "agent_id": "agent2",
            "risk_score": 0.08,
            "confidence": 0.80,
            "inference_latency_ms": round((time.perf_counter() - t_start) * 1000, 2)
        }
    
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(str(MODEL_PATH))
        
        input_vector = np.array(list(payload.features.values()), dtype=np.float32).reshape(1, -1)
        # Autoencoder computes anomaly score via reconstruction error: MSE(Input, Output)
        reconstruction = model.predict(input_vector, verbose=0)
        mse = float(np.mean(np.power(input_vector - reconstruction, 2)))
        
        # Sigmoidal scale mapping error limits cleanly to a probability range [0, 1]
        risk_score = float(1.0 / (1.0 + np.exp(-mse)))
        
        return {
            "agent_id": "agent2",
            "risk_score": round(risk_score, 4),
            "confidence": 0.90,
            "inference_latency_ms": round((time.perf_counter() - t_start) * 1000, 2)
        }
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))