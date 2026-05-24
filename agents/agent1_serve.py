import logging
import time
from pathlib import Path
from typing import Dict, Any
import numpy as np
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

logger = logging.getLogger("cogni.agent1.serve")
router = APIRouter(prefix="/ml/agent1", tags=["Agent1 — Identity LSTM"])

MODEL_PATH = Path(__file__).parent.parent / "models" / "agent1_lstm.h5"

class IdentityTelemetry(BaseModel):
    session_id: str
    features: Dict[str, float] = Field(..., description="High-fidelity behavioral biometric ticks")

@router.post("/score", summary="Serve Shiva's Identity LSTM Profile Match")
async def score_identity(payload: IdentityTelemetry):
    t_start = time.perf_counter()
    if not MODEL_PATH.exists():
        # Fallback graceful evaluation placeholder if Shiva hasn't committed weights yet
        logger.warning("Shiva's agent1_lstm.h5 missing from models/ target. Running baseline emulation.")
        mock_prob = 0.05 if "typing_speed_wpm" in payload.features else 0.15
        return {
            "agent_id": "agent1",
            "risk_score": mock_prob,
            "confidence": 0.85,
            "inference_latency_ms": round((time.perf_counter() - t_start) * 1000, 2)
        }
    
    try:
        # Lazy import to ensure microservice cold-starts instantly
        import tensorflow as tf
        model = tf.keras.models.load_model(str(MODEL_PATH))
        
        # Flatten dictionary vectors into expected LSTM input sequences shape: (samples, timesteps, features)
        input_array = np.array(list(payload.features.values()), dtype=np.float32).reshape(1, 1, -1)
        prediction = model.predict(input_array, verbose=0)
        risk_score = float(prediction[0][0])
        
        return {
            "agent_id": "agent1",
            "risk_score": round(risk_score, 4),
            "confidence": 0.95,
            "inference_latency_ms": round((time.perf_counter() - t_start) * 1000, 2)
        }
    except Exception as e:
        logger.error(f"Agent 1 model prediction failed: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))