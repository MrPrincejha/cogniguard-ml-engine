"""
ml_engine/tests/test_orchestrator.py
====================================
Tests for Trust Fusion orchestration and Explainable AI (XAI) layers.
"""

import pytest
import time

def test_trust_fusion_confidence_weighting(client):
    """Verify that inverse-variance mathematically mutes low-confidence agents."""
    payload = {
        "session_id": "fuse_001",
        "user_id": "usr_test",
        "agent_scores": [
            # Agent 3: High Risk, High Certainty
            {"agent_id": "agent3", "risk_score": 0.90, "confidence": 0.99},
            # Agent 4: Low Risk, but essentially guessing
            {"agent_id": "agent4", "risk_score": 0.10, "confidence": 0.10}
        ],
        "session_event_count": 1
    }
    
    response = client.post("/ml/orchestrator/fuse", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    # Fusion should ignore Agent 4's guess and skew heavily toward Agent 3
    assert data["final_risk_score"] > 0.65
    assert data["recommended_action"] in ["BLOCK", "ESCALATE_SOC"]

def test_trust_fusion_temporal_decay(client):
    """Verify that stale sessions safely decay toward the uncertainty threshold."""
    base_payload = {
        "user_id": "usr_test",
        "agent_scores": [{"agent_id": "agent3", "risk_score": 0.10, "confidence": 0.95}],
        "session_event_count": 5
    }
    
    # Test 1: Fresh Session
    fresh_payload = {**base_payload, "session_id": "fresh", "session_start_timestamp": time.time()}
    fresh_res = client.post("/ml/orchestrator/fuse", json=fresh_payload).json()
    
    # Test 2: 45-minute-old stale session
    stale_payload = {**base_payload, "session_id": "stale", "session_start_timestamp": time.time() - 2700}
    stale_res = client.post("/ml/orchestrator/fuse", json=stale_payload).json()
    
    assert stale_res["temporal_decay_factor"] < 0.90
    # Stale trust should be lower than fresh trust
    assert stale_res["final_trust_score"] < fresh_res["final_trust_score"]

def test_explainer_feature_attribution(client, trained_models):
    """Verify SHAP explainer successfully generates mathematical attributions."""
    payload = {
        "session_id": "explain_001",
        "agent_id": "agent3",
        "feature_vector": {
            "transaction_amount": 500.0,
            "typing_speed_wpm": 60.0,
            "keystroke_timing_variance": 50.0,
            "mouse_entropy_bits": 3.0,
            "scroll_velocity_px_s": 200.0,
            "page_dwell_time_s": 5.0,
            "inter_arrival_time_s": 15.0,
            "session_elapsed_pct": 0.5,
            "failed_auth_attempts": 0,
            "geo_velocity_km_h": 0.0
        },
        "risk_score": 0.25,
        "top_k_features": 3,
        "include_counterfactuals": True,
        "include_narrative": True
    }
    
    response = client.post("/ml/orchestrator/explain", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert len(data["feature_contributions"]) <= 3
    assert data["narrative_summary"] != ""
    assert isinstance(data["base_value"], float)

def test_explainer_trust_narrative(client):
    """Verify generation of SOC analyst readable trust narrative."""
    payload = {
        "session_id": "trust_explain_001",
        "agent_risk_scores": {"agent3": 0.85, "agent4": 0.80},
        "agent_contributions": {"agent3": 0.60, "agent4": 0.40},
        "final_trust_score": 0.15,
        "final_risk_score": 0.85,
        "risk_level": "CRITICAL",
        "recommended_action": "BLOCK",
        "temporal_decay_factor": 0.98,
        "bayesian_trust_estimate": 0.20
    }
    
    response = client.post("/ml/orchestrator/explain/trust", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert "CRITICAL" in data["risk_narrative"]
    assert data["dominant_agent"] == "agent3"