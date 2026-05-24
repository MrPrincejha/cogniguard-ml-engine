"""
ml_engine/tests/test_agents.py
==============================
Tests for individual ML Agents (Financial Fraud and Cyber Threat).
Verifies training loops, inference latency, and mathematical detection limits.
"""

import pytest

# ─── AGENT 3 (FINANCIAL FRAUD) ───────────────────────────────────────────────

def test_agent3_training_endpoint(client, isolated_env):
    """Verify Agent 3 can train on synthetic data and serialize artifacts."""
    response = client.post("/ml/agent3/train", json={"force_retrain": True})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["auc_roc"] > 0.5  # Model must learn *something*

def test_agent3_inference_anomaly_detection(client, trained_models):
    """Verify Mahalanobis distance and XGBoost catch an obvious scripted attack."""
    payload = {
        "session_id": "test_fin_001",
        "user_id": "usr_test",
        "current_event": {
            "transaction_amount": 9500.0,  # Massive outlier
            "typing_speed_wpm": 280.0,     # Impossible human speed
            "keystroke_timing_variance": 5.0, # Robotic precision
            "mouse_entropy_bits": 0.2,     # Linear mouse path
            "scroll_velocity_px_s": 800.0,
            "page_dwell_time_s": 0.1,
            "inter_arrival_time_s": 0.5,
            "session_elapsed_pct": 0.05,
            "failed_auth_attempts": 0,
            "geo_velocity_km_h": 0.0
        },
        "session_history": []
    }
    
    response = client.post("/ml/agent3/score", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert data["risk_score"] > 0.50
    assert data["risk_level"] in ["HIGH", "CRITICAL"]
    assert data["mahalanobis_distance"] > 1.0  # Must trigger multivariate anomaly

# ─── AGENT 4 (CYBER THREAT) ──────────────────────────────────────────────────

def test_agent4_training_endpoint(client, isolated_env):
    """Verify Agent 4 Random Forest and Bayesian features train successfully."""
    response = client.post("/ml/agent4/train", json={"force_retrain": True})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["n_features"] > 10

def test_agent4_inference_rule_trigger(client, trained_models):
    """Verify hard rules (Impossible Travel & Brute Force) properly trigger."""
    payload = {
        "session_id": "test_threat_001",
        "user_id": "usr_test",
        "ip_address": "203.0.113.1",
        "device_fingerprint": "dev_test",
        "current_event": {
            "transaction_amount": 50.0,
            "typing_speed_wpm": 60.0,
            "keystroke_timing_variance": 40.0,
            "mouse_entropy_bits": 4.5,
            "scroll_velocity_px_s": 150.0,
            "page_dwell_time_s": 5.0,
            "inter_arrival_time_s": 20.0,
            "session_elapsed_pct": 0.5,
            "failed_auth_attempts": 5,      # Trigger 1: Brute Force
            "geo_velocity_km_h": 1500.0,    # Trigger 2: Impossible Travel
            "transaction_velocity": 0.5,
            "risk_accumulator": 0.2
        },
        "session_history": [],
        "known_user_ips": ["198.51.100.1"],
        "known_user_devices": ["dev_old"]
    }
    
    response = client.post("/ml/agent4/score", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert "IMPOSSIBLE_TRAVEL" in data["active_threat_patterns"]
    assert "AUTH_BRUTE_FORCE" in data["active_threat_patterns"]
    assert data["graph_anomaly_score"] > 0.0  # Must detect new IP/Device