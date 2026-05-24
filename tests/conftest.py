"""
ml_engine/tests/conftest.py
===========================
Pytest fixtures and configuration for the ML Engine test suite.
Ensures tests run in a completely isolated, ephemeral environment.
"""

import os
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

# Must set environment variables BEFORE importing config to ensure isolation
os.environ["ML_ENVIRONMENT"] = "development"
os.environ["ML_AGENT3_AUTO_TRAIN"] = "false"
os.environ["ML_AGENT4_AUTO_TRAIN"] = "false"
os.environ["ML_AUTO_GENERATE_SYNTHETIC_DATA"] = "false"

from config import settings
from main import app
from data.generate_synthetic import run_generation_pipeline, SyntheticDataConfig
from agents.agent3_financial import financial_registry
from agents.agent4_threat import threat_registry

@pytest.fixture(scope="session")
def isolated_env(tmp_path_factory):
    """
    Creates a temporary file system for test data and models.
    Generates a micro-dataset (200 rows) for rapid test execution.
    """
    temp_dir = tmp_path_factory.mktemp("cogniguard_test")
    data_dir = temp_dir / "data"
    model_dir = temp_dir / "models"
    
    # Override global settings safely
    settings.data_dir = data_dir
    settings.model_dir = model_dir
    settings.agent3_model_path = model_dir / "agent3_xgb.pkl"
    settings.agent4_model_path = model_dir / "agent4_rf.pkl"
    settings.synthetic_normal_path = data_dir / "synthetic_normal.csv"
    settings.synthetic_fraud_path = data_dir / "synthetic_fraud.csv"
    settings.synthetic_coercion_path = data_dir / "synthetic_coercion.csv"

    # Generate tiny dataset for fast testing
    cfg = SyntheticDataConfig(
        n_normal=200, n_fraud=50, n_coercion=20,
        output_dir=data_dir
    )
    run_generation_pipeline(cfg)
    
    yield temp_dir

@pytest.fixture(scope="session")
def client(isolated_env):
    """Provides a synchronous TestClient for FastAPI endpoints."""
    with TestClient(app) as c:
        yield c

@pytest.fixture(scope="session")
def trained_models(client, isolated_env):
    """Ensures models are trained once per test session before inference tests run."""
    # Force train Agent 3
    client.post("/ml/agent3/train", json={"force_retrain": True})
    financial_registry.initialize()
    
    # Force train Agent 4
    client.post("/ml/agent4/train", json={"force_retrain": True})
    threat_registry.initialize()