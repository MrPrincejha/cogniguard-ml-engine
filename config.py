"""
ml_engine/config.py
=====================
CogniGuard ML Engine — Centralized Configuration

PURPOSE:
    Single source of truth for all ml_engine environment variables,
    model paths, inference parameters, and runtime toggles.

    Uses Pydantic BaseSettings for:
    - Automatic environment variable binding
    - Type validation and coercion
    - .env file loading
    - Nested configuration support

USAGE:
    from config import settings

    model_path = settings.agent3_model_path
    debug = settings.debug

ENVIRONMENT VARIABLES:
    All settings can be overridden via environment variables.
    Prefix: ML_ (e.g. ML_DEBUG=true, ML_LOG_LEVEL=DEBUG)
    Or via .env file at ml_engine root.

ARCHITECTURE:
    - MLEngineSettings: root settings class (singleton via lru_cache)
    - Nested sub-configs for agent, fusion, and data parameters
    - Computed properties for dynamic path resolution
    - Validation hooks for path existence and parameter ranges
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional  # Added Any here!

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings

# ─────────────────────────────────────────────────────────────────────────────
# BASE PATHS
# ─────────────────────────────────────────────────────────────────────────────

_ML_ENGINE_ROOT = Path(__file__).parent.resolve()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN SETTINGS CLASS
# ─────────────────────────────────────────────────────────────────────────────

class MLEngineSettings(BaseSettings):
    """
    Centralized configuration for CogniGuard ML Engine.

    All fields bindable via environment variables with ML_ prefix.
    Example: ML_LOG_LEVEL=DEBUG, ML_AGENT3_AUTO_TRAIN=false
    """

    model_config = {
        "env_prefix": "ML_",
        "env_file": str(_ML_ENGINE_ROOT / ".env"),
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }

    # ── Service Identity ───────────────────────────────────────────────────
    service_name: str = Field(
        default="cogni-ml-engine",
        description="Service name for logging and tracing",
    )
    service_version: str = Field(default="1.0.0")
    environment: Literal["development", "staging", "production"] = Field(
        default="development",
        description="Runtime environment",
    )

    # ── API Configuration ──────────────────────────────────────────────────
    host: str = Field(default="0.0.0.0", description="FastAPI bind host")
    port: int = Field(default=8001, ge=1024, le=65535, description="FastAPI port")
    workers: int = Field(default=2, ge=1, le=16, description="Uvicorn worker count")
    reload: bool = Field(default=False, description="Hot reload (dev only)")
    api_prefix: str = Field(default="/ml", description="Global API prefix")
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:8000"],
        description="Allowed CORS origins",
    )

    # ── Logging ───────────────────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
    )
    log_format: str = Field(
        default="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    log_json: bool = Field(
        default=False,
        description="Use JSON structured logging (recommended for production)",
    )

    # ── Debug ─────────────────────────────────────────────────────────────
    debug: bool = Field(default=False)

    # ── Directory Paths ────────────────────────────────────────────────────
    model_dir: Path = Field(
        default=_ML_ENGINE_ROOT / "models",
        description="Directory for trained model artifacts",
    )
    data_dir: Path = Field(
        default=_ML_ENGINE_ROOT / "data",
        description="Directory for synthetic datasets",
    )

    # ── Model Paths (derived from model_dir by default) ────────────────────
    agent3_model_path: Path = Field(
        default=_ML_ENGINE_ROOT / "models" / "agent3_xgb.pkl",
        description="Agent3 XGBoost financial fraud model path",
    )
    agent4_model_path: Path = Field(
        default=_ML_ENGINE_ROOT / "models" / "agent4_rf.pkl",
        description="Agent4 Random Forest threat model path",
    )
    # Paths for Shiva's models (not trained by us — loaded from disk)
    agent1_model_path: Path = Field(
        default=_ML_ENGINE_ROOT / "models" / "agent1_lstm.h5",
    )
    agent2_model_path: Path = Field(
        default=_ML_ENGINE_ROOT / "models" / "agent2_autoencoder.h5",
    )
    agent5_model_path: Path = Field(
        default=_ML_ENGINE_ROOT / "models" / "agent5_coercion.h5",
    )

    # ── Synthetic Data Paths ───────────────────────────────────────────────
    synthetic_normal_path: Path = Field(
        default=_ML_ENGINE_ROOT / "data" / "synthetic_normal.csv",
    )
    synthetic_fraud_path: Path = Field(
        default=_ML_ENGINE_ROOT / "data" / "synthetic_fraud.csv",
    )
    synthetic_coercion_path: Path = Field(
        default=_ML_ENGINE_ROOT / "data" / "synthetic_coercion.csv",
    )

    # ── Auto-Training Flags ────────────────────────────────────────────────
    agent3_auto_train: bool = Field(
        default=True,
        description="Auto-train agent3 if no model found at startup",
    )
    agent4_auto_train: bool = Field(
        default=True,
        description="Auto-train agent4 if no model found at startup",
    )
    auto_generate_synthetic_data: bool = Field(
        default=True,
        description="Auto-generate synthetic data if CSVs not found at startup",
    )

    # ── Synthetic Data Generation Parameters ──────────────────────────────
    synthetic_n_normal: int = Field(default=5000, ge=100)
    synthetic_n_fraud: int = Field(default=1500, ge=100)
    synthetic_n_coercion: int = Field(default=800, ge=100)
    synthetic_random_seed: int = Field(default=42)

    # ── Agent3 (Financial) ML Parameters ──────────────────────────────────
    agent3_n_estimators: int = Field(default=300, ge=10, le=2000)
    agent3_max_depth: int = Field(default=6, ge=2, le=15)
    agent3_learning_rate: float = Field(default=0.05, ge=0.001, le=1.0)
    agent3_subsample: float = Field(default=0.8, ge=0.1, le=1.0)
    agent3_mahal_threshold_pct: float = Field(
        default=95.0, ge=50.0, le=99.9,
        description="Percentile threshold for Mahalanobis anomaly detection",
    )
    agent3_risk_fusion_weight: float = Field(
        default=0.70,
        description="Weight of XGBoost score in agent3 composite risk (rest = Mahalanobis)",
    )

    # ── Agent4 (Threat) ML Parameters ─────────────────────────────────────
    agent4_n_estimators: int = Field(default=400, ge=10, le=2000)
    agent4_max_depth: int = Field(default=12, ge=2, le=20)
    agent4_min_samples_split: int = Field(default=10, ge=2)
    agent4_min_samples_leaf: int = Field(default=5, ge=1)
    agent4_bayes_prior: float = Field(
        default=0.05,
        ge=0.001, le=0.5,
        description="Prior threat probability for new sessions",
    )
    agent4_rf_weight: float = Field(
        default=0.55,
        description="RF contribution to composite threat score",
    )
    agent4_bayesian_weight: float = Field(
        default=0.25,
        description="Bayesian contribution to composite threat score",
    )
    agent4_graph_weight: float = Field(
        default=0.20,
        description="Graph anomaly contribution to composite threat score",
    )

    # ── Trust Fusion Parameters ────────────────────────────────────────────
    fusion_method: Literal["confidence_aware", "weighted_average", "min_pool"] = Field(
        default="confidence_aware",
        description="Multi-agent fusion strategy",
    )
    fusion_agent1_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    fusion_agent2_weight: float = Field(default=0.20, ge=0.0, le=1.0)
    fusion_agent3_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    fusion_agent4_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    fusion_agent5_weight: float = Field(default=0.10, ge=0.0, le=1.0)
    fusion_decay_lambda: float = Field(
        default=0.001,
        description="Temporal trust decay rate λ (T(t) = T₀ * e^(-λ*t))",
    )
    fusion_bayes_trust_prior: float = Field(
        default=0.85,
        ge=0.0, le=1.0,
        description="Initial trust prior for new sessions",
    )
    fusion_min_agents: int = Field(
        default=2,
        ge=1,
        description="Minimum agents required for confident fusion",
    )
    fusion_disagreement_threshold: float = Field(
        default=0.35,
        description="Agent score std above which min-pool blending activates",
    )

    # ── Explainability Parameters ──────────────────────────────────────────
    explainer_use_shap: bool = Field(
        default=True,
        description="Use SHAP library if available",
    )
    explainer_kernel_n_samples: int = Field(
        default=512,
        ge=64,
        description="Number of coalition samples for kernel SHAP approximation",
    )
    explainer_cache_ttl_s: int = Field(
        default=300,
        ge=0,
        description="Explanation cache TTL in seconds (0 = no cache)",
    )
    explainer_cache_max_size: int = Field(default=500, ge=10)
    explainer_default_top_k: int = Field(
        default=8,
        ge=1, le=20,
        description="Default number of top features in explanations",
    )

    # ── Inference Performance ──────────────────────────────────────────────
    inference_timeout_s: float = Field(
        default=5.0,
        description="Per-request inference timeout in seconds",
    )
    max_session_history_events: int = Field(
        default=50,
        description="Maximum session history events to process per request",
    )

    # ── Backend Communication ──────────────────────────────────────────────
    backend_url: str = Field(
        default="http://backend:8000",
        description="Backend service URL for internal communication",
    )
    redis_url: str = Field(
        default="redis://redis:6379",
        description="Redis connection URL (if session state caching needed)",
    )

    # ── Security ──────────────────────────────────────────────────────────
    internal_api_key: Optional[str] = Field(
        default=None,
        description="Internal API key for backend→ml_engine authentication",
    )
    require_api_key: bool = Field(
        default=False,
        description="Require ML_INTERNAL_API_KEY header on all requests",
    )

    # ── Validators ────────────────────────────────────────────────────────

    @field_validator("model_dir", "data_dir", mode="before")
    @classmethod
    def resolve_path(cls, v: Any) -> Path:
        return Path(v).resolve()

    @model_validator(mode="after")
    def ensure_directories_exist(self) -> "MLEngineSettings":
        """Create required directories if they don't exist."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self

    @model_validator(mode="after")
    def validate_fusion_weights(self) -> "MLEngineSettings":
        """Warn if fusion weights don't sum to approximately 1."""
        total = (
            self.fusion_agent1_weight
            + self.fusion_agent2_weight
            + self.fusion_agent3_weight
            + self.fusion_agent4_weight
            + self.fusion_agent5_weight
        )
        if abs(total - 1.0) > 0.05:
            import warnings
            warnings.warn(
                f"Fusion agent weights sum to {total:.3f} (expected ~1.0). "
                "Weights are normalized internally but this may indicate misconfiguration.",
                UserWarning,
                stacklevel=2,
            )
        return self

    # ── Computed Properties ────────────────────────────────────────────────

    @property
    def agent_weights_dict(self) -> Dict[str, float]:
        """Returns fusion agent weights as a dictionary."""
        return {
            "agent1": self.fusion_agent1_weight,
            "agent2": self.fusion_agent2_weight,
            "agent3": self.fusion_agent3_weight,
            "agent4": self.fusion_agent4_weight,
            "agent5": self.fusion_agent5_weight,
        }

    @property
    def is_production(self) -> bool:
        """True if running in production environment."""
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        """True if running in development environment."""
        return self.environment == "development"

    @property
    def synthetic_data_available(self) -> bool:
        """True if all synthetic dataset CSVs exist."""
        return (
            self.synthetic_normal_path.exists()
            and self.synthetic_fraud_path.exists()
            and self.synthetic_coercion_path.exists()
        )

    def summary(self) -> Dict:
        """Return human-readable configuration summary for startup logging."""
        return {
            "service": self.service_name,
            "version": self.service_version,
            "environment": self.environment,
            "host": self.host,
            "port": self.port,
            "workers": self.workers,
            "log_level": self.log_level,
            "model_dir": str(self.model_dir),
            "data_dir": str(self.data_dir),
            "fusion_method": self.fusion_method,
            "agent3_auto_train": self.agent3_auto_train,
            "agent4_auto_train": self.agent4_auto_train,
            "auto_generate_data": self.auto_generate_synthetic_data,
            "synthetic_data_available": self.synthetic_data_available,
            "require_api_key": self.require_api_key,
            "agent_weights": self.agent_weights_dict,
            "decay_lambda": self.fusion_decay_lambda,
            "bayes_prior": self.fusion_bayes_trust_prior,
        }


# ─────────────────────────────────────────────────────────────────────────────
# SINGLETON ACCESS
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_settings() -> MLEngineSettings:
    """
    Return the singleton MLEngineSettings instance.

    Uses lru_cache to ensure single instantiation across the application.
    Dependency-injectable in FastAPI via Depends(get_settings).

    Returns:
        Validated MLEngineSettings instance
    """
    settings = MLEngineSettings()
    return settings


# Module-level convenience access
settings: MLEngineSettings = get_settings()

# ─────────────────────────────────────────────────────────────────────────────
# TYPE FIX
# ─────────────────────────────────────────────────────────────────────────────
 # noqa: E402 — needed for validator type hints above
