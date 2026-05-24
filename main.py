"""
ml_engine/main.py
==================
CogniGuard ML Engine — FastAPI Application Entry Point

PURPOSE:
    Initializes and serves the CogniGuard ML inference microservice.
    This is the single entry point for the entire ml_engine service.

RESPONSIBILITIES:
    - FastAPI app creation and configuration
    - Startup lifecycle: data generation → model training → route registration
    - CORS, logging, and request middleware
    - Unified health check and service status endpoint
    - Uvicorn server launch (for direct execution)
    - Graceful shutdown handling

STARTUP SEQUENCE:
    1. Load validated settings (config.py)
    2. Configure structured logging
    3. Check / generate synthetic datasets (if missing)
    4. Initialize Agent3 (Financial Fraud Engine) — load or auto-train
    5. Initialize Agent4 (Cyber Threat Engine) — load or auto-train
    6. Initialize Trust Fusion Engine
    7. Initialize Explainability Orchestrator
    8. Register all API routers
    9. Begin serving requests

API SURFACE:
    GET  /ml/health                    — Service health + all component status
    GET  /ml/status                    — Detailed model and data status
    POST /ml/agent3/score              — Financial fraud scoring
    POST /ml/agent3/train              — Agent3 training trigger
    GET  /ml/agent3/health             — Agent3 component health
    POST /ml/agent4/score              — Cyber threat scoring
    POST /ml/agent4/train              — Agent4 training trigger
    GET  /ml/agent4/health             — Agent4 component health
    POST /ml/orchestrator/fuse         — Multi-agent trust fusion
    POST /ml/orchestrator/explain      — SHAP feature explanation
    POST /ml/orchestrator/explain/trust— Trust fusion narrative
    GET  /ml/orchestrator/health       — Fusion engine health
    GET  /ml/orchestrator/explain/health— Explainer health
    POST /ml/orchestrator/configure    — Runtime fusion config update

ARCHITECTURE:
    - Async FastAPI with Pydantic v2 validation
    - Lifespan context manager for startup/shutdown
    - Singleton model registries (thread-safe)
    - Structured logging with request correlation
    - Docker-compatible (0.0.0.0 bind, env-driven config)
"""

import logging
import sys
import time
from contextlib import asynccontextmanager
from typing import Any, Dict

import uvicorn
from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ─────────────────────────────────────────────────────────────────────────────
# INTERNAL IMPORTS
# ─────────────────────────────────────────────────────────────────────────────

from config import settings, get_settings

# Agent routers
from agents.agent3_financial import router as agent3_router, financial_registry
from agents.agent4_threat import router as agent4_router, threat_registry

# Orchestrator routers
from orchestrator.trust_fusion import router as fusion_router, get_fusion_engine
from orchestrator.explainer import router as explainer_router, get_explainer

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

def configure_logging() -> None:
    """
    Configure structured logging for the ML engine service.

    Sets up:
    - Root logger level from settings
    - Consistent format with timestamp, level, logger name, message
    - Optional JSON mode for production log aggregation
    - Suppresses noisy third-party library loggers
    """
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    logging.basicConfig(
        level=log_level,
        format=settings.log_format,
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    # Suppress noisy libraries in production
    if settings.is_production:
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
        logging.getLogger("shap").setLevel(logging.WARNING)
        logging.getLogger("xgboost").setLevel(logging.WARNING)
    else:
        logging.getLogger("uvicorn.access").setLevel(logging.INFO)

    logger = logging.getLogger("cogni.main")
    logger.info(f"Logging configured: level={settings.log_level}")


configure_logging()
logger = logging.getLogger("cogni.main")


# ─────────────────────────────────────────────────────────────────────────────
# STARTUP UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

async def _ensure_synthetic_data() -> Dict[str, Any]:
    """
    Ensure synthetic datasets exist. Generate if missing and flag set.

    Returns:
        Status dict for health reporting
    """
    result = {
        "synthetic_data_available": settings.synthetic_data_available,
        "generated": False,
    }

    if settings.synthetic_data_available:
        logger.info("Synthetic datasets found — skipping generation")
        return result

    if not settings.auto_generate_synthetic_data:
        logger.warning(
            "Synthetic data missing and auto_generate_synthetic_data=False. "
            "Agents may not be trainable. Run data/generate_synthetic.py manually."
        )
        return result

    logger.info("Synthetic datasets not found — auto-generating...")
    try:
        # Import here to avoid circular deps and lazy-load heavy deps
        from data.generate_synthetic import run_generation_pipeline, SyntheticDataConfig

        cfg = SyntheticDataConfig(
            n_normal=settings.synthetic_n_normal,
            n_fraud=settings.synthetic_n_fraud,
            n_coercion=settings.synthetic_n_coercion,
            random_seed=settings.synthetic_random_seed,
            output_dir=settings.data_dir,
        )
        run_generation_pipeline(cfg)
        result["generated"] = True
        result["synthetic_data_available"] = True
        logger.info("Synthetic data generation complete")
    except Exception as e:
        logger.error(f"Synthetic data generation failed: {e}", exc_info=True)
        result["error"] = str(e)

    return result


async def _initialize_agents() -> Dict[str, Any]:
    """
    Initialize all agent model registries.

    For agents 3 and 4 (owned by this service):
    - Attempts to load from disk
    - Falls back to auto-training if enabled

    Returns:
        Status dict for health reporting
    """
    agent_status = {}

    # ── Agent 3: Financial Fraud ───────────────────────────────────────
    logger.info("Initializing Agent3 (Financial Fraud Engine)...")
    try:
        financial_registry.initialize(auto_train=settings.agent3_auto_train)
        agent_status["agent3"] = {
            "status": "ready" if financial_registry.is_ready() else "not_loaded",
            "fitted": financial_registry.is_ready(),
        }
        if financial_registry.is_ready():
            logger.info("Agent3 initialized successfully")
        else:
            logger.warning("Agent3 not fitted — scoring will be unavailable")
    except Exception as e:
        logger.error(f"Agent3 initialization failed: {e}", exc_info=True)
        agent_status["agent3"] = {"status": "error", "error": str(e)}

    # ── Agent 4: Cyber Threat ──────────────────────────────────────────
    logger.info("Initializing Agent4 (Cyber Threat Engine)...")
    try:
        threat_registry.initialize(auto_train=settings.agent4_auto_train)
        agent_status["agent4"] = {
            "status": "ready" if threat_registry.is_ready() else "not_loaded",
            "fitted": threat_registry.is_ready(),
        }
        if threat_registry.is_ready():
            logger.info("Agent4 initialized successfully")
        else:
            logger.warning("Agent4 not fitted — scoring will be unavailable")
    except Exception as e:
        logger.error(f"Agent4 initialization failed: {e}", exc_info=True)
        agent_status["agent4"] = {"status": "error", "error": str(e)}

    # ── Agents 1, 2, 5: Shiva's models (loaded by their serve files) ───
    # We report their disk presence as a proxy for availability
    for agent_id, path in [
        ("agent1", settings.agent1_model_path),
        ("agent2", settings.agent2_model_path),
        ("agent5", settings.agent5_model_path),
    ]:
        agent_status[agent_id] = {
            "status": "model_found" if path.exists() else "model_missing",
            "path": str(path),
        }
        if not path.exists():
            logger.warning(f"{agent_id} model not found at {path} — serving layer will handle loading")

    return agent_status


async def _initialize_orchestrators() -> Dict[str, Any]:
    """
    Initialize trust fusion engine and explainability orchestrator.

    Returns:
        Status dict for health reporting
    """
    orch_status = {}

    # ── Trust Fusion Engine ────────────────────────────────────────────
    logger.info("Initializing Trust Fusion Engine...")
    try:
        from orchestrator.trust_fusion import TrustFusionConfig
        fusion_cfg = TrustFusionConfig(
            agent_weights=settings.agent_weights_dict,
            fusion_method=settings.fusion_method,
            decay_lambda=settings.fusion_decay_lambda,
            bayes_trust_prior=settings.fusion_bayes_trust_prior,
            min_agents_required=settings.fusion_min_agents,
        )
        engine = get_fusion_engine(config=fusion_cfg)
        orch_status["trust_fusion"] = {"status": "ready", "method": engine.cfg.fusion_method}
        logger.info(f"Trust Fusion Engine ready (method: {fusion_cfg.fusion_method})")
    except Exception as e:
        logger.error(f"Trust Fusion initialization failed: {e}", exc_info=True)
        orch_status["trust_fusion"] = {"status": "error", "error": str(e)}

    # ── Explainability Orchestrator ────────────────────────────────────
    logger.info("Initializing Explainability Orchestrator...")
    try:
        explainer = get_explainer()
        orch_status["explainer"] = {
            "status": "ready",
            "shap_available": explainer.tree_attributor is not None,
        }
        logger.info("Explainability Orchestrator ready")
    except Exception as e:
        logger.error(f"Explainer initialization failed: {e}", exc_info=True)
        orch_status["explainer"] = {"status": "error", "error": str(e)}

    return orch_status


# ─────────────────────────────────────────────────────────────────────────────
# LIFESPAN (STARTUP / SHUTDOWN)
# ─────────────────────────────────────────────────────────────────────────────

# Global startup state for health checks
_startup_state: Dict[str, Any] = {
    "started_at": None,
    "ready": False,
    "synthetic_data": {},
    "agents": {},
    "orchestrators": {},
    "startup_duration_s": 0.0,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.

    Executed on startup (before first request) and shutdown.
    Handles the full initialization sequence and graceful teardown.
    """
    global _startup_state
    t_boot = time.time()

    # ── STARTUP ────────────────────────────────────────────────────────
    logger.info("=" * 65)
    logger.info("  CogniGuard ML Engine — Starting Up")
    logger.info("=" * 65)
    logger.info(f"  Service  : {settings.service_name} v{settings.service_version}")
    logger.info(f"  Env      : {settings.environment}")
    logger.info(f"  Host     : {settings.host}:{settings.port}")
    logger.info(f"  Log Level: {settings.log_level}")
    logger.info("=" * 65)

    # Log full config summary in development
    if settings.is_development:
        import json
        logger.debug(f"Full config: {json.dumps(settings.summary(), indent=2, default=str)}")

    _startup_state["started_at"] = time.time()

    # Step 1: Ensure synthetic data
    logger.info("[1/3] Checking synthetic datasets...")
    _startup_state["synthetic_data"] = await _ensure_synthetic_data()

    # Step 2: Initialize agents
    logger.info("[2/3] Initializing agent model registries...")
    _startup_state["agents"] = await _initialize_agents()

    # Step 3: Initialize orchestrators
    logger.info("[3/3] Initializing orchestration layer...")
    _startup_state["orchestrators"] = await _initialize_orchestrators()

    # Compute readiness
    agents_ready = any(
        v.get("fitted", False) or v.get("status") == "model_found"
        for v in _startup_state["agents"].values()
    )
    orchestrators_ready = all(
        v.get("status") == "ready"
        for v in _startup_state["orchestrators"].values()
    )
    _startup_state["ready"] = agents_ready and orchestrators_ready
    _startup_state["startup_duration_s"] = round(time.time() - t_boot, 2)

    status_symbol = "✓" if _startup_state["ready"] else "⚠"
    logger.info(
        f"{status_symbol} ML Engine startup complete in "
        f"{_startup_state['startup_duration_s']}s "
        f"— {'READY' if _startup_state['ready'] else 'PARTIALLY READY'}"
    )
    logger.info("=" * 65)

    yield  # Application runs here

    # ── SHUTDOWN ───────────────────────────────────────────────────────
    logger.info("CogniGuard ML Engine — Shutting down gracefully...")
    # Future: flush metrics, close DB connections, etc.
    logger.info("ML Engine shutdown complete.")


# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI APPLICATION
# ─────────────────────────────────────────────────────────────────────────────

def create_application() -> FastAPI:
    """
    Factory function for the FastAPI application.

    Configures:
    - App metadata (title, description, version, docs URLs)
    - Lifespan context manager
    - CORS middleware
    - Request timing middleware
    - All API routers

    Returns:
        Configured FastAPI application instance
    """
    app = FastAPI(
        title="CogniGuard ML Engine",
        description=(
            "Behavioral fraud detection and adaptive trust intelligence platform. "
            "Provides real-time financial fraud scoring, cyber threat detection, "
            "multi-agent trust fusion, and explainable AI outputs."
        ),
        version=settings.service_version,
        docs_url="/ml/docs",
        redoc_url="/ml/redoc",
        openapi_url="/ml/openapi.json",
        lifespan=lifespan,
    )

    # ── CORS Middleware ────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    # ── Request Timing Middleware ──────────────────────────────────────
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next) -> Response:
        """Inject X-Process-Time header for latency monitoring."""
        t_start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t_start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    # ── API Key Middleware (optional) ──────────────────────────────────
    if settings.require_api_key and settings.internal_api_key:
        @app.middleware("http")
        async def api_key_auth(request: Request, call_next) -> Response:
            """Validate internal API key on all non-health requests."""
            # Allow health check without auth
            if request.url.path in ("/ml/health", "/ml/status"):
                return await call_next(request)

            api_key = request.headers.get("X-ML-API-Key")
            if api_key != settings.internal_api_key:
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={"detail": "Invalid or missing ML API key"},
                )
            return await call_next(request)

    # ── Register Routers ───────────────────────────────────────────────
    app.include_router(agent3_router)
    app.include_router(agent4_router)
    app.include_router(fusion_router)
    app.include_router(explainer_router)

    # ── Core Endpoints ─────────────────────────────────────────────────
    _register_core_endpoints(app)

    return app


# ─────────────────────────────────────────────────────────────────────────────
# CORE ENDPOINTS (Health, Status, Root)
# ─────────────────────────────────────────────────────────────────────────────

def _register_core_endpoints(app: FastAPI) -> None:
    """Register health, status, and root endpoints on the app."""

    @app.get("/ml/health", tags=["Health"], summary="ML Engine health check")
    async def health() -> Dict[str, Any]:
        """
        Primary health check endpoint.

        Returns overall service readiness plus per-component status.
        Used by Docker health checks and backend service discovery.
        """
        uptime_s = (
            round(time.time() - _startup_state["started_at"], 1)
            if _startup_state["started_at"]
            else 0.0
        )

        component_status = {
            "agent3_financial": (
                "ready" if financial_registry.is_ready()
                else "not_loaded"
            ),
            "agent4_threat": (
                "ready" if threat_registry.is_ready()
                else "not_loaded"
            ),
            "trust_fusion": _startup_state["orchestrators"].get(
                "trust_fusion", {}
            ).get("status", "unknown"),
            "explainer": _startup_state["orchestrators"].get(
                "explainer", {}
            ).get("status", "unknown"),
        }

        all_ready = all(v == "ready" for v in component_status.values())
        any_ready = any(v == "ready" for v in component_status.values())

        overall_status = (
            "healthy" if all_ready
            else "degraded" if any_ready
            else "unhealthy"
        )

        http_status = (
            status.HTTP_200_OK if overall_status in ("healthy", "degraded")
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )

        response_body = {
            "service": settings.service_name,
            "version": settings.service_version,
            "environment": settings.environment,
            "status": overall_status,
            "uptime_s": uptime_s,
            "startup_duration_s": _startup_state.get("startup_duration_s", 0.0),
            "components": component_status,
            "timestamp": time.time(),
        }

        return JSONResponse(content=response_body, status_code=http_status)

    @app.get("/ml/status", tags=["Health"], summary="Detailed ML Engine status")
    async def detailed_status() -> Dict[str, Any]:
        """
        Detailed status endpoint with model metadata and data status.

        Returns full startup state, model paths, and configuration summary.
        Intended for SOC admin dashboards and DevOps monitoring.
        """
        from orchestrator.explainer import SHAP_AVAILABLE

        try:
            import xgboost
            xgb_version = xgboost.__version__
        except ImportError:
            xgb_version = "not_installed"

        try:
            import sklearn
            sklearn_version = sklearn.__version__
        except ImportError:
            sklearn_version = "not_installed"

        return {
            "service": settings.service_name,
            "version": settings.service_version,
            "environment": settings.environment,
            "overall_ready": _startup_state["ready"],
            "uptime_s": (
                round(time.time() - _startup_state["started_at"], 1)
                if _startup_state["started_at"] else 0.0
            ),
            "startup": {
                "duration_s": _startup_state.get("startup_duration_s", 0.0),
                "synthetic_data": _startup_state.get("synthetic_data", {}),
                "agents": _startup_state.get("agents", {}),
                "orchestrators": _startup_state.get("orchestrators", {}),
            },
            "models": {
                "agent3": {
                    "path": str(settings.agent3_model_path),
                    "exists": settings.agent3_model_path.exists(),
                    "fitted": financial_registry.is_ready(),
                },
                "agent4": {
                    "path": str(settings.agent4_model_path),
                    "exists": settings.agent4_model_path.exists(),
                    "fitted": threat_registry.is_ready(),
                },
                "agent1": {
                    "path": str(settings.agent1_model_path),
                    "exists": settings.agent1_model_path.exists(),
                },
                "agent2": {
                    "path": str(settings.agent2_model_path),
                    "exists": settings.agent2_model_path.exists(),
                },
                "agent5": {
                    "path": str(settings.agent5_model_path),
                    "exists": settings.agent5_model_path.exists(),
                },
            },
            "data": {
                "synthetic_normal_exists": settings.synthetic_normal_path.exists(),
                "synthetic_fraud_exists": settings.synthetic_fraud_path.exists(),
                "synthetic_coercion_exists": settings.synthetic_coercion_path.exists(),
            },
            "config": settings.summary(),
            "dependencies": {
                "xgboost": xgb_version,
                "sklearn": sklearn_version,
                "shap": "available" if SHAP_AVAILABLE else "not_installed",
                "python": sys.version,
            },
            "api_routes": [
                "POST /ml/agent3/score",
                "POST /ml/agent3/train",
                "GET  /ml/agent3/health",
                "POST /ml/agent4/score",
                "POST /ml/agent4/train",
                "GET  /ml/agent4/health",
                "POST /ml/orchestrator/fuse",
                "POST /ml/orchestrator/explain",
                "POST /ml/orchestrator/explain/trust",
                "POST /ml/orchestrator/configure",
                "GET  /ml/orchestrator/health",
                "GET  /ml/orchestrator/explain/health",
                "GET  /ml/health",
                "GET  /ml/status",
            ],
            "timestamp": time.time(),
        }

    @app.get("/", include_in_schema=False)
    async def root() -> Dict[str, str]:
        """Root redirect hint."""
        return {
            "service": "CogniGuard ML Engine",
            "docs": "/ml/docs",
            "health": "/ml/health",
            "status": "/ml/status",
        }

    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc: Any) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={
                "detail": f"Route {request.url.path} not found",
                "available_docs": "/ml/docs",
            },
        )

    @app.exception_handler(500)
    async def internal_error_handler(request: Request, exc: Any) -> JSONResponse:
        logger.error(f"Unhandled exception on {request.url.path}: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error in ML Engine",
                "service": settings.service_name,
            },
        )


# ─────────────────────────────────────────────────────────────────────────────
# APPLICATION INSTANCE
# ─────────────────────────────────────────────────────────────────────────────

app: FastAPI = create_application()


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Direct execution entry point.

    Usage:
        python main.py

    For production, use Docker CMD:
        uvicorn main:app --host 0.0.0.0 --port 8001 --workers 2
    """
    logger.info(f"Starting {settings.service_name} directly via uvicorn...")
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        workers=settings.workers if not settings.reload else 1,
        reload=settings.reload,
        log_level=settings.log_level.lower(),
        access_log=not settings.is_production,
        server_header=False,
        proxy_headers=True,  # Trust X-Forwarded-* headers from reverse proxy
    )
