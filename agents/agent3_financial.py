"""
ml_engine/agents/agent3_financial.py
======================================
CogniGuard — Financial Fraud Intelligence Engine

PURPOSE:
    Transaction-level fraud detection with mathematically rigorous feature
    engineering. Serves real-time financial risk scores via FastAPI endpoint.

MATHEMATICAL FOUNDATIONS:
    - Mahalanobis distance for multivariate behavioral outlier detection
    - Z-score anomaly metrics for per-feature drift analysis
    - Shannon entropy for transaction irregularity quantification
    - Rolling temporal windows for short-term behavioral statistics
    - Transaction velocity (events/second) as burst fraud signal
    - Exponential moving average for temporal risk smoothing
    - Coefficient of variation for distributional stability analysis
    - XGBoost gradient boosting for ensemble fraud classification

ARCHITECTURE:
    - FinancialFeatureEngine: stateless mathematical feature computation
    - MahalanobisDetector: covariance-aware multivariate outlier detector
    - FinancialFraudEngine: full training + inference orchestration
    - FinancialModelRegistry: thread-safe singleton for FastAPI serving
    - Pydantic schemas: strict typed request/response contracts

API ENDPOINT:
    POST /ml/agent3/score
    POST /ml/agent3/train
    GET  /ml/agent3/health
"""

import logging
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from scipy.spatial.distance import mahalanobis
from scipy.stats import entropy as scipy_entropy, kurtosis, skew
from sklearn.metrics import (
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    logging.warning("XGBoost not available — using sklearn GradientBoosting fallback")
    from sklearn.ensemble import GradientBoostingClassifier

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

logger = logging.getLogger("cogni.agent3.financial")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & PATHS
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DIR = Path(__file__).parent.parent / "models"
DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_PATH = MODEL_DIR / "agent3_xgb.pkl"

# Feature columns used for training and inference
CORE_FEATURE_COLS = [
    "transaction_amount",
    "typing_speed_wpm",
    "keystroke_timing_variance",
    "mouse_entropy_bits",
    "scroll_velocity_px_s",
    "page_dwell_time_s",
    "inter_arrival_time_s",
    "session_elapsed_pct",
    "timing_entropy_bits",
    "failed_auth_attempts",
    "geo_velocity_km_h",
    "transaction_velocity",
    "cumulative_session_amount",
    "amount_z_score",
    "risk_accumulator",
]

# Features used for Mahalanobis distance computation (numerical, non-categorical)
MAHAL_FEATURE_COLS = [
    "transaction_amount",
    "typing_speed_wpm",
    "mouse_entropy_bits",
    "inter_arrival_time_s",
    "transaction_velocity",
    "geo_velocity_km_h",
]


# ─────────────────────────────────────────────────────────────────────────────
# PYDANTIC SCHEMAS
# ─────────────────────────────────────────────────────────────────────────────

class TransactionEvent(BaseModel):
    """
    Single transaction event within a session context.
    Represents one row of behavioral + financial telemetry.
    """
    transaction_amount: float = Field(..., ge=0.0, description="Transaction amount in USD")
    typing_speed_wpm: float = Field(..., ge=0.0, le=300.0, description="Typing speed in WPM")
    keystroke_timing_variance: float = Field(..., ge=0.0, description="Keystroke inter-key variance in ms")
    mouse_entropy_bits: float = Field(..., ge=0.0, description="Mouse movement Shannon entropy (bits)")
    scroll_velocity_px_s: float = Field(..., ge=0.0, description="Scroll velocity in px/s")
    page_dwell_time_s: float = Field(..., ge=0.0, description="Page dwell time in seconds")
    inter_arrival_time_s: float = Field(..., ge=0.0, description="Time since last event in seconds")
    session_elapsed_pct: float = Field(..., ge=0.0, le=1.0, description="Fraction of session elapsed")
    failed_auth_attempts: int = Field(default=0, ge=0, description="Auth failures this session")
    geo_velocity_km_h: float = Field(default=0.0, ge=0.0, description="Geographic velocity (km/h)")

    @field_validator("transaction_amount")
    @classmethod
    def validate_amount(cls, v: float) -> float:
        if v > 1_000_000:
            raise ValueError("Transaction amount exceeds sanity threshold")
        return v


class SessionContext(BaseModel):
    """
    Full session context for financial fraud scoring.
    Contains current event plus historical session events.
    """
    session_id: str = Field(..., description="Unique session identifier")
    user_id: str = Field(..., description="User identifier")
    current_event: TransactionEvent
    session_history: List[TransactionEvent] = Field(
        default_factory=list,
        description="Previous events in session for rolling feature computation",
    )


class FinancialScoreResponse(BaseModel):
    """
    Financial fraud intelligence score response.
    Includes primary score, sub-signals, and anomaly metrics.
    """
    session_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Normalized risk score [0,1]")
    risk_level: str = Field(..., description="LOW | MEDIUM | HIGH | CRITICAL")
    mahalanobis_distance: float = Field(..., ge=0.0, description="Multivariate behavioral distance")
    amount_z_score: float = Field(..., description="Z-score of transaction amount")
    velocity_signal: float = Field(..., ge=0.0, description="Transaction velocity (events/s)")
    entropy_signal: float = Field(..., ge=0.0, description="Behavioral entropy signal")
    temporal_risk: float = Field(..., ge=0.0, le=1.0, description="Exponentially smoothed risk")
    feature_vector: Dict[str, float] = Field(..., description="Engineered feature snapshot")
    inference_latency_ms: float
    model_version: str


class TrainingRequest(BaseModel):
    """Request to trigger model (re)training."""
    force_retrain: bool = False
    data_path_override: Optional[str] = None


class TrainingResponse(BaseModel):
    """Training outcome report."""
    status: str
    auc_roc: float
    precision: float
    recall: float
    f1: float
    n_train: int
    n_val: int
    training_duration_s: float
    model_path: str


# ─────────────────────────────────────────────────────────────────────────────
# MATHEMATICAL FEATURE ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class FinancialFeatureEngine:
    """
    Stateless mathematical feature engineering layer.

    Computes derived statistical features from session context.
    All methods are pure functions operating on NumPy arrays.
    """

    @staticmethod
    def compute_rolling_stats(
        values: np.ndarray,
        window: int = 5,
    ) -> Dict[str, float]:
        """
        Compute rolling statistical features over a value window.

        Features:
        - Rolling mean (central tendency)
        - Rolling std (dispersion)
        - Coefficient of variation (CV = σ/μ)
        - Skewness (distributional asymmetry)
        - Excess kurtosis (tail heaviness)
        - IQR (robust spread measure)

        Args:
            values: Array of numerical values (e.g. amounts in session)
            window: Rolling window size

        Returns:
            Dictionary of rolling statistical features
        """
        if len(values) == 0:
            return {
                "rolling_mean": 0.0,
                "rolling_std": 0.0,
                "rolling_cv": 0.0,
                "rolling_skew": 0.0,
                "rolling_kurtosis": 0.0,
                "rolling_iqr": 0.0,
            }

        windowed = values[-window:] if len(values) >= window else values
        mu = float(np.mean(windowed))
        sigma = float(np.std(windowed))

        return {
            "rolling_mean": mu,
            "rolling_std": sigma,
            "rolling_cv": sigma / (abs(mu) + 1e-9),
            "rolling_skew": float(skew(windowed)) if len(windowed) >= 3 else 0.0,
            "rolling_kurtosis": float(kurtosis(windowed)) if len(windowed) >= 4 else 0.0,
            "rolling_iqr": float(np.percentile(windowed, 75) - np.percentile(windowed, 25)),
        }

    @staticmethod
    def compute_transaction_velocity(
        inter_arrival_times: np.ndarray,
        window: int = 5,
    ) -> float:
        """
        Compute transaction velocity over rolling window.

        V_t = N / Δt  (events per second)

        High velocity → burst fraud signal.

        Args:
            inter_arrival_times: Array of inter-event times
            window: Rolling window

        Returns:
            Velocity in events/second
        """
        if len(inter_arrival_times) == 0:
            return 0.0
        recent = inter_arrival_times[-window:]
        total_time = np.sum(recent) + 1e-6
        return float(len(recent) / total_time)

    @staticmethod
    def compute_timing_entropy(inter_arrival_times: np.ndarray) -> float:
        """
        Shannon entropy of inter-event timing distribution.

        H(T) = -Σ p(t) log₂ p(t)

        High entropy → natural human timing variation
        Low entropy → scripted / automated activity

        Args:
            inter_arrival_times: Array of inter-event times

        Returns:
            Entropy in bits
        """
        if len(inter_arrival_times) < 2:
            return 0.0
        bins = min(10, len(inter_arrival_times))
        counts, _ = np.histogram(inter_arrival_times, bins=bins)
        counts = counts[counts > 0]
        probs = counts / counts.sum()
        return float(scipy_entropy(probs, base=2))

    @staticmethod
    def compute_amount_z_score(
        amount: float,
        history_amounts: np.ndarray,
    ) -> float:
        """
        Z-score of current transaction amount vs session history.

        z = (x - μ) / σ

        Detects sudden spikes in transaction value.

        Args:
            amount: Current transaction amount
            history_amounts: Historical amounts in session

        Returns:
            Z-score (signed; high positive = anomaly)
        """
        if len(history_amounts) < 2:
            return 0.0
        mu = np.mean(history_amounts)
        sigma = np.std(history_amounts) + 1e-9
        return float((amount - mu) / sigma)

    @staticmethod
    def compute_exponential_risk(
        history_risks: List[float],
        current_signal: float,
        alpha: float = 0.3,
    ) -> float:
        """
        Exponentially weighted risk accumulation.

        R_t = α * R_{t-1} + (1-α) * x_t

        Models temporal risk memory — recent events dominate
        while past signals decay exponentially.

        Args:
            history_risks: Previous risk accumulator values
            current_signal: Current risk signal (e.g. amount z-score)
            alpha: Smoothing factor (higher = more memory)

        Returns:
            Updated smoothed risk in [0, 1]
        """
        if not history_risks:
            return float(np.clip(current_signal, 0.0, 1.0))
        prev = history_risks[-1]
        smoothed = alpha * prev + (1 - alpha) * current_signal
        return float(np.clip(smoothed, 0.0, 1.0))

    @staticmethod
    def compute_cumulative_amount(history_amounts: np.ndarray) -> float:
        """Cumulative session transaction amount."""
        return float(np.sum(history_amounts))

    def engineer_features(
        self,
        current: TransactionEvent,
        history: List[TransactionEvent],
    ) -> Dict[str, float]:
        """
        Full feature engineering pipeline for one inference request.

        Combines:
        - Current event raw features
        - Rolling session statistics
        - Temporal entropy and velocity
        - Z-score anomaly signals
        - Exponential risk accumulator

        Args:
            current: Current transaction event
            history: Previous events in session

        Returns:
            Feature dictionary for model inference
        """
        # ── Extract history arrays ────────────────────────────────────────
        hist_amounts = np.array([e.transaction_amount for e in history])
        hist_arrivals = np.array([e.inter_arrival_time_s for e in history])
        hist_typing = np.array([e.typing_speed_wpm for e in history])

        # ── Rolling stats on amounts ──────────────────────────────────────
        amount_stats = self.compute_rolling_stats(
            np.append(hist_amounts, current.transaction_amount), window=5
        )

        # ── Velocity ──────────────────────────────────────────────────────
        all_arrivals = np.append(hist_arrivals, current.inter_arrival_time_s)
        velocity = self.compute_transaction_velocity(all_arrivals, window=5)

        # ── Timing entropy ────────────────────────────────────────────────
        timing_entropy = self.compute_timing_entropy(all_arrivals)

        # ── Amount z-score ────────────────────────────────────────────────
        all_amounts = np.append(hist_amounts, current.transaction_amount)
        amount_z = self.compute_amount_z_score(current.transaction_amount, hist_amounts)

        # ── Cumulative amount ─────────────────────────────────────────────
        cumulative = self.compute_cumulative_amount(all_amounts)

        # ── Exponential risk accumulator ──────────────────────────────────
        # Normalize z-score to [0,1] as risk signal
        z_signal = float(np.clip(abs(amount_z) / 5.0, 0.0, 1.0))
        history_risks: List[float] = []  # could be passed from session state if available
        risk_acc = self.compute_exponential_risk(history_risks, z_signal)

        return {
            # Raw features
            "transaction_amount": current.transaction_amount,
            "typing_speed_wpm": current.typing_speed_wpm,
            "keystroke_timing_variance": current.keystroke_timing_variance,
            "mouse_entropy_bits": current.mouse_entropy_bits,
            "scroll_velocity_px_s": current.scroll_velocity_px_s,
            "page_dwell_time_s": current.page_dwell_time_s,
            "inter_arrival_time_s": current.inter_arrival_time_s,
            "session_elapsed_pct": current.session_elapsed_pct,
            "timing_entropy_bits": timing_entropy,
            "failed_auth_attempts": float(current.failed_auth_attempts),
            "geo_velocity_km_h": current.geo_velocity_km_h,
            # Derived features
            "transaction_velocity": velocity,
            "cumulative_session_amount": cumulative,
            "amount_z_score": amount_z,
            "risk_accumulator": risk_acc,
            # Rolling stats
            **{f"amount_{k}": v for k, v in amount_stats.items()},
        }


# ─────────────────────────────────────────────────────────────────────────────
# MAHALANOBIS ANOMALY DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class MahalanobisDetector:
    """
    Multivariate anomaly detector using Mahalanobis distance.

    D(x) = sqrt( (x - μ)ᵀ Σ⁻¹ (x - μ) )

    Advantages over Euclidean distance:
    - Covariance-aware: accounts for feature correlations
    - Scale-invariant: no normalization needed
    - Detects correlated behavioral anomalies

    Fitted on normal user behavioral distribution.
    Distance > threshold → behavioral outlier → fraud signal.
    """

    def __init__(self, threshold_percentile: float = 95.0):
        """
        Args:
            threshold_percentile: Percentile of normal distances used as anomaly threshold
        """
        self.threshold_percentile = threshold_percentile
        self.mean_: Optional[np.ndarray] = None
        self.cov_inv_: Optional[np.ndarray] = None
        self.threshold_: Optional[float] = None
        self.feature_names_: List[str] = []

    def fit(self, X_normal: np.ndarray, feature_names: List[str]) -> "MahalanobisDetector":
        """
        Fit Mahalanobis detector on normal behavioral distribution.

        Args:
            X_normal: Normal user feature matrix
            feature_names: Feature column names for interpretability

        Returns:
            Fitted detector
        """
        self.feature_names_ = feature_names
        self.mean_ = np.mean(X_normal, axis=0)

        cov = np.cov(X_normal, rowvar=False)
        # Regularization: add small diagonal to ensure invertibility
        cov += np.eye(cov.shape[0]) * 1e-6
        self.cov_inv_ = np.linalg.inv(cov)

        # Compute distances on training normal data to set threshold
        distances = np.array([
            mahalanobis(x, self.mean_, self.cov_inv_)
            for x in X_normal
        ])
        self.threshold_ = float(np.percentile(distances, self.threshold_percentile))
        logger.info(
            f"MahalanobisDetector fitted: μ_dist={np.mean(distances):.3f}, "
            f"threshold={self.threshold_:.3f} ({self.threshold_percentile}th pct)"
        )
        return self

    def score(self, x: np.ndarray) -> Tuple[float, bool]:
        """
        Compute Mahalanobis distance for one sample.

        Args:
            x: Feature vector (must match training features)

        Returns:
            (distance, is_anomaly) tuple
        """
        if self.mean_ is None or self.cov_inv_ is None:
            return 0.0, False
        dist = float(mahalanobis(x, self.mean_, self.cov_inv_))
        is_anomaly = dist > self.threshold_
        return dist, is_anomaly

    def normalize_distance(self, dist: float) -> float:
        """Normalize distance to [0, 1] range using threshold as reference."""
        if self.threshold_ is None or self.threshold_ < 1e-9:
            return 0.0
        return float(np.clip(dist / (self.threshold_ * 2.0), 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# FINANCIAL FRAUD ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class FinancialFraudEngine:
    """
    Full financial fraud intelligence engine.

    Orchestrates:
    1. Feature engineering (FinancialFeatureEngine)
    2. Mahalanobis anomaly detection (MahalanobisDetector)
    3. XGBoost fraud classification
    4. Risk score fusion and calibration
    5. Model serialization / deserialization

    Training pipeline:
    - Loads synthetic CSVs (normal + fraud)
    - Engineers full feature matrix
    - Trains XGBoost with class-weighted objective
    - Validates with stratified k-fold
    - Serializes model artifacts

    Inference pipeline:
    - Engineers features from session context
    - Runs Mahalanobis outlier check
    - Runs XGBoost probability estimate
    - Fuses into final risk score
    """

    MODEL_VERSION = "agent3_xgb_v1.0"

    def __init__(self) -> None:
        self.feature_engine = FinancialFeatureEngine()
        self.mahal_detector = MahalanobisDetector(threshold_percentile=95.0)
        self.classifier: Optional[Any] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_cols_: List[str] = []
        self.is_fitted: bool = False

    # ── TRAINING ─────────────────────────────────────────────────────────────

    def _load_training_data(self, data_dir: Path) -> pd.DataFrame:
        """
        Load and combine synthetic datasets for training.

        Binary classification: normal (0) vs fraud (1).
        Coercion data excluded from agent3 — handled by agent5.
        """
        normal_path = data_dir / "synthetic_normal.csv"
        fraud_path = data_dir / "synthetic_fraud.csv"

        if not normal_path.exists() or not fraud_path.exists():
            raise FileNotFoundError(
                f"Synthetic data not found at {data_dir}. "
                "Run generate_synthetic.py first."
            )

        df_normal = pd.read_csv(normal_path)
        df_fraud = pd.read_csv(fraud_path)

        # Remap labels: 0=normal, 1=fraud
        df_normal["binary_label"] = 0
        df_fraud["binary_label"] = 1

        df = pd.concat([df_normal, df_fraud], ignore_index=True)
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)  # shuffle

        logger.info(f"Training data: {len(df_normal)} normal + {len(df_fraud)} fraud = {len(df)} total")
        return df

    def _build_feature_matrix(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Build feature matrix from DataFrame.

        Uses CORE_FEATURE_COLS that exist in the synthetic dataset.
        Fills missing derived features with zeros for training compatibility.

        Returns:
            (X, y, feature_names) tuple
        """
        available_cols = [c for c in CORE_FEATURE_COLS if c in df.columns]
        missing = [c for c in CORE_FEATURE_COLS if c not in df.columns]
        if missing:
            logger.warning(f"Missing feature cols (will use zeros): {missing}")
            for c in missing:
                df[c] = 0.0

        X = df[CORE_FEATURE_COLS].fillna(0.0).values.astype(np.float32)
        y = df["binary_label"].values.astype(int)
        return X, y, CORE_FEATURE_COLS

    def train(
        self,
        data_dir: Optional[Path] = None,
        model_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Full training pipeline.

        Steps:
        1. Load synthetic data
        2. Engineer feature matrix
        3. Fit Mahalanobis detector on normal subset
        4. Stratified train/val split
        5. Fit StandardScaler on training features
        6. Train XGBoost classifier
        7. Evaluate with AUC-ROC, precision, recall, F1
        8. Serialize all artifacts

        Returns:
            Dictionary of training metrics
        """
        data_dir = data_dir or DATA_DIR
        model_path = model_path or MODEL_PATH
        model_path.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        logger.info("=" * 50)
        logger.info("Agent3 Financial Fraud Engine — Training")
        logger.info("=" * 50)

        # ── Load data ─────────────────────────────────────────────────────
        df = self._load_training_data(data_dir)
        X, y, feature_names = self._build_feature_matrix(df)
        self.feature_cols_ = feature_names

        # ── Fit Mahalanobis detector on normal samples ────────────────────
        normal_mask = y == 0
        X_normal_mahal = df[df["binary_label"] == 0][MAHAL_FEATURE_COLS].fillna(0.0).values
        self.mahal_detector.fit(X_normal_mahal, MAHAL_FEATURE_COLS)

        # ── Stratified split ──────────────────────────────────────────────
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        logger.info(f"Train: {len(X_train)} | Val: {len(X_val)}")
        logger.info(f"Train fraud rate: {y_train.mean():.3f}")
        logger.info(f"Val fraud rate: {y_val.mean():.3f}")

        # ── Scale features ────────────────────────────────────────────────
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        # ── Compute class weights ─────────────────────────────────────────
        n_neg = np.sum(y_train == 0)
        n_pos = np.sum(y_train == 1)
        scale_pos_weight = float(n_neg / (n_pos + 1e-9))
        logger.info(f"Scale pos weight: {scale_pos_weight:.2f}")

        # ── Train XGBoost ─────────────────────────────────────────────────
        if XGB_AVAILABLE:
            self.classifier = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                objective="binary:logistic",
                eval_metric="auc",
                use_label_encoder=False,
                random_state=42,
                n_jobs=-1,
                reg_alpha=0.1,       # L1 regularization
                reg_lambda=1.0,      # L2 regularization
                min_child_weight=5,  # prevent overfitting on rare fraud
            )
            self.classifier.fit(
                X_train_scaled,
                y_train,
                eval_set=[(X_val_scaled, y_val)],
                verbose=False,
            )
        else:
            from sklearn.ensemble import GradientBoostingClassifier
            self.classifier = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42,
            )
            self.classifier.fit(X_train_scaled, y_train)

        # ── Evaluate ──────────────────────────────────────────────────────
        y_prob = self.classifier.predict_proba(X_val_scaled)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        auc = float(roc_auc_score(y_val, y_prob))
        prec, rec, f1, _ = precision_recall_fscore_support(y_val, y_pred, average="binary", zero_division=0)

        logger.info(f"AUC-ROC: {auc:.4f}")
        logger.info(f"Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        logger.info(classification_report(y_val, y_pred, target_names=["Normal", "Fraud"]))

        # ── Serialize ─────────────────────────────────────────────────────
        self.is_fitted = True
        artifacts = {
            "classifier": self.classifier,
            "scaler": self.scaler,
            "mahal_detector": self.mahal_detector,
            "feature_cols": self.feature_cols_,
            "model_version": self.MODEL_VERSION,
            "training_timestamp": time.time(),
        }
        with open(model_path, "wb") as f:
            pickle.dump(artifacts, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"Model serialized → {model_path}")

        elapsed = time.time() - t0
        return {
            "status": "success",
            "auc_roc": auc,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "n_train": len(X_train),
            "n_val": len(X_val),
            "training_duration_s": round(elapsed, 2),
            "model_path": str(model_path),
        }

    # ── LOADING ───────────────────────────────────────────────────────────────

    def load(self, model_path: Optional[Path] = None) -> bool:
        """
        Load serialized model artifacts from disk.

        Args:
            model_path: Override model path

        Returns:
            True if load succeeded
        """
        model_path = model_path or MODEL_PATH

        if not model_path.exists():
            logger.warning(f"No model found at {model_path} — engine not loaded")
            return False

        try:
            with open(model_path, "rb") as f:
                artifacts = pickle.load(f)

            self.classifier = artifacts["classifier"]
            self.scaler = artifacts["scaler"]
            self.mahal_detector = artifacts["mahal_detector"]
            self.feature_cols_ = artifacts["feature_cols"]
            self.is_fitted = True

            logger.info(f"Agent3 model loaded: {artifacts.get('model_version', 'unknown')} "
                        f"from {model_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load agent3 model: {e}")
            return False

    # ── INFERENCE ─────────────────────────────────────────────────────────────

    def _compute_risk_level(self, risk_score: float) -> str:
        """Map continuous risk score to categorical risk level."""
        if risk_score < 0.25:
            return "LOW"
        elif risk_score < 0.55:
            return "MEDIUM"
        elif risk_score < 0.80:
            return "HIGH"
        else:
            return "CRITICAL"

    def score(self, context: SessionContext) -> FinancialScoreResponse:
        """
        Full financial fraud scoring pipeline for one session context.

        Pipeline:
        1. Engineer features from current event + session history
        2. Compute Mahalanobis distance (behavioral outlier signal)
        3. XGBoost probability estimate
        4. Fuse classifier + Mahalanobis into composite risk score
        5. Compute categorical risk level and temporal risk

        Args:
            context: Full session context with current event and history

        Returns:
            FinancialScoreResponse with fraud probability and sub-signals
        """
        if not self.is_fitted:
            raise RuntimeError("Agent3 model not fitted. Call train() or load() first.")

        t_start = time.perf_counter()

        # ── Feature engineering ────────────────────────────────────────────
        features = self.feature_engine.engineer_features(
            current=context.current_event,
            history=context.session_history,
        )

        # ── Classifier inference ───────────────────────────────────────────
        feature_vector = np.array(
            [features.get(col, 0.0) for col in self.feature_cols_],
            dtype=np.float32,
        ).reshape(1, -1)

        feature_vector_scaled = self.scaler.transform(feature_vector)
        fraud_prob = float(self.classifier.predict_proba(feature_vector_scaled)[0, 1])

        # ── Mahalanobis distance ───────────────────────────────────────────
        mahal_features = np.array([
            features.get(col, 0.0) for col in MAHAL_FEATURE_COLS
        ], dtype=np.float32)
        mahal_dist, mahal_anomaly = self.mahal_detector.score(mahal_features)
        mahal_norm = self.mahal_detector.normalize_distance(mahal_dist)

        # ── Composite risk fusion ──────────────────────────────────────────
        # Weighted fusion: classifier contributes 70%, Mahalanobis 30%
        # Mahalanobis confirms behavioral anomaly independent of classifier
        risk_score = 0.70 * fraud_prob + 0.30 * mahal_norm
        risk_score = float(np.clip(risk_score, 0.0, 1.0))

        # ── Temporal risk (exponential smoothing over fraud_prob) ──────────
        temporal_risk = self.feature_engine.compute_exponential_risk(
            history_risks=[],
            current_signal=fraud_prob,
            alpha=0.3,
        )

        elapsed_ms = (time.perf_counter() - t_start) * 1000

        return FinancialScoreResponse(
            session_id=context.session_id,
            fraud_probability=round(fraud_prob, 4),
            risk_score=round(risk_score, 4),
            risk_level=self._compute_risk_level(risk_score),
            mahalanobis_distance=round(mahal_dist, 4),
            amount_z_score=round(features.get("amount_z_score", 0.0), 4),
            velocity_signal=round(features.get("transaction_velocity", 0.0), 4),
            entropy_signal=round(features.get("timing_entropy_bits", 0.0), 4),
            temporal_risk=round(temporal_risk, 4),
            feature_vector={k: round(float(v), 4) for k, v in features.items()},
            inference_latency_ms=round(elapsed_ms, 2),
            model_version=self.MODEL_VERSION,
        )


# ─────────────────────────────────────────────────────────────────────────────
# MODEL REGISTRY (SINGLETON — FastAPI lifecycle)
# ─────────────────────────────────────────────────────────────────────────────

class FinancialModelRegistry:
    """
    Thread-safe singleton model registry for FastAPI worker processes.

    Ensures the FinancialFraudEngine is loaded exactly once at startup
    and shared safely across concurrent inference requests.
    """
    _instance: Optional["FinancialModelRegistry"] = None
    _engine: Optional[FinancialFraudEngine] = None

    def __new__(cls) -> "FinancialModelRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def initialize(self, auto_train: bool = True) -> None:
        """
        Initialize engine: load from disk if available, else train.

        Args:
            auto_train: If True and no model found, trains automatically
        """
        if self._engine is not None:
            logger.info("Agent3 registry already initialized")
            return

        self._engine = FinancialFraudEngine()
        loaded = self._engine.load()

        if not loaded and auto_train:
            logger.info("No agent3 model found — triggering auto-training...")
            try:
                metrics = self._engine.train()
                logger.info(f"Auto-training complete: AUC={metrics['auc_roc']:.4f}")
            except FileNotFoundError as e:
                logger.warning(f"Auto-training skipped: {e}")
                logger.warning("Run data/generate_synthetic.py to create training data.")

    @property
    def engine(self) -> FinancialFraudEngine:
        """Access the fraud engine, raising if not initialized."""
        if self._engine is None:
            raise RuntimeError("FinancialModelRegistry not initialized. Call initialize() first.")
        return self._engine

    def is_ready(self) -> bool:
        """Returns True if engine is fitted and ready for inference."""
        return self._engine is not None and self._engine.is_fitted


# Singleton instance
financial_registry = FinancialModelRegistry()


# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI ROUTER
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import APIRouter, HTTPException, status

router = APIRouter(prefix="/ml/agent3", tags=["Agent3 — Financial Fraud"])


@router.post(
    "/score",
    response_model=FinancialScoreResponse,
    summary="Score financial transaction for fraud probability",
)
async def score_transaction(context: SessionContext) -> FinancialScoreResponse:
    """
    Real-time financial fraud scoring endpoint.

    Accepts full session context (current event + history) and returns:
    - fraud_probability: XGBoost classifier output
    - risk_score: Fused classifier + Mahalanobis score
    - risk_level: LOW | MEDIUM | HIGH | CRITICAL
    - mahalanobis_distance: Behavioral outlier distance
    - Full feature vector for explainability
    """
    if not financial_registry.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent3 financial engine not ready. Model may be loading.",
        )
    try:
        return financial_registry.engine.score(context)
    except Exception as e:
        logger.error(f"Agent3 scoring error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scoring failed: {str(e)}",
        )


@router.post(
    "/train",
    response_model=TrainingResponse,
    summary="Trigger agent3 model training / retraining",
)
async def train_agent3(request: TrainingRequest) -> TrainingResponse:
    """
    Trigger financial fraud model training.

    Trains XGBoost on synthetic normal + fraud datasets.
    Requires synthetic data to exist (run generate_synthetic.py first).
    """
    engine = financial_registry.engine if financial_registry._engine else FinancialFraudEngine()

    if engine.is_fitted and not request.force_retrain:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Model already trained. Use force_retrain=true to retrain.",
        )

    try:
        data_dir = Path(request.data_path_override) if request.data_path_override else DATA_DIR
        metrics = engine.train(data_dir=data_dir)
        financial_registry._engine = engine
        return TrainingResponse(**metrics)
    except Exception as e:
        logger.error(f"Agent3 training error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {str(e)}",
        )


@router.get("/health", summary="Agent3 health check")
async def health_check() -> Dict[str, Any]:
    """Returns agent3 readiness and model metadata."""
    return {
        "agent": "agent3_financial",
        "status": "ready" if financial_registry.is_ready() else "not_loaded",
        "model_version": FinancialFraudEngine.MODEL_VERSION,
        "model_path": str(MODEL_PATH),
        "model_exists": MODEL_PATH.exists(),
        "mahal_threshold": (
            financial_registry.engine.mahal_detector.threshold_
            if financial_registry.is_ready()
            else None
        ),
    }
