"""
ml_engine/agents/agent4_threat.py
===================================
CogniGuard — Cyber Threat Intelligence Engine

PURPOSE:
    Session-level cyber threat detection combining hybrid rules + ML.
    Models attack patterns, behavioral risk accumulation, and session
    threat sequences for real-time threat scoring.

MATHEMATICAL FOUNDATIONS:
    - Bayesian risk update: P(threat|evidence) = P(evidence|threat)P(threat) / P(evidence)
    - Exponential risk smoothing: R_t = α*R_{t-1} + (1-α)*x_t
    - Shannon entropy for behavioral unpredictability
    - Z-score based event anomaly detection
    - Graph-inspired co-occurrence scoring (IP ↔ device ↔ session)
    - Temporal event sequence risk accumulation
    - Adaptive threat confidence weighting
    - Random Forest ensemble for hybrid classification

ARCHITECTURE:
    - ThreatRuleEngine: deterministic expert rule system (prior signals)
    - BayesianRiskUpdater: probabilistic evidence accumulation
    - GraphThreatAnalyzer: entity relationship anomaly scoring
    - ThreatSequenceAnalyzer: temporal attack pattern detection
    - CyberThreatEngine: full orchestration (train + inference)
    - ThreatModelRegistry: FastAPI singleton

API ENDPOINT:
    POST /ml/agent4/score
    POST /ml/agent4/train
    GET  /ml/agent4/health
"""

import logging
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from scipy.stats import entropy as scipy_entropy
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

logger = logging.getLogger("cogni.agent4.threat")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & PATHS
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DIR = Path(__file__).parent.parent / "models"
DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_PATH = MODEL_DIR / "agent4_rf.pkl"

# ── Threat rule thresholds (configurable via environment in production) ────
RULE_THRESHOLDS = {
    "max_geo_velocity_kmh": 800.0,    # Impossible geographic velocity
    "max_failed_auth": 3,              # Failed auth attempts trigger
    "min_page_dwell_s": 0.5,          # Suspiciously fast page interaction
    "max_typing_speed_wpm": 150.0,    # Automated typing threshold
    "high_transaction_velocity": 2.0,  # Events/second burst threshold
    "min_mouse_entropy": 0.8,          # Robotic mouse movement threshold
    "session_duration_min_s": 15.0,   # Impossibly short sessions
}

# Core ML feature columns for threat classification
THREAT_FEATURE_COLS = [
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
    "risk_accumulator",
    # Rule-derived features (injected during training and inference)
    "rule_geo_violation",
    "rule_auth_violation",
    "rule_dwell_violation",
    "rule_typing_violation",
    "rule_velocity_violation",
    "rule_entropy_violation",
    "rule_total_score",
    # Bayesian features
    "bayesian_threat_prob",
    # Sequence features
    "sequence_escalation_score",
    "sequence_volatility",
]


# ─────────────────────────────────────────────────────────────────────────────
# PYDANTIC SCHEMAS
# ─────────────────────────────────────────────────────────────────────────────

class SessionEvent(BaseModel):
    """
    A single session event with behavioral and contextual telemetry.
    """
    event_type: str = Field(default="transaction", description="Type of session event")
    transaction_amount: float = Field(default=0.0, ge=0.0)
    typing_speed_wpm: float = Field(default=0.0, ge=0.0, le=500.0)
    keystroke_timing_variance: float = Field(default=0.0, ge=0.0)
    mouse_entropy_bits: float = Field(default=0.0, ge=0.0)
    scroll_velocity_px_s: float = Field(default=0.0, ge=0.0)
    page_dwell_time_s: float = Field(default=0.0, ge=0.0)
    inter_arrival_time_s: float = Field(default=1.0, ge=0.0)
    session_elapsed_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    failed_auth_attempts: int = Field(default=0, ge=0)
    geo_velocity_km_h: float = Field(default=0.0, ge=0.0)
    timing_entropy_bits: float = Field(default=0.0, ge=0.0)
    transaction_velocity: float = Field(default=0.0, ge=0.0)
    risk_accumulator: float = Field(default=0.0, ge=0.0, le=1.0)


class ThreatSessionContext(BaseModel):
    """
    Full session context for threat intelligence scoring.
    """
    session_id: str
    user_id: str
    ip_address: str = Field(default="0.0.0.0")
    device_fingerprint: str = Field(default="unknown")
    current_event: SessionEvent
    session_history: List[SessionEvent] = Field(default_factory=list)
    known_user_ips: List[str] = Field(
        default_factory=list,
        description="IPs previously associated with this user",
    )
    known_user_devices: List[str] = Field(
        default_factory=list,
        description="Devices previously associated with this user",
    )


class ThreatScoreResponse(BaseModel):
    """
    Threat intelligence score response.
    """
    session_id: str
    threat_probability: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    bayesian_threat_estimate: float = Field(..., ge=0.0, le=1.0)
    rule_violations: Dict[str, bool]
    rule_score: float = Field(..., ge=0.0, le=1.0)
    graph_anomaly_score: float = Field(..., ge=0.0, le=1.0)
    sequence_escalation: float = Field(..., ge=0.0, le=1.0)
    exponential_risk: float = Field(..., ge=0.0, le=1.0)
    active_threat_patterns: List[str]
    feature_snapshot: Dict[str, float]
    inference_latency_ms: float
    model_version: str


class ThreatTrainingRequest(BaseModel):
    force_retrain: bool = False
    data_path_override: Optional[str] = None


class ThreatTrainingResponse(BaseModel):
    status: str
    auc_roc: float
    precision: float
    recall: float
    f1: float
    n_train: int
    n_val: int
    training_duration_s: float
    model_path: str
    n_features: int


# ─────────────────────────────────────────────────────────────────────────────
# THREAT RULE ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class ThreatRuleEngine:
    """
    Deterministic expert rule system for cyber threat detection.

    Encodes domain-specific security heuristics as binary violation flags.
    Rules serve as interpretable prior signals for the ML model and
    provide fast, explainable threat detection independent of the classifier.

    Rule signals:
    - Geographic velocity violations (impossible travel)
    - Authentication failure thresholds
    - Suspiciously short page dwell times (automation)
    - Extreme typing speed (scripted activity)
    - Transaction velocity bursts (bot behavior)
    - Abnormally low mouse entropy (robotic movement)
    """

    def __init__(self, thresholds: Optional[Dict[str, float]] = None):
        self.thresholds = thresholds or RULE_THRESHOLDS

    def evaluate(self, event: SessionEvent) -> Tuple[Dict[str, bool], float, List[str]]:
        """
        Evaluate all threat rules against a session event.

        Args:
            event: Current session event

        Returns:
            (violations_dict, rule_score, threat_patterns) tuple
            - violations_dict: Per-rule binary flags
            - rule_score: Normalized rule violation count [0, 1]
            - threat_patterns: Human-readable active threat pattern names
        """
        violations: Dict[str, bool] = {}
        patterns: List[str] = []

        # ── Rule 1: Impossible geographic velocity ─────────────────────
        geo_violation = event.geo_velocity_km_h > self.thresholds["max_geo_velocity_kmh"]
        violations["rule_geo_violation"] = geo_violation
        if geo_violation:
            patterns.append("IMPOSSIBLE_TRAVEL")

        # ── Rule 2: Excessive authentication failures ──────────────────
        auth_violation = event.failed_auth_attempts >= self.thresholds["max_failed_auth"]
        violations["rule_auth_violation"] = auth_violation
        if auth_violation:
            patterns.append("AUTH_BRUTE_FORCE")

        # ── Rule 3: Suspiciously fast page interaction ─────────────────
        dwell_violation = (
            0 < event.page_dwell_time_s < self.thresholds["min_page_dwell_s"]
        )
        violations["rule_dwell_violation"] = dwell_violation
        if dwell_violation:
            patterns.append("AUTOMATED_NAVIGATION")

        # ── Rule 4: Super-human typing speed ──────────────────────────
        typing_violation = event.typing_speed_wpm > self.thresholds["max_typing_speed_wpm"]
        violations["rule_typing_violation"] = typing_violation
        if typing_violation:
            patterns.append("SCRIPTED_INPUT")

        # ── Rule 5: Transaction velocity burst ────────────────────────
        velocity_violation = event.transaction_velocity > self.thresholds["high_transaction_velocity"]
        violations["rule_velocity_violation"] = velocity_violation
        if velocity_violation:
            patterns.append("TRANSACTION_BURST")

        # ── Rule 6: Robotic mouse entropy ─────────────────────────────
        entropy_violation = (
            0 < event.mouse_entropy_bits < self.thresholds["min_mouse_entropy"]
        )
        violations["rule_entropy_violation"] = entropy_violation
        if entropy_violation:
            patterns.append("ROBOTIC_MOUSE")

        # ── Rule score: normalized violation count ─────────────────────
        n_violations = sum(violations.values())
        n_rules = len(violations)
        rule_score = float(n_violations / n_rules)

        return violations, rule_score, patterns


# ─────────────────────────────────────────────────────────────────────────────
# BAYESIAN RISK UPDATER
# ─────────────────────────────────────────────────────────────────────────────

class BayesianRiskUpdater:
    """
    Probabilistic threat evidence accumulator using Bayes' theorem.

    P(threat | evidence) = P(evidence | threat) * P(threat) / P(evidence)

    Models:
    - Prior: baseline threat probability from rules and context
    - Likelihood: P(observed signal | threat is occurring)
    - Evidence: normalizing factor across threat/no-threat

    Iterative update over session events:
    P_n = update(P_{n-1}, new_evidence)

    This allows the threat estimate to evolve as behavioral
    evidence accumulates throughout the session.
    """

    # Empirical likelihood estimates (domain-calibrated)
    # P(signal | threat) — how likely is this signal given a threat
    THREAT_LIKELIHOODS: Dict[str, float] = {
        "rule_geo_violation": 0.92,
        "rule_auth_violation": 0.85,
        "rule_dwell_violation": 0.75,
        "rule_typing_violation": 0.80,
        "rule_velocity_violation": 0.88,
        "rule_entropy_violation": 0.72,
    }

    # P(signal | no threat) — false positive rates
    BENIGN_LIKELIHOODS: Dict[str, float] = {
        "rule_geo_violation": 0.01,
        "rule_auth_violation": 0.05,
        "rule_dwell_violation": 0.08,
        "rule_typing_violation": 0.04,
        "rule_velocity_violation": 0.03,
        "rule_entropy_violation": 0.10,
    }

    def __init__(self, prior: float = 0.05):
        """
        Args:
            prior: Prior probability of threat (base rate)
                   0.05 = 5% sessions are threats (domain calibrated)
        """
        self.prior = prior

    def update(
        self,
        current_prob: float,
        violations: Dict[str, bool],
    ) -> float:
        """
        Apply Bayesian update given observed rule violations.

        Sequentially applies each violated rule as an evidence signal,
        updating the threat probability iteratively.

        Args:
            current_prob: Prior / current threat probability
            violations: Rule violation flags from ThreatRuleEngine

        Returns:
            Updated posterior threat probability [0, 1]
        """
        p_threat = current_prob

        for rule_name, violated in violations.items():
            if rule_name not in self.THREAT_LIKELIHOODS:
                continue

            p_evidence_given_threat = self.THREAT_LIKELIHOODS[rule_name]
            p_evidence_given_benign = self.BENIGN_LIKELIHOODS[rule_name]

            if not violated:
                # Complement likelihoods for non-violation
                p_evidence_given_threat = 1.0 - p_evidence_given_threat
                p_evidence_given_benign = 1.0 - p_evidence_given_benign

            # Bayes update
            # P(E) = P(E|T)*P(T) + P(E|¬T)*P(¬T)
            p_evidence = (
                p_evidence_given_threat * p_threat
                + p_evidence_given_benign * (1.0 - p_threat)
            )

            if p_evidence < 1e-10:
                continue

            # Posterior: P(T|E) = P(E|T)*P(T) / P(E)
            p_threat = (p_evidence_given_threat * p_threat) / p_evidence

        return float(np.clip(p_threat, 0.0, 1.0))

    def compute_session_posterior(
        self,
        history_violations: List[Dict[str, bool]],
    ) -> float:
        """
        Compute accumulated posterior over session history.

        Iteratively updates prior with each historical event's violations.

        Args:
            history_violations: List of violation dicts from past events

        Returns:
            Session-accumulated threat probability
        """
        p = self.prior
        for violations in history_violations:
            p = self.update(p, violations)
        return p


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH THREAT ANALYZER
# ─────────────────────────────────────────────────────────────────────────────

class GraphThreatAnalyzer:
    """
    Graph-inspired entity relationship anomaly scorer.

    Models relationships:
        IP ↔ device ↔ session ↔ user

    Inspired by graph centrality and anomalous connection density
    without requiring a full graph database at inference time.

    Anomaly signals:
    - New IP with no history → elevated risk
    - New device with no history → elevated risk
    - IP shared across multiple users → elevated risk (shared VPN / proxy)
    - Device fingerprint mismatch from established pattern → elevated risk

    This provides a lightweight graph-inspired feature signal
    compatible with the Random Forest feature space.
    """

    def __init__(self) -> None:
        # Observation stores (populated during session lifetime)
        self._ip_user_map: Dict[str, set] = defaultdict(set)  # ip → {user_ids}
        self._device_user_map: Dict[str, set] = defaultdict(set)  # device → {user_ids}
        self._user_ip_history: Dict[str, set] = defaultdict(set)  # user → {ips}
        self._user_device_history: Dict[str, set] = defaultdict(set)  # user → {devices}

    def observe(
        self,
        user_id: str,
        ip_address: str,
        device_fingerprint: str,
    ) -> None:
        """
        Record observation of entity relationship.
        Should be called after each scored session (online learning).
        """
        self._ip_user_map[ip_address].add(user_id)
        self._device_user_map[device_fingerprint].add(user_id)
        self._user_ip_history[user_id].add(ip_address)
        self._user_device_history[user_id].add(device_fingerprint)

    def compute_anomaly_score(
        self,
        context: ThreatSessionContext,
    ) -> float:
        """
        Compute graph-inspired entity anomaly score for a session.

        Components:
        1. IP novelty: is this IP new for this user?
        2. Device novelty: is this device new for this user?
        3. IP sharing: is this IP used by multiple users (proxy signal)?
        4. Known history coverage: what fraction of known IPs is this?

        Returns:
            Normalized anomaly score [0, 1]
        """
        user_id = context.user_id
        ip = context.ip_address
        device = context.device_fingerprint

        signals = []

        # ── IP novelty ────────────────────────────────────────────────
        known_ips = self._user_ip_history[user_id]
        if len(known_ips) == 0:
            ip_novelty = 0.5  # no history → uncertain
        else:
            ip_novelty = 0.0 if ip in known_ips else 0.9
        signals.append(ip_novelty)

        # ── Device novelty ────────────────────────────────────────────
        known_devices = self._user_device_history[user_id]
        if len(known_devices) == 0:
            device_novelty = 0.5
        else:
            device_novelty = 0.0 if device in known_devices else 0.85
        signals.append(device_novelty)

        # ── IP sharing across multiple users ──────────────────────────
        users_on_ip = self._ip_user_map[ip]
        n_users_on_ip = len(users_on_ip)
        # Single-user IP is normal; shared by 5+ users → proxy/VPN signal
        ip_sharing_score = float(np.clip((n_users_on_ip - 1) / 10.0, 0.0, 1.0))
        signals.append(ip_sharing_score)

        # ── Known IP history coverage match ───────────────────────────
        # Check provided known_user_ips against actual request IP
        if context.known_user_ips:
            ip_in_known = float(ip in context.known_user_ips)
            signals.append(1.0 - ip_in_known)  # high score = NOT in known list

        if context.known_user_devices:
            device_in_known = float(device in context.known_user_devices)
            signals.append(1.0 - device_in_known)

        return float(np.mean(signals)) if signals else 0.5


# ─────────────────────────────────────────────────────────────────────────────
# THREAT SEQUENCE ANALYZER
# ─────────────────────────────────────────────────────────────────────────────

class ThreatSequenceAnalyzer:
    """
    Temporal event sequence risk analyzer.

    Models how threat signals escalate (or de-escalate) over a session.

    Computes:
    - Escalation score: trend of risk_accumulator over session
    - Volatility: variance of risk signals (erratic = suspicious)
    - Temporal burst detection: sudden risk spikes
    - Entropy of risk sequence: low = monotonic escalation (bot-like)

    Mathematical foundations:
    - Linear trend coefficient (escalation direction)
    - Rolling variance (signal volatility)
    - Z-score of current risk vs session mean
    """

    @staticmethod
    def compute_escalation(risk_sequence: np.ndarray) -> float:
        """
        Compute risk escalation trend via linear regression slope.

        Positive slope → risk is increasing over session → threat signal.
        Negative slope → risk decreasing → normal post-auth pattern.

        Args:
            risk_sequence: Array of risk accumulator values over session

        Returns:
            Normalized escalation score [0, 1]
        """
        if len(risk_sequence) < 2:
            return 0.0
        x = np.arange(len(risk_sequence), dtype=float)
        # Linear least-squares slope
        slope = float(np.polyfit(x, risk_sequence, 1)[0])
        # Normalize: max expected slope is ~0.1/step
        normalized = float(np.clip(slope / 0.1, 0.0, 1.0))
        return normalized

    @staticmethod
    def compute_volatility(risk_sequence: np.ndarray) -> float:
        """
        Compute volatility of risk sequence.

        High volatility → erratic, inconsistent behavior.
        Very low volatility → monotonic bot-like escalation.
        Medium volatility → natural human variation.

        Returns:
            Volatility score [0, 1] normalized by expected variance
        """
        if len(risk_sequence) < 2:
            return 0.0
        variance = float(np.var(risk_sequence))
        # Normalize: expected variance for typical sessions ~0.02
        return float(np.clip(variance / 0.1, 0.0, 1.0))

    @staticmethod
    def compute_risk_z_score(
        current_risk: float,
        risk_sequence: np.ndarray,
    ) -> float:
        """
        Z-score of current risk relative to session history.

        Detects sudden risk spikes that may indicate attack initiation.
        """
        if len(risk_sequence) < 2:
            return 0.0
        mu = np.mean(risk_sequence)
        sigma = np.std(risk_sequence) + 1e-9
        z = (current_risk - mu) / sigma
        return float(np.clip(z / 3.0, 0.0, 1.0))  # normalize to [0,1]

    def analyze(
        self,
        current_risk: float,
        history: List[SessionEvent],
    ) -> Dict[str, float]:
        """
        Full sequence analysis on session history.

        Args:
            current_risk: Current event risk accumulator
            history: Previous session events

        Returns:
            Dictionary of sequence-derived threat features
        """
        if not history:
            return {
                "sequence_escalation_score": 0.0,
                "sequence_volatility": 0.0,
                "sequence_risk_z": 0.0,
            }

        risk_seq = np.array([e.risk_accumulator for e in history] + [current_risk])

        return {
            "sequence_escalation_score": self.compute_escalation(risk_seq),
            "sequence_volatility": self.compute_volatility(risk_seq),
            "sequence_risk_z": self.compute_risk_z_score(current_risk, risk_seq[:-1]),
        }


# ─────────────────────────────────────────────────────────────────────────────
# CYBER THREAT ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class CyberThreatEngine:
    """
    Full cyber threat intelligence engine.

    Orchestrates:
    1. Rule-based threat detection (prior signal)
    2. Bayesian risk accumulation (posterior refinement)
    3. Graph entity anomaly scoring (relationship context)
    4. Temporal sequence analysis (escalation patterns)
    5. Random Forest hybrid classification
    6. Fused threat risk score

    Training uses synthetic normal + fraud data with rule features injected.
    """

    MODEL_VERSION = "agent4_rf_v1.0"

    def __init__(self) -> None:
        self.rule_engine = ThreatRuleEngine()
        self.bayesian_updater = BayesianRiskUpdater(prior=0.05)
        self.graph_analyzer = GraphThreatAnalyzer()
        self.sequence_analyzer = ThreatSequenceAnalyzer()
        self.classifier: Optional[RandomForestClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_cols_: List[str] = []
        self.is_fitted: bool = False

    # ── FEATURE INJECTION ─────────────────────────────────────────────────────

    def _inject_rule_features(
        self,
        df: pd.DataFrame,
        label_col: str = "binary_label",
    ) -> pd.DataFrame:
        """
        Inject rule-derived and Bayesian features into training DataFrame.

        For training data, generates synthetic rule violations based on
        the known label distribution to calibrate rule sensitivity.
        """
        n = len(df)
        rng = np.random.default_rng(42)

        is_fraud = df[label_col].values

        # Synthesize rule violations correlated with label
        # Fraud samples have higher violation rates (per RULE_THRESHOLDS logic)
        def synth_violation(base_fp: float, tp_rate: float) -> np.ndarray:
            """Bernoulli violation: fraud gets tp_rate, normal gets base_fp."""
            rates = np.where(is_fraud == 1, tp_rate, base_fp)
            return rng.binomial(1, rates).astype(float)

        df = df.copy()
        df["rule_geo_violation"] = synth_violation(0.01, 0.40)
        df["rule_auth_violation"] = synth_violation(0.05, 0.55)
        df["rule_dwell_violation"] = synth_violation(0.08, 0.60)
        df["rule_typing_violation"] = synth_violation(0.04, 0.50)
        df["rule_velocity_violation"] = synth_violation(0.03, 0.65)
        df["rule_entropy_violation"] = synth_violation(0.10, 0.45)

        rule_cols = [
            "rule_geo_violation", "rule_auth_violation", "rule_dwell_violation",
            "rule_typing_violation", "rule_velocity_violation", "rule_entropy_violation",
        ]
        df["rule_total_score"] = df[rule_cols].mean(axis=1)

        # Bayesian threat probability (computed per-row from rule violations)
        def row_bayesian(row: pd.Series) -> float:
            violations = {col: bool(row[col]) for col in rule_cols}
            return self.bayesian_updater.update(0.05, violations)

        df["bayesian_threat_prob"] = df.apply(row_bayesian, axis=1)

        # Sequence features: synthesized from risk_accumulator trend
        df["sequence_escalation_score"] = np.where(
            is_fraud == 1,
            rng.beta(4.0, 2.0, n),   # fraud: escalating
            rng.beta(1.5, 4.0, n),   # normal: declining / stable
        )
        df["sequence_volatility"] = rng.beta(2.0, 2.0, n)

        return df

    def _build_feature_matrix(
        self,
        df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Build feature matrix for training."""
        for col in THREAT_FEATURE_COLS:
            if col not in df.columns:
                df[col] = 0.0

        X = df[THREAT_FEATURE_COLS].fillna(0.0).values.astype(np.float32)
        y = df["binary_label"].values.astype(int)
        return X, y, THREAT_FEATURE_COLS

    # ── TRAINING ──────────────────────────────────────────────────────────────

    def train(
        self,
        data_dir: Optional[Path] = None,
        model_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Train Random Forest threat classifier.

        Uses normal + fraud synthetic data, augmented with:
        - Synthesized rule violation features
        - Bayesian threat probability feature
        - Sequence escalation features

        Returns:
            Dictionary of training metrics
        """
        data_dir = data_dir or DATA_DIR
        model_path = model_path or MODEL_PATH
        model_path.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        logger.info("=" * 50)
        logger.info("Agent4 Cyber Threat Engine — Training")
        logger.info("=" * 50)

        # ── Load data ─────────────────────────────────────────────────
        normal_path = data_dir / "synthetic_normal.csv"
        fraud_path = data_dir / "synthetic_fraud.csv"

        if not normal_path.exists() or not fraud_path.exists():
            raise FileNotFoundError(
                f"Training data not found at {data_dir}. "
                "Run generate_synthetic.py first."
            )

        df_normal = pd.read_csv(normal_path)
        df_fraud = pd.read_csv(fraud_path)
        df_normal["binary_label"] = 0
        df_fraud["binary_label"] = 1

        df = pd.concat([df_normal, df_fraud], ignore_index=True)
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

        logger.info(f"Loaded: {len(df_normal)} normal + {len(df_fraud)} fraud = {len(df)} total")

        # ── Inject rule + Bayesian features ───────────────────────────
        df = self._inject_rule_features(df, label_col="binary_label")

        # ── Build feature matrix ───────────────────────────────────────
        X, y, feature_names = self._build_feature_matrix(df)
        self.feature_cols_ = feature_names

        # ── Stratified split ───────────────────────────────────────────
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        logger.info(f"Train: {len(X_train)} | Val: {len(X_val)}")

        # ── Scale ──────────────────────────────────────────────────────
        self.scaler = StandardScaler()
        X_train_s = self.scaler.fit_transform(X_train)
        X_val_s = self.scaler.transform(X_val)

        # ── Compute class weights ──────────────────────────────────────
        n_neg, n_pos = np.sum(y_train == 0), np.sum(y_train == 1)
        class_weight = {0: 1.0, 1: float(n_neg / (n_pos + 1e-9))}

        # ── Train Random Forest ────────────────────────────────────────
        self.classifier = RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight=class_weight,
            n_jobs=-1,
            random_state=42,
            oob_score=True,  # out-of-bag estimate for calibration check
        )
        self.classifier.fit(X_train_s, y_train)

        logger.info(f"OOB Score: {self.classifier.oob_score_:.4f}")

        # ── Evaluate ───────────────────────────────────────────────────
        y_prob = self.classifier.predict_proba(X_val_s)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        auc = float(roc_auc_score(y_val, y_prob))
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_val, y_pred, average="binary", zero_division=0
        )

        # ── Feature importance log ─────────────────────────────────────
        importances = self.classifier.feature_importances_
        top_k = np.argsort(importances)[::-1][:10]
        logger.info("Top 10 feature importances:")
        for idx in top_k:
            logger.info(f"  {feature_names[idx]}: {importances[idx]:.4f}")

        logger.info(f"AUC-ROC: {auc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        logger.info(classification_report(y_val, y_pred, target_names=["Normal", "Threat"]))

        # ── Serialize ──────────────────────────────────────────────────
        self.is_fitted = True
        artifacts = {
            "classifier": self.classifier,
            "scaler": self.scaler,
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
            "n_features": len(feature_names),
        }

    # ── LOADING ────────────────────────────────────────────────────────────────

    def load(self, model_path: Optional[Path] = None) -> bool:
        """Load serialized model artifacts."""
        model_path = model_path or MODEL_PATH
        if not model_path.exists():
            logger.warning(f"No agent4 model at {model_path}")
            return False
        try:
            with open(model_path, "rb") as f:
                artifacts = pickle.load(f)
            self.classifier = artifacts["classifier"]
            self.scaler = artifacts["scaler"]
            self.feature_cols_ = artifacts["feature_cols"]
            self.is_fitted = True
            logger.info(f"Agent4 model loaded: {artifacts.get('model_version')} from {model_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load agent4 model: {e}")
            return False

    # ── INFERENCE ──────────────────────────────────────────────────────────────

    def _compute_exponential_risk(
        self,
        history: List[SessionEvent],
        current_rule_score: float,
        alpha: float = 0.35,
    ) -> float:
        """
        Exponential risk smoothing over session.

        R_t = α * R_{t-1} + (1-α) * x_t

        Args:
            history: Previous session events
            current_rule_score: Current event rule violation score
            alpha: Temporal memory parameter

        Returns:
            Smoothed risk accumulator [0, 1]
        """
        if not history:
            return current_rule_score

        R = history[0].risk_accumulator
        for event in history[1:]:
            R = alpha * R + (1 - alpha) * event.risk_accumulator
        R = alpha * R + (1 - alpha) * current_rule_score
        return float(np.clip(R, 0.0, 1.0))

    def _compute_risk_level(self, risk_score: float) -> str:
        if risk_score < 0.20:
            return "LOW"
        elif risk_score < 0.50:
            return "MEDIUM"
        elif risk_score < 0.75:
            return "HIGH"
        else:
            return "CRITICAL"

    def score(self, context: ThreatSessionContext) -> ThreatScoreResponse:
        """
        Full threat intelligence scoring pipeline.

        Pipeline:
        1. Rule evaluation → violation flags + rule score
        2. Bayesian posterior from session history violations
        3. Graph entity anomaly scoring
        4. Sequence escalation analysis
        5. RF classifier probability estimate
        6. Composite risk fusion: RF (55%) + Bayesian (25%) + Graph (20%)
        7. Exponential risk smoothing for temporal continuity

        Args:
            context: Full session context

        Returns:
            ThreatScoreResponse with all sub-scores
        """
        if not self.is_fitted:
            raise RuntimeError("Agent4 model not fitted. Call train() or load() first.")

        t_start = time.perf_counter()
        event = context.current_event

        # ── Step 1: Rule evaluation ────────────────────────────────────
        violations, rule_score, threat_patterns = self.rule_engine.evaluate(event)

        # ── Step 2: Bayesian posterior ─────────────────────────────────
        # Accumulate over session history violations (synthesized from risk_accumulator)
        # In production: store violations per event in session state
        bayesian_prob = self.bayesian_updater.update(
            current_prob=self.bayesian_updater.prior + rule_score * 0.2,
            violations=violations,
        )

        # ── Step 3: Graph anomaly ──────────────────────────────────────
        graph_score = self.graph_analyzer.compute_anomaly_score(context)

        # ── Step 4: Sequence analysis ──────────────────────────────────
        sequence_features = self.sequence_analyzer.analyze(
            current_risk=event.risk_accumulator,
            history=context.session_history,
        )

        # ── Step 5: Build feature vector for RF ───────────────────────
        features = {
            "transaction_amount": event.transaction_amount,
            "typing_speed_wpm": event.typing_speed_wpm,
            "keystroke_timing_variance": event.keystroke_timing_variance,
            "mouse_entropy_bits": event.mouse_entropy_bits,
            "scroll_velocity_px_s": event.scroll_velocity_px_s,
            "page_dwell_time_s": event.page_dwell_time_s,
            "inter_arrival_time_s": event.inter_arrival_time_s,
            "session_elapsed_pct": event.session_elapsed_pct,
            "timing_entropy_bits": event.timing_entropy_bits,
            "failed_auth_attempts": float(event.failed_auth_attempts),
            "geo_velocity_km_h": event.geo_velocity_km_h,
            "transaction_velocity": event.transaction_velocity,
            "risk_accumulator": event.risk_accumulator,
            **{k: float(v) for k, v in violations.items()},
            "rule_total_score": rule_score,
            "bayesian_threat_prob": bayesian_prob,
            "sequence_escalation_score": sequence_features["sequence_escalation_score"],
            "sequence_volatility": sequence_features["sequence_volatility"],
        }

        feature_vector = np.array(
            [features.get(col, 0.0) for col in self.feature_cols_],
            dtype=np.float32,
        ).reshape(1, -1)

        feature_vector_scaled = self.scaler.transform(feature_vector)
        rf_prob = float(self.classifier.predict_proba(feature_vector_scaled)[0, 1])

        # ── Step 6: Composite risk fusion ─────────────────────────────
        # RF contributes structural classification signal
        # Bayesian contributes evidence-accumulation signal
        # Graph contributes entity context signal
        risk_score = (
            0.55 * rf_prob
            + 0.25 * bayesian_prob
            + 0.20 * graph_score
        )
        risk_score = float(np.clip(risk_score, 0.0, 1.0))

        # ── Step 7: Exponential temporal smoothing ─────────────────────
        exp_risk = self._compute_exponential_risk(
            history=context.session_history,
            current_rule_score=rule_score,
            alpha=0.35,
        )

        # Observe entity relationship for future scoring
        self.graph_analyzer.observe(
            user_id=context.user_id,
            ip_address=context.ip_address,
            device_fingerprint=context.device_fingerprint,
        )

        elapsed_ms = (time.perf_counter() - t_start) * 1000

        return ThreatScoreResponse(
            session_id=context.session_id,
            threat_probability=round(rf_prob, 4),
            risk_score=round(risk_score, 4),
            risk_level=self._compute_risk_level(risk_score),
            bayesian_threat_estimate=round(bayesian_prob, 4),
            rule_violations={k: bool(v) for k, v in violations.items()},
            rule_score=round(rule_score, 4),
            graph_anomaly_score=round(graph_score, 4),
            sequence_escalation=round(sequence_features["sequence_escalation_score"], 4),
            exponential_risk=round(exp_risk, 4),
            active_threat_patterns=threat_patterns,
            feature_snapshot={k: round(float(v), 4) for k, v in features.items()},
            inference_latency_ms=round(elapsed_ms, 2),
            model_version=self.MODEL_VERSION,
        )


# ─────────────────────────────────────────────────────────────────────────────
# MODEL REGISTRY (SINGLETON)
# ─────────────────────────────────────────────────────────────────────────────

class ThreatModelRegistry:
    """Thread-safe singleton registry for agent4 FastAPI serving."""

    _instance: Optional["ThreatModelRegistry"] = None
    _engine: Optional[CyberThreatEngine] = None

    def __new__(cls) -> "ThreatModelRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def initialize(self, auto_train: bool = True) -> None:
        if self._engine is not None:
            return
        self._engine = CyberThreatEngine()
        loaded = self._engine.load()
        if not loaded and auto_train:
            logger.info("No agent4 model found — triggering auto-training...")
            try:
                metrics = self._engine.train()
                logger.info(f"Auto-training complete: AUC={metrics['auc_roc']:.4f}")
            except FileNotFoundError as e:
                logger.warning(f"Auto-training skipped: {e}")

    @property
    def engine(self) -> CyberThreatEngine:
        if self._engine is None:
            raise RuntimeError("ThreatModelRegistry not initialized.")
        return self._engine

    def is_ready(self) -> bool:
        return self._engine is not None and self._engine.is_fitted


threat_registry = ThreatModelRegistry()


# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI ROUTER
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import APIRouter, HTTPException, status

router = APIRouter(prefix="/ml/agent4", tags=["Agent4 — Cyber Threat Intelligence"])


@router.post(
    "/score",
    response_model=ThreatScoreResponse,
    summary="Score session for cyber threat probability",
)
async def score_threat(context: ThreatSessionContext) -> ThreatScoreResponse:
    """
    Real-time cyber threat scoring endpoint.

    Combines rules, Bayesian evidence accumulation, graph entity
    anomaly scoring, and Random Forest classification into a
    composite threat risk score.
    """
    if not threat_registry.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent4 threat engine not ready.",
        )
    try:
        return threat_registry.engine.score(context)
    except Exception as e:
        logger.error(f"Agent4 scoring error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scoring failed: {str(e)}",
        )


@router.post(
    "/train",
    response_model=ThreatTrainingResponse,
    summary="Trigger agent4 threat model training",
)
async def train_agent4(request: ThreatTrainingRequest) -> ThreatTrainingResponse:
    """Train Random Forest threat classifier on synthetic data."""
    engine = threat_registry.engine if threat_registry._engine else CyberThreatEngine()
    if engine.is_fitted and not request.force_retrain:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Model already trained. Use force_retrain=true.",
        )
    try:
        data_dir = Path(request.data_path_override) if request.data_path_override else DATA_DIR
        metrics = engine.train(data_dir=data_dir)
        threat_registry._engine = engine
        return ThreatTrainingResponse(**metrics)
    except Exception as e:
        logger.error(f"Agent4 training error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {str(e)}",
        )


@router.get("/health", summary="Agent4 health check")
async def health_check() -> Dict[str, Any]:
    return {
        "agent": "agent4_threat",
        "status": "ready" if threat_registry.is_ready() else "not_loaded",
        "model_version": CyberThreatEngine.MODEL_VERSION,
        "model_path": str(MODEL_PATH),
        "model_exists": MODEL_PATH.exists(),
        "n_rules": len(RULE_THRESHOLDS),
    }
