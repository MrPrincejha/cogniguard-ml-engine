"""
ml_engine/orchestrator/trust_fusion.py
========================================
CogniGuard — Multi-Agent Trust Fusion Engine

PURPOSE:
    Central intelligence orchestrator that combines individual agent scores
    into a final behavioral trust score with full uncertainty quantification.

MATHEMATICAL FOUNDATIONS:
    - Confidence-aware inverse-variance weighted ensemble fusion:
        T = Σ(s_i / σ_i²) / Σ(1 / σ_i²)
    - Standard weighted ensemble:
        T = Σ(w_i * s_i) / Σ(w_i)
    - Bayesian trust update:
        P(trust | evidence) ∝ P(evidence | trust) * P(trust)
    - Temporal trust decay (exponential):
        T(t) = T₀ * exp(-λ * Δt)
    - Uncertainty propagation:
        σ_fused² = 1 / Σ(1 / σ_i²)
    - Risk level decision surface with hysteresis bands

ARCHITECTURE:
    - AgentScore: typed container for per-agent inference results
    - TrustFusionConfig: tunable fusion parameters
    - TemporalTrustDecay: session-age-aware trust degradation
    - BayesianTrustUpdater: session-history-aware posterior refinement
    - TrustFusionEngine: full orchestration and fusion logic
    - TrustFusionResult: authoritative output schema for backend

DESIGN PRINCIPLES:
    - Not naive averaging — uncertainty-aware confidence fusion
    - Agent weights dynamically adjusted by confidence signals
    - Trust is probabilistic, not binary
    - Temporal continuity: session history influences current trust
"""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

logger = logging.getLogger("cogni.orchestrator.trust_fusion")


# ─────────────────────────────────────────────────────────────────────────────
# ENUMS
# ─────────────────────────────────────────────────────────────────────────────

class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RecommendedAction(str, Enum):
    ALLOW = "ALLOW"
    STEP_UP_AUTH = "STEP_UP_AUTH"
    CHALLENGE = "CHALLENGE"
    BLOCK = "BLOCK"
    ESCALATE_SOC = "ESCALATE_SOC"


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrustFusionConfig:
    """
    Tunable parameters for trust fusion engine.

    Agent weights reflect domain expertise on relative agent importance:
    - Agent1 (behavioral LSTM): high-fidelity identity signal
    - Agent2 (anomaly autoencoder): unsupervised outlier detection
    - Agent3 (financial fraud): transaction-specific risk
    - Agent4 (cyber threat): session-level threat context
    - Agent5 (coercion): stress/duress behavioral signal

    Weights are normalized internally; ratios matter, not absolute values.
    """

    # Base agent weights (relative importance priors)
    agent_weights: Dict[str, float] = field(default_factory=lambda: {
        "agent1": 0.30,  # Behavioral identity LSTM — strongest identity signal
        "agent2": 0.20,  # Cognitive anomaly autoencoder — unsupervised support
        "agent3": 0.25,  # Financial fraud — transaction context critical
        "agent4": 0.15,  # Cyber threat — session security context
        "agent5": 0.10,  # Coercion detection — specialized, lower base weight
    })

    # Default uncertainty (σ²) when agent provides no confidence estimate
    default_uncertainty: float = 0.04  # σ² = 0.04 → σ = 0.2 (moderate confidence)

    # Temporal decay parameters
    decay_lambda: float = 0.001   # λ for T(t) = T₀ * exp(-λ * Δt)
    decay_max_age_s: float = 3600.0  # Sessions older than 1h decay to near-zero

    # Bayesian trust: prior for new sessions (no history)
    bayes_trust_prior: float = 0.85  # New sessions assumed mostly trustworthy

    # Fusion method: "confidence_aware" | "weighted_average" | "min_pool"
    fusion_method: str = "confidence_aware"

    # Risk level thresholds (on RISK score, where risk = 1 - trust)
    risk_thresholds: Dict[str, float] = field(default_factory=lambda: {
        "LOW": 0.25,
        "MEDIUM": 0.50,
        "HIGH": 0.75,
        "CRITICAL": 1.00,
    })

    # Action thresholds (on risk score)
    action_thresholds: Dict[str, float] = field(default_factory=lambda: {
        "ALLOW": 0.25,
        "STEP_UP_AUTH": 0.45,
        "CHALLENGE": 0.65,
        "BLOCK": 0.82,
        "ESCALATE_SOC": 1.00,
    })

    # Minimum agents required for confident fusion
    min_agents_required: int = 2

    # Hysteresis band width to prevent rapid risk level oscillation
    hysteresis_band: float = 0.05


# ─────────────────────────────────────────────────────────────────────────────
# DATA CONTAINERS
# ─────────────────────────────────────────────────────────────────────────────

class AgentScore(BaseModel):
    """
    Typed result container from one AI agent inference.

    Each agent produces a score in [0, 1] representing risk/threat probability.
    Trust = 1 - risk_score.

    Uncertainty (σ²) represents the agent's confidence:
    - Low σ² → high confidence
    - High σ² → low confidence (should contribute less to fusion)

    If the agent cannot produce a confidence estimate, default_uncertainty is used.
    """
    agent_id: str = Field(..., description="Unique agent identifier (agent1..agent5)")
    risk_score: float = Field(
        ...,
        ge=0.0, le=1.0,
        description="Agent risk estimate [0=safe, 1=extreme threat]",
    )
    confidence: float = Field(
        default=0.8,
        ge=0.0, le=1.0,
        description="Agent confidence in this estimate [0=low, 1=high]",
    )
    uncertainty: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Prediction uncertainty σ² (variance). Overrides confidence if provided.",
    )
    raw_output: Optional[Dict] = Field(
        default=None,
        description="Full agent output for explainability pipeline",
    )
    inference_latency_ms: float = Field(default=0.0, ge=0.0)
    timestamp: float = Field(default_factory=time.time)


class TrustFusionRequest(BaseModel):
    """
    Request to the trust fusion engine.

    Contains all agent scores for a session plus session metadata.
    """
    session_id: str
    user_id: str
    agent_scores: List[AgentScore] = Field(
        ...,
        min_length=1,
        description="Scores from available agents (subset allowed)",
    )
    session_start_timestamp: Optional[float] = Field(
        default=None,
        description="Session start time (UNIX timestamp) for decay computation",
    )
    previous_trust_score: Optional[float] = Field(
        default=None,
        ge=0.0, le=1.0,
        description="Trust score from previous fusion (for Bayesian continuity)",
    )
    session_event_count: int = Field(
        default=1,
        ge=1,
        description="Number of events in this session (for decay weighting)",
    )


class TrustFusionResult(BaseModel):
    """
    Authoritative trust fusion output consumed by backend.

    This is the final intelligence product of the entire ML engine.
    """
    session_id: str
    user_id: str

    # ── Core trust intelligence ──────────────────────────────────────────
    final_trust_score: float = Field(
        ..., ge=0.0, le=1.0,
        description="Final fused trust score [0=not trusted, 1=fully trusted]",
    )
    final_risk_score: float = Field(
        ..., ge=0.0, le=1.0,
        description="Complementary risk score = 1 - final_trust_score",
    )
    risk_level: RiskLevel
    recommended_action: RecommendedAction

    # ── Uncertainty quantification ────────────────────────────────────────
    fusion_uncertainty: float = Field(
        ..., ge=0.0,
        description="Propagated uncertainty σ² of the fused trust estimate",
    )
    confidence_interval_lower: float = Field(
        ..., ge=0.0, le=1.0,
        description="Lower bound of 95% confidence interval on trust score",
    )
    confidence_interval_upper: float = Field(
        ..., ge=0.0, le=1.0,
        description="Upper bound of 95% confidence interval on trust score",
    )

    # ── Per-agent breakdown ───────────────────────────────────────────────
    agent_contributions: Dict[str, float] = Field(
        ...,
        description="Effective weight of each agent in final score",
    )
    agent_risk_scores: Dict[str, float] = Field(
        ...,
        description="Raw risk score from each agent",
    )

    # ── Temporal signals ──────────────────────────────────────────────────
    temporal_decay_factor: float = Field(
        ..., ge=0.0, le=1.0,
        description="Decay factor applied (1.0 = fresh session, <1 = stale)",
    )
    bayesian_trust_estimate: float = Field(
        ..., ge=0.0, le=1.0,
        description="Bayesian posterior trust probability",
    )

    # ── Metadata ──────────────────────────────────────────────────────────
    fusion_method: str
    agents_used: List[str]
    agents_missing: List[str]
    total_inference_latency_ms: float
    fusion_latency_ms: float
    timestamp: float = Field(default_factory=time.time)


# ─────────────────────────────────────────────────────────────────────────────
# TEMPORAL TRUST DECAY
# ─────────────────────────────────────────────────────────────────────────────

class TemporalTrustDecay:
    """
    Exponential trust decay for session age management.

    T(t) = T₀ * exp(-λ * Δt)

    Older sessions or long-running sessions have decayed trust scores,
    reflecting the increasing uncertainty about behavioral continuity.

    Applications:
    - Stale session detection
    - Token refresh requirement triggering
    - Re-authentication threshold management

    λ tuning:
    - λ = 0.001 → half-life ≈ 693 seconds (~11 min)
    - λ = 0.0005 → half-life ≈ 23 min
    - λ = 0.0001 → half-life ≈ 2 hours
    """

    def __init__(self, decay_lambda: float = 0.001, max_age_s: float = 3600.0):
        self.decay_lambda = decay_lambda
        self.max_age_s = max_age_s

    def compute_decay_factor(self, session_start_timestamp: Optional[float]) -> float:
        """
        Compute multiplicative decay factor for a session.

        Args:
            session_start_timestamp: UNIX timestamp of session start

        Returns:
            Decay factor in (0, 1] (1.0 = brand new session)
        """
        if session_start_timestamp is None:
            return 1.0  # No timestamp → assume fresh session

        age_seconds = max(0.0, time.time() - session_start_timestamp)
        age_seconds = min(age_seconds, self.max_age_s)

        decay = float(np.exp(-self.decay_lambda * age_seconds))
        return float(np.clip(decay, 0.01, 1.0))  # floor at 1% to avoid zero trust

    def apply_decay(
        self,
        trust_score: float,
        session_start_timestamp: Optional[float],
    ) -> Tuple[float, float]:
        """
        Apply temporal decay to a trust score.

        Args:
            trust_score: Raw fused trust score [0, 1]
            session_start_timestamp: UNIX timestamp of session start

        Returns:
            (decayed_trust, decay_factor) tuple
        """
        decay_factor = self.compute_decay_factor(session_start_timestamp)
        # Decay pulls trust toward 0.5 (uncertainty), not toward 0
        # This avoids punishing legitimate long sessions too aggressively
        decayed = 0.5 + (trust_score - 0.5) * decay_factor
        return float(np.clip(decayed, 0.0, 1.0)), decay_factor


# ─────────────────────────────────────────────────────────────────────────────
# BAYESIAN TRUST UPDATER
# ─────────────────────────────────────────────────────────────────────────────

class BayesianTrustUpdater:
    """
    Session-history-aware trust posterior updater.

    Maintains a running trust probability estimate:
    P(trust_n | evidence₁..ₙ)

    Uses conjugate Beta-Binomial model for analytical tractability:
    - Prior: Beta(α₀, β₀) representing initial trust belief
    - Update: each event contributes trust (α) or distrust (β) mass
    - Posterior: Beta(α₀ + Σtrust, β₀ + Σdistrust)
    - Mean: α / (α + β)

    This naturally handles uncertainty:
    - Few events → wide posterior (high uncertainty)
    - Many consistent events → narrow posterior (high confidence)
    """

    def __init__(self, prior: float = 0.85, prior_strength: float = 5.0):
        """
        Args:
            prior: Initial trust probability (Beta distribution mean)
            prior_strength: Strength of prior (effective sample size)
                           Higher → prior is harder to update away from
        """
        # Beta distribution parameterization: α/(α+β) = prior
        # α + β = prior_strength
        self.alpha_0 = prior * prior_strength
        self.beta_0 = (1.0 - prior) * prior_strength

    def compute_posterior(
        self,
        risk_scores: List[float],
        previous_trust: Optional[float] = None,
    ) -> Tuple[float, float]:
        """
        Compute Bayesian posterior trust from a sequence of risk signals.

        Each risk score contributes:
        - High trust (low risk): adds to α (trust successes)
        - Low trust (high risk): adds to β (trust failures)

        Args:
            risk_scores: List of agent risk scores [0, 1]
            previous_trust: Previous session's trust (warm start if available)

        Returns:
            (posterior_trust_mean, posterior_uncertainty) tuple
        """
        alpha = self.alpha_0
        beta = self.beta_0

        # Warm start: incorporate previous trust into prior
        if previous_trust is not None:
            prev_strength = 3.0  # weight of previous session evidence
            alpha += previous_trust * prev_strength
            beta += (1.0 - previous_trust) * prev_strength

        # Update from current risk scores
        for risk in risk_scores:
            trust = 1.0 - risk
            alpha += trust
            beta += risk

        # Beta distribution mean and variance
        total = alpha + beta
        mean = alpha / total
        variance = (alpha * beta) / (total ** 2 * (total + 1))

        return float(np.clip(mean, 0.0, 1.0)), float(variance)


# ─────────────────────────────────────────────────────────────────────────────
# TRUST FUSION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class TrustFusionEngine:
    """
    Central multi-agent trust fusion orchestrator.

    Implements three fusion strategies:
    1. confidence_aware: Inverse-variance weighted fusion (recommended)
    2. weighted_average: Standard weighted average by agent priors
    3. min_pool: Conservative minimum-pooling (worst-case trust)

    The confidence_aware method is mathematically optimal for
    combining estimates with heterogeneous uncertainties:

        T = Σ(s_i / σ_i²) / Σ(1 / σ_i²)

    Where:
        s_i = agent i's risk score
        σ_i² = agent i's uncertainty (variance)
        Agents with lower uncertainty contribute more to fusion

    Fused uncertainty:
        σ_fused² = 1 / Σ(1 / σ_i²)
    """

    KNOWN_AGENTS = ["agent1", "agent2", "agent3", "agent4", "agent5"]

    def __init__(self, config: Optional[TrustFusionConfig] = None):
        self.cfg = config or TrustFusionConfig()
        self.decay_engine = TemporalTrustDecay(
            decay_lambda=self.cfg.decay_lambda,
            max_age_s=self.cfg.decay_max_age_s,
        )
        self.bayes_updater = BayesianTrustUpdater(
            prior=self.cfg.bayes_trust_prior,
            prior_strength=5.0,
        )

    # ── UNCERTAINTY RESOLUTION ────────────────────────────────────────────────

    def _resolve_uncertainty(self, score: AgentScore) -> float:
        """
        Resolve agent uncertainty σ².

        Priority:
        1. Explicit uncertainty field (most precise)
        2. Derived from confidence: σ² = (1 - confidence)² * default_variance
        3. Default uncertainty from config

        Args:
            score: Agent score container

        Returns:
            Uncertainty σ² (variance)
        """
        if score.uncertainty is not None and score.uncertainty > 0:
            return score.uncertainty

        # Derive from confidence: σ² proportional to (1 - confidence)
        # High confidence → low uncertainty; low confidence → high uncertainty
        derived = self.cfg.default_uncertainty * ((1.0 - score.confidence) + 0.1) ** 2
        return max(derived, 1e-6)

    # ── WEIGHT COMPUTATION ────────────────────────────────────────────────────

    def _compute_effective_weights(
        self,
        scores: List[AgentScore],
        uncertainties: List[float],
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Compute effective fusion weights combining:
        1. Agent prior weights (domain expertise)
        2. Inverse-variance weights (confidence-aware)

        Final weight = prior_weight * (1 / σ²)
        Normalized to sum to 1.

        Args:
            scores: List of agent scores
            uncertainties: Resolved uncertainties for each agent

        Returns:
            (normalized_weight_array, agent_contribution_dict) tuple
        """
        weights = np.zeros(len(scores))

        for i, (score, sigma_sq) in enumerate(zip(scores, uncertainties)):
            prior_weight = self.cfg.agent_weights.get(score.agent_id, 0.1)
            inv_var_weight = 1.0 / sigma_sq
            weights[i] = prior_weight * inv_var_weight

        # Normalize
        total = weights.sum()
        if total < 1e-10:
            weights = np.ones(len(scores)) / len(scores)
        else:
            weights = weights / total

        agent_contributions = {
            score.agent_id: round(float(weights[i]), 4)
            for i, score in enumerate(scores)
        }

        return weights, agent_contributions

    # ── FUSION METHODS ────────────────────────────────────────────────────────

    def _fuse_confidence_aware(
        self,
        risk_scores: np.ndarray,
        uncertainties: List[float],
        weights: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Confidence-aware inverse-variance weighted fusion.

        T_fused = Σ(s_i / σ_i²) / Σ(1 / σ_i²)

        Mathematically optimal linear combination when:
        - Individual estimates are unbiased
        - Uncertainties are correctly specified

        Also computes fused variance:
        σ²_fused = 1 / Σ(1 / σ_i²)

        Args:
            risk_scores: Array of agent risk scores
            uncertainties: List of agent variances
            weights: Pre-computed effective weights (for contribution logging)

        Returns:
            (fused_risk_score, fused_variance) tuple
        """
        inv_vars = np.array([1.0 / max(s, 1e-10) for s in uncertainties])
        fused_score = float(np.dot(inv_vars, risk_scores) / np.sum(inv_vars))
        fused_variance = float(1.0 / np.sum(inv_vars))
        return np.clip(fused_score, 0.0, 1.0), fused_variance

    def _fuse_weighted_average(
        self,
        risk_scores: np.ndarray,
        weights: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Standard weighted average fusion.

        T_fused = Σ(w_i * s_i)

        Args:
            risk_scores: Array of agent risk scores
            weights: Normalized weight array

        Returns:
            (fused_risk_score, approximate_variance) tuple
        """
        fused_score = float(np.dot(weights, risk_scores))
        # Approximate variance as weighted variance of scores
        fused_variance = float(np.dot(weights, (risk_scores - fused_score) ** 2))
        return np.clip(fused_score, 0.0, 1.0), fused_variance

    def _fuse_min_pool(
        self,
        risk_scores: np.ndarray,
        weights: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Conservative minimum-pooling fusion.

        Trust = min(trust_scores) = 1 - max(risk_scores)

        Conservative strategy: any single high-confidence threat signal
        can pull the final trust score down.

        Used as a safety net when top agents disagree strongly.

        Args:
            risk_scores: Array of agent risk scores

        Returns:
            (fused_risk_score, variance) tuple
        """
        fused_score = float(np.max(risk_scores))
        variance = float(np.var(risk_scores))
        return np.clip(fused_score, 0.0, 1.0), variance

    # ── RISK LEVEL + ACTION MAPPING ────────────────────────────────────────────

    def _map_risk_level(self, risk_score: float) -> RiskLevel:
        """Map continuous risk score to categorical RiskLevel."""
        if risk_score < 0.25:
            return RiskLevel.LOW
        elif risk_score < 0.50:
            return RiskLevel.MEDIUM
        elif risk_score < 0.75:
            return RiskLevel.HIGH
        else:
            return RiskLevel.CRITICAL

    def _map_recommended_action(self, risk_score: float) -> RecommendedAction:
        """
        Map risk score to recommended security action.

        Uses ordered thresholds from config. Hysteresis (if previous action
        is known) would prevent rapid oscillation — handled by backend.

        Escalation ladder:
        ALLOW → STEP_UP_AUTH → CHALLENGE → BLOCK → ESCALATE_SOC
        """
        thresholds = sorted(self.cfg.action_thresholds.items(), key=lambda x: x[1])
        for action_name, threshold in thresholds:
            if risk_score <= threshold:
                return RecommendedAction(action_name)
        return RecommendedAction.ESCALATE_SOC

    # ── CONFIDENCE INTERVAL ────────────────────────────────────────────────────

    def _compute_confidence_interval(
        self,
        trust_score: float,
        uncertainty: float,
        z: float = 1.96,  # 95% CI
    ) -> Tuple[float, float]:
        """
        Compute confidence interval on trust estimate.

        [T - z*σ, T + z*σ] where σ = sqrt(uncertainty)

        Args:
            trust_score: Point estimate of trust
            uncertainty: Variance of trust estimate
            z: Z-score for desired CI (1.96 = 95%)

        Returns:
            (lower_bound, upper_bound) clipped to [0, 1]
        """
        sigma = float(np.sqrt(max(uncertainty, 0.0)))
        lower = float(np.clip(trust_score - z * sigma, 0.0, 1.0))
        upper = float(np.clip(trust_score + z * sigma, 0.0, 1.0))
        return lower, upper

    # ── MAIN FUSION ────────────────────────────────────────────────────────────

    def fuse(self, request: TrustFusionRequest) -> TrustFusionResult:
        """
        Full trust fusion pipeline.

        Steps:
        1. Validate and organize agent scores
        2. Resolve per-agent uncertainties
        3. Compute effective adaptive weights
        4. Execute fusion (confidence_aware / weighted / min_pool)
        5. Apply Bayesian posterior update
        6. Apply temporal trust decay
        7. Compute confidence intervals
        8. Map to risk level and recommended action
        9. Assemble TrustFusionResult

        Args:
            request: TrustFusionRequest with all agent scores

        Returns:
            TrustFusionResult — authoritative trust intelligence output
        """
        t_start = time.perf_counter()

        if len(request.agent_scores) < self.cfg.min_agents_required:
            logger.warning(
                f"Only {len(request.agent_scores)} agents available "
                f"(minimum {self.cfg.min_agents_required}). "
                f"Proceeding with reduced confidence."
            )

        # ── Organize agents ────────────────────────────────────────────
        scores = request.agent_scores
        agents_used = [s.agent_id for s in scores]
        agents_missing = [a for a in self.KNOWN_AGENTS if a not in agents_used]

        if agents_missing:
            logger.debug(f"Missing agents (using defaults): {agents_missing}")

        # ── Resolve uncertainties ──────────────────────────────────────
        uncertainties = [self._resolve_uncertainty(s) for s in scores]
        risk_scores = np.array([s.risk_score for s in scores])

        # ── Compute effective weights ──────────────────────────────────
        weights, agent_contributions = self._compute_effective_weights(scores, uncertainties)

        # ── Execute fusion ─────────────────────────────────────────────
        method = self.cfg.fusion_method

        if method == "confidence_aware":
            fused_risk, fused_variance = self._fuse_confidence_aware(
                risk_scores, uncertainties, weights
            )
        elif method == "weighted_average":
            fused_risk, fused_variance = self._fuse_weighted_average(risk_scores, weights)
        elif method == "min_pool":
            fused_risk, fused_variance = self._fuse_min_pool(risk_scores, weights)
        else:
            logger.warning(f"Unknown fusion method '{method}', defaulting to confidence_aware")
            fused_risk, fused_variance = self._fuse_confidence_aware(
                risk_scores, uncertainties, weights
            )

        # Detect strong agent disagreement — apply conservative fallback
        agent_std = float(np.std(risk_scores))
        if agent_std > 0.35 and len(scores) >= 3:
            # High disagreement → blend with min-pool for safety
            min_pool_risk, _ = self._fuse_min_pool(risk_scores, weights)
            fused_risk = 0.6 * fused_risk + 0.4 * min_pool_risk
            logger.warning(
                f"High agent disagreement (σ={agent_std:.3f}) — "
                f"blending with min-pool: {fused_risk:.4f}"
            )

        # ── Bayesian posterior update ──────────────────────────────────
        bayes_trust, bayes_variance = self.bayes_updater.compute_posterior(
            risk_scores=list(risk_scores),
            previous_trust=request.previous_trust_score,
        )

        # Blend fused risk with Bayesian estimate (30% Bayesian weight)
        bayes_risk = 1.0 - bayes_trust
        fused_risk = 0.70 * fused_risk + 0.30 * bayes_risk
        fused_variance = 0.70 * fused_variance + 0.30 * bayes_variance

        # ── Temporal decay ─────────────────────────────────────────────
        raw_trust = 1.0 - fused_risk
        decayed_trust, decay_factor = self.decay_engine.apply_decay(
            trust_score=raw_trust,
            session_start_timestamp=request.session_start_timestamp,
        )
        final_trust = decayed_trust
        final_risk = 1.0 - final_trust

        # ── Confidence interval ────────────────────────────────────────
        ci_lower, ci_upper = self._compute_confidence_interval(
            trust_score=final_trust,
            uncertainty=fused_variance,
        )

        # ── Risk level + action ────────────────────────────────────────
        risk_level = self._map_risk_level(final_risk)
        recommended_action = self._map_recommended_action(final_risk)

        # ── Latency ───────────────────────────────────────────────────
        fusion_latency_ms = (time.perf_counter() - t_start) * 1000
        total_inference_ms = sum(s.inference_latency_ms for s in scores) + fusion_latency_ms

        logger.info(
            f"[{request.session_id}] Trust fusion complete: "
            f"trust={final_trust:.4f} risk={final_risk:.4f} "
            f"level={risk_level} action={recommended_action} "
            f"method={method} agents={agents_used} "
            f"latency={fusion_latency_ms:.2f}ms"
        )

        return TrustFusionResult(
            session_id=request.session_id,
            user_id=request.user_id,
            final_trust_score=round(final_trust, 4),
            final_risk_score=round(final_risk, 4),
            risk_level=risk_level,
            recommended_action=recommended_action,
            fusion_uncertainty=round(fused_variance, 6),
            confidence_interval_lower=round(ci_lower, 4),
            confidence_interval_upper=round(ci_upper, 4),
            agent_contributions=agent_contributions,
            agent_risk_scores={s.agent_id: round(s.risk_score, 4) for s in scores},
            temporal_decay_factor=round(decay_factor, 4),
            bayesian_trust_estimate=round(bayes_trust, 4),
            fusion_method=method,
            agents_used=agents_used,
            agents_missing=agents_missing,
            total_inference_latency_ms=round(total_inference_ms, 2),
            fusion_latency_ms=round(fusion_latency_ms, 2),
        )


# ─────────────────────────────────────────────────────────────────────────────
# MODULE-LEVEL SINGLETON
# ─────────────────────────────────────────────────────────────────────────────

_default_fusion_engine: Optional[TrustFusionEngine] = None


def get_fusion_engine(config: Optional[TrustFusionConfig] = None) -> TrustFusionEngine:
    """
    Get or create the default trust fusion engine singleton.

    Args:
        config: Optional config override (only applied if engine not yet created)

    Returns:
        TrustFusionEngine singleton
    """
    global _default_fusion_engine
    if _default_fusion_engine is None:
        _default_fusion_engine = TrustFusionEngine(config=config)
        logger.info("TrustFusionEngine initialized (singleton)")
    return _default_fusion_engine


# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI ROUTER
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import APIRouter, HTTPException, status

router = APIRouter(prefix="/ml/orchestrator", tags=["Orchestrator — Trust Fusion"])


@router.post(
    "/fuse",
    response_model=TrustFusionResult,
    summary="Fuse multi-agent scores into final trust score",
)
async def fuse_trust(request: TrustFusionRequest) -> TrustFusionResult:
    """
    Multi-agent trust fusion endpoint.

    Accepts agent scores from all available agents and computes
    the final trust score using confidence-aware weighted ensemble
    with Bayesian updating and temporal decay.

    This is the primary intelligence output endpoint of the ML engine.
    """
    try:
        engine = get_fusion_engine()
        return engine.fuse(request)
    except Exception as e:
        logger.error(f"Trust fusion error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Fusion failed: {str(e)}",
        )


@router.get("/health", summary="Trust fusion engine health check")
async def fusion_health() -> Dict:
    """Returns fusion engine status and configuration summary."""
    engine = get_fusion_engine()
    return {
        "component": "trust_fusion",
        "status": "ready",
        "fusion_method": engine.cfg.fusion_method,
        "agent_weights": engine.cfg.agent_weights,
        "decay_lambda": engine.cfg.decay_lambda,
        "bayes_prior": engine.bayes_updater.alpha_0 / (engine.bayes_updater.alpha_0 + engine.bayes_updater.beta_0),
        "known_agents": TrustFusionEngine.KNOWN_AGENTS,
    }


@router.post(
    "/configure",
    summary="Update trust fusion configuration at runtime",
)
async def configure_fusion(config: Dict) -> Dict:
    """
    Runtime configuration update for fusion parameters.

    Allows SOC operators to tune agent weights, decay rates,
    and risk thresholds without redeployment.

    Note: Applies to the next fusion call; not retroactive.
    """
    try:
        engine = get_fusion_engine()
        if "agent_weights" in config:
            engine.cfg.agent_weights.update(config["agent_weights"])
            logger.info(f"Updated agent weights: {engine.cfg.agent_weights}")
        if "decay_lambda" in config:
            engine.cfg.decay_lambda = float(config["decay_lambda"])
            engine.decay_engine.decay_lambda = engine.cfg.decay_lambda
            logger.info(f"Updated decay lambda: {engine.cfg.decay_lambda}")
        if "fusion_method" in config:
            engine.cfg.fusion_method = str(config["fusion_method"])
            logger.info(f"Updated fusion method: {engine.cfg.fusion_method}")
        return {"status": "updated", "current_config": {
            "agent_weights": engine.cfg.agent_weights,
            "fusion_method": engine.cfg.fusion_method,
            "decay_lambda": engine.cfg.decay_lambda,
        }}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Configuration update failed: {str(e)}",
        )
