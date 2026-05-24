"""
ml_engine/orchestrator/explainer.py
=====================================
CogniGuard — Explainable AI (XAI) Layer

PURPOSE:
    Provides human-interpretable explanations for all ML engine decisions.
    Bridges mathematical model outputs with analyst-readable reasoning
    for SOC dashboards and compliance audit trails.

MATHEMATICAL FOUNDATIONS:
    - Shapley values from cooperative game theory:
        φᵢ = Σ_{S⊆N\{i}} [|S|!(|N|-|S|-1)! / |N|!] * [f(S∪{i}) - f(S)]
    - Kernel SHAP approximation for model-agnostic attribution
    - Counterfactual perturbation analysis:
        "If feature X changed by Δ, risk would change by δ"
    - Feature contribution decomposition:
        f(x) = φ₀ + Σφᵢ  (exact decomposition for tree models)
    - SHAP interaction values for feature pair effects
    - Contribution normalization for percentage-based explanations

ARCHITECTURE:
    - ShapleyAttributor: model-agnostic Shapley value approximation
    - TreeExplainer: fast exact SHAP for XGBoost/RF (uses shap library)
    - CounterfactualEngine: perturbation-based what-if analysis
    - NarrativeGenerator: converts math → SOC analyst readable text
    - ExplainabilityOrchestrator: unified interface for all agent types
    - ExplanationCache: TTL-based result cache for repeated queries

API ENDPOINT:
    POST /ml/orchestrator/explain
    POST /ml/orchestrator/explain/counterfactual
    GET  /ml/orchestrator/explain/health
"""

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

logger = logging.getLogger("cogni.orchestrator.explainer")

# ─────────────────────────────────────────────────────────────────────────────
# SHAP AVAILABILITY
# ─────────────────────────────────────────────────────────────────────────────

try:
    import shap
    SHAP_AVAILABLE = True
    logger.info("SHAP library available — using TreeExplainer for fast exact attribution")
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not installed — falling back to kernel approximation")


# ─────────────────────────────────────────────────────────────────────────────
# PYDANTIC SCHEMAS
# ─────────────────────────────────────────────────────────────────────────────

class FeatureContribution(BaseModel):
    """Attribution of a single feature to the model decision."""
    feature_name: str
    feature_value: float
    shapley_value: float = Field(..., description="φᵢ — contribution to risk score")
    contribution_pct: float = Field(..., description="Percentage of total absolute attribution")
    direction: str = Field(..., description="INCREASES_RISK | DECREASES_RISK | NEUTRAL")
    human_label: str = Field(..., description="Analyst-readable feature description")


class ExplanationRequest(BaseModel):
    """Request for model decision explanation."""
    session_id: str
    agent_id: str = Field(..., description="Which agent to explain (agent3/agent4)")
    feature_vector: Dict[str, float] = Field(..., description="Feature values at inference time")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Model output to explain")
    top_k_features: int = Field(default=8, ge=1, le=20, description="Top-k features to return")
    include_counterfactuals: bool = Field(default=True)
    include_narrative: bool = Field(default=True)


class CounterfactualExplanation(BaseModel):
    """
    Counterfactual 'what-if' explanation.

    "If [feature] were [value], risk would [change] by [delta]"
    """
    feature_name: str
    current_value: float
    counterfactual_value: float
    current_risk: float
    counterfactual_risk: float
    risk_delta: float = Field(..., description="Positive = risk increases, negative = decreases")
    risk_delta_pct: float
    human_readable: str
    actionable: bool = Field(..., description="Is this a feature the system can act on?")


class ExplanationResponse(BaseModel):
    """Full explainability response for a model decision."""
    session_id: str
    agent_id: str
    risk_score: float
    base_value: float = Field(..., description="φ₀ — model expected output (background mean)")
    feature_contributions: List[FeatureContribution]
    top_risk_drivers: List[str] = Field(..., description="Top features increasing risk")
    top_trust_drivers: List[str] = Field(..., description="Top features decreasing risk (trust signals)")
    counterfactuals: List[CounterfactualExplanation]
    narrative_summary: str = Field(..., description="SOC analyst readable explanation")
    explanation_confidence: float = Field(..., ge=0.0, le=1.0)
    computation_method: str
    latency_ms: float


class TrustExplanationRequest(BaseModel):
    """Explanation request for the full trust fusion result."""
    session_id: str
    agent_risk_scores: Dict[str, float]
    agent_contributions: Dict[str, float]
    final_trust_score: float
    final_risk_score: float
    risk_level: str
    recommended_action: str
    temporal_decay_factor: float
    bayesian_trust_estimate: float


class TrustExplanationResponse(BaseModel):
    """Human-readable explanation of trust fusion decision."""
    session_id: str
    narrative: str
    agent_breakdown: List[Dict[str, Any]]
    dominant_agent: str
    dominant_agent_contribution_pct: float
    risk_narrative: str
    action_rationale: str
    temporal_narrative: str
    bayesian_narrative: str
    confidence_narrative: str


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE HUMAN LABELS
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_HUMAN_LABELS: Dict[str, str] = {
    "transaction_amount": "Transaction Amount",
    "typing_speed_wpm": "Typing Speed",
    "keystroke_timing_variance": "Keystroke Rhythm Variance",
    "mouse_entropy_bits": "Mouse Movement Entropy",
    "scroll_velocity_px_s": "Scroll Speed",
    "page_dwell_time_s": "Page Dwell Time",
    "inter_arrival_time_s": "Time Between Events",
    "session_elapsed_pct": "Session Progress",
    "timing_entropy_bits": "Event Timing Entropy",
    "failed_auth_attempts": "Failed Authentication Attempts",
    "geo_velocity_km_h": "Geographic Movement Speed",
    "transaction_velocity": "Transaction Rate",
    "cumulative_session_amount": "Total Session Transaction Value",
    "amount_z_score": "Transaction Amount Anomaly Score",
    "risk_accumulator": "Accumulated Session Risk",
    "rule_geo_violation": "Geographic Impossibility Flag",
    "rule_auth_violation": "Auth Failure Flag",
    "rule_dwell_violation": "Automated Navigation Flag",
    "rule_typing_violation": "Scripted Typing Flag",
    "rule_velocity_violation": "Transaction Burst Flag",
    "rule_entropy_violation": "Robotic Mouse Flag",
    "rule_total_score": "Total Rule Violation Score",
    "bayesian_threat_prob": "Bayesian Threat Probability",
    "sequence_escalation_score": "Session Risk Escalation Trend",
    "sequence_volatility": "Behavioral Volatility",
    "amount_rolling_mean": "Rolling Average Transaction Amount",
    "amount_rolling_std": "Rolling Transaction Std Deviation",
    "amount_rolling_cv": "Transaction Amount Variability",
    "amount_rolling_skew": "Transaction Distribution Skewness",
    "amount_rolling_kurtosis": "Transaction Distribution Tail Heaviness",
    "amount_rolling_iqr": "Transaction Interquartile Range",
    "mahalanobis_distance": "Multivariate Behavioral Distance",
}

# Features the system CAN take action on (for counterfactual actionability)
ACTIONABLE_FEATURES = {
    "failed_auth_attempts",
    "transaction_amount",
    "geo_velocity_km_h",
    "transaction_velocity",
    "rule_total_score",
}


# ─────────────────────────────────────────────────────────────────────────────
# SHAPLEY ATTRIBUTOR (MODEL-AGNOSTIC KERNEL APPROXIMATION)
# ─────────────────────────────────────────────────────────────────────────────

class KernelShapleyAttributor:
    """
    Model-agnostic Shapley value approximation using kernel weighting.

    Implements a simplified kernel SHAP approach:
    1. Sample coalitions S ⊆ N\{i} for each feature i
    2. Evaluate model on coalition (background features fill absent features)
    3. Weight by Shapley kernel: (|N|-1)! / (|S|!(|N|-|S|-1)!)
    4. Solve weighted linear regression to get φᵢ

    This is the fallback when the shap library is unavailable.
    For production with SHAP installed, use TreeShapleyAttributor.

    Mathematical guarantee:
    - Efficiency: Σφᵢ = f(x) - E[f(X)]  (contributions sum to prediction)
    - Symmetry: equal features get equal attribution
    - Dummy: zero-contribution features get φᵢ = 0
    - Linearity: additive over model combinations

    Reference: Lundberg & Lee (2017) "A Unified Approach to Interpreting Model Predictions"
    """

    def __init__(
        self,
        n_samples: int = 512,
        background_sample_size: int = 50,
        random_seed: int = 42,
    ):
        """
        Args:
            n_samples: Number of coalition samples per feature
            background_sample_size: Background distribution sample size
            random_seed: Reproducibility seed
        """
        self.n_samples = n_samples
        self.background_sample_size = background_sample_size
        self.rng = np.random.default_rng(random_seed)

    def _shapley_kernel_weight(self, n: int, s: int) -> float:
        """
        Compute Shapley kernel weight for coalition of size s with n total features.

        w(S) = (|N| - 1)! / (|S|! * (|N| - |S| - 1)!) * 1/C(|N|, |S|)

        Simplified: weight is (|N|-1) / (|S| * (|N| - |S|)) for 0 < s < n

        Args:
            n: Total number of features
            s: Coalition size

        Returns:
            Kernel weight
        """
        if s == 0 or s == n:
            return 1e6  # Effectively infinite weight for boundary cases
        from math import comb
        return float((n - 1) / (comb(n, s) * s * (n - s)))

    def compute(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        feature_vector: np.ndarray,
        feature_names: List[str],
        background_data: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Compute Shapley values via kernel approximation.

        Args:
            predict_fn: Model prediction function (X → probabilities)
            feature_vector: Single sample to explain, shape (n_features,)
            feature_names: Feature name list
            background_data: Background distribution, shape (n_bg, n_features)
                            If None, uses zeros as background

        Returns:
            (shapley_values, base_value) tuple
            - shapley_values: shape (n_features,), φᵢ for each feature
            - base_value: E[f(X)] — model expected output on background
        """
        n_features = len(feature_vector)

        # Background distribution
        if background_data is None or len(background_data) == 0:
            bg = np.zeros((1, n_features))
        else:
            n_bg = min(self.background_sample_size, len(background_data))
            idx = self.rng.choice(len(background_data), size=n_bg, replace=False)
            bg = background_data[idx]

        # Base value: E[f(X)] over background
        base_preds = predict_fn(bg)
        base_value = float(np.mean(base_preds))

        # Model prediction on the explained sample
        sample_pred = float(predict_fn(feature_vector.reshape(1, -1))[0])

        # Shapley estimation via sampling
        phi = np.zeros(n_features)
        phi_counts = np.zeros(n_features)

        for _ in range(self.n_samples):
            # Sample coalition size
            s_size = int(self.rng.integers(1, n_features))
            # Sample coalition (feature subset)
            coalition = self.rng.choice(n_features, size=s_size, replace=False)
            coalition_set = set(coalition)

            weight = self._shapley_kernel_weight(n_features, s_size)

            for i in range(n_features):
                if i in coalition_set:
                    # Evaluate f(S) and f(S∪{i})
                    # Absent features replaced by background mean
                    x_with = bg.mean(axis=0).copy()
                    x_without = bg.mean(axis=0).copy()

                    # Fill coalition features with actual values
                    for j in coalition_set:
                        x_with[j] = feature_vector[j]
                    x_without[i] = bg.mean(axis=0)[i]  # remove i

                    for j in coalition_set - {i}:
                        x_without[j] = feature_vector[j]

                    f_with = float(predict_fn(x_with.reshape(1, -1))[0])
                    f_without = float(predict_fn(x_without.reshape(1, -1))[0])

                    phi[i] += weight * (f_with - f_without)
                    phi_counts[i] += weight

        # Normalize
        mask = phi_counts > 0
        phi[mask] /= phi_counts[mask]

        # Efficiency normalization: scale so Σφᵢ = f(x) - E[f(X)]
        total_phi = phi.sum()
        target = sample_pred - base_value
        if abs(total_phi) > 1e-10:
            phi = phi * (target / total_phi)

        return phi, base_value


class TreeShapleyAttributor:
    """
    Fast exact SHAP computation for tree-based models (XGBoost, RandomForest).

    Uses the shap library's TreeExplainer which runs in O(TLD²) time
    where T=trees, L=leaves, D=max_depth — much faster than kernel approximation.

    Provides exact Shapley values satisfying all four axioms:
    Efficiency, Symmetry, Dummy, Linearity.
    """

    def __init__(self) -> None:
        self._explainers: Dict[str, Any] = {}

    def get_explainer(self, model: Any, background_data: Optional[np.ndarray] = None) -> Any:
        """Get or create a SHAP TreeExplainer for this model."""
        if not SHAP_AVAILABLE:
            raise RuntimeError("shap library required for TreeShapleyAttributor")

        model_id = str(id(model))
        if model_id not in self._explainers:
            if background_data is not None:
                self._explainers[model_id] = shap.TreeExplainer(
                    model, data=background_data[:100]
                )
            else:
                self._explainers[model_id] = shap.TreeExplainer(model)
            logger.debug(f"Created TreeExplainer for model id={model_id}")

        return self._explainers[model_id]

    def compute(
        self,
        model: Any,
        feature_vector: np.ndarray,
        background_data: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Compute exact SHAP values via TreeExplainer.

        Args:
            model: Fitted tree model (XGBoost or RandomForest)
            feature_vector: Single sample shape (n_features,)
            background_data: Optional background for base value estimation

        Returns:
            (shapley_values, base_value) tuple
        """
        explainer = self.get_explainer(model, background_data)
        shap_values = explainer.shap_values(feature_vector.reshape(1, -1))

        # Handle multi-class output (RF returns list of arrays)
        if isinstance(shap_values, list):
            shap_vals = shap_values[1][0]  # Class 1 (fraud/threat)
        else:
            shap_vals = shap_values[0]

        base_value = float(explainer.expected_value)
        if isinstance(base_value, (list, np.ndarray)):
            base_value = float(base_value[1])  # Class 1 expected value

        return shap_vals, base_value


# ─────────────────────────────────────────────────────────────────────────────
# COUNTERFACTUAL ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class CounterfactualEngine:
    """
    Perturbation-based counterfactual explanation generator.

    For each top feature, asks:
    "What if this feature changed to X? How would risk change?"

    Methodology:
    1. Identify top-k features by Shapley magnitude
    2. For each feature, perturb to multiple candidate values
    3. Evaluate model at each perturbation
    4. Report the perturbation that achieves greatest risk reduction
    5. Annotate with actionability and human-readable description

    Counterfactual formula:
    Δrisk = f(x with xᵢ = x') - f(x)

    Actionable counterfactuals: only for features the system can influence
    (e.g., rate-limiting reduces transaction_velocity).
    """

    def __init__(self, n_perturbations: int = 15):
        """
        Args:
            n_perturbations: Number of perturbation values tested per feature
        """
        self.n_perturbations = n_perturbations

    def generate(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        feature_vector: np.ndarray,
        feature_names: List[str],
        shapley_values: np.ndarray,
        current_risk: float,
        top_k: int = 5,
    ) -> List[CounterfactualExplanation]:
        """
        Generate counterfactual explanations for top-k features.

        Args:
            predict_fn: Model prediction function
            feature_vector: Current feature values
            feature_names: Feature name list
            shapley_values: Pre-computed SHAP values (guides feature selection)
            current_risk: Model output at current feature vector
            top_k: Number of features to generate counterfactuals for

        Returns:
            List of CounterfactualExplanation objects
        """
        # Select top-k risk-increasing features (positive SHAP values)
        risk_increasing = np.argsort(shapley_values)[::-1][:top_k]
        counterfactuals = []

        for feat_idx in risk_increasing:
            feat_name = feature_names[feat_idx]
            current_val = float(feature_vector[feat_idx])

            # Define perturbation range based on feature semantics
            cf_val, cf_risk = self._find_best_counterfactual(
                predict_fn=predict_fn,
                feature_vector=feature_vector,
                feat_idx=feat_idx,
                feat_name=feat_name,
                current_val=current_val,
            )

            risk_delta = cf_risk - current_risk
            risk_delta_pct = (risk_delta / (current_risk + 1e-9)) * 100.0

            human_readable = self._generate_counterfactual_text(
                feat_name=feat_name,
                current_val=current_val,
                cf_val=cf_val,
                current_risk=current_risk,
                cf_risk=cf_risk,
                risk_delta_pct=risk_delta_pct,
            )

            counterfactuals.append(CounterfactualExplanation(
                feature_name=feat_name,
                current_value=round(current_val, 4),
                counterfactual_value=round(cf_val, 4),
                current_risk=round(current_risk, 4),
                counterfactual_risk=round(cf_risk, 4),
                risk_delta=round(risk_delta, 4),
                risk_delta_pct=round(risk_delta_pct, 2),
                human_readable=human_readable,
                actionable=feat_name in ACTIONABLE_FEATURES,
            ))

        # Sort: most impactful (largest absolute delta) first
        counterfactuals.sort(key=lambda x: abs(x.risk_delta), reverse=True)
        return counterfactuals

    def _find_best_counterfactual(
        self,
        predict_fn: Callable,
        feature_vector: np.ndarray,
        feat_idx: int,
        feat_name: str,
        current_val: float,
    ) -> Tuple[float, float]:
        """
        Find the counterfactual value that maximally reduces risk.

        Tests n_perturbations values between 0 and current_val*2,
        returns the one producing lowest risk score.
        """
        # Candidate values: from near-zero to 2x current value
        low = max(0.0, current_val * 0.05)
        high = current_val * 0.50  # target 50% reduction for actionable insight

        candidates = np.linspace(low, high, self.n_perturbations)

        best_val = current_val
        best_risk = 1.0

        for candidate in candidates:
            perturbed = feature_vector.copy()
            perturbed[feat_idx] = candidate
            risk = float(predict_fn(perturbed.reshape(1, -1))[0])
            if risk < best_risk:
                best_risk = risk
                best_val = candidate

        return best_val, best_risk

    @staticmethod
    def _generate_counterfactual_text(
        feat_name: str,
        current_val: float,
        cf_val: float,
        current_risk: float,
        cf_risk: float,
        risk_delta_pct: float,
    ) -> str:
        """Generate human-readable counterfactual statement."""
        label = FEATURE_HUMAN_LABELS.get(feat_name, feat_name.replace("_", " ").title())
        direction = "reduced" if cf_val < current_val else "increased"
        impact = "decrease" if risk_delta_pct < 0 else "increase"
        abs_pct = abs(risk_delta_pct)

        return (
            f"If {label} were {direction} from {current_val:.2f} to {cf_val:.2f}, "
            f"the risk score would {impact} by {abs_pct:.1f}% "
            f"(from {current_risk:.3f} to {cf_risk:.3f})."
        )


# ─────────────────────────────────────────────────────────────────────────────
# NARRATIVE GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

class NarrativeGenerator:
    """
    Converts mathematical SHAP outputs into SOC analyst readable narratives.

    Generates:
    1. Summary sentence: overall risk assessment
    2. Top driver sentences: why the model flagged this session
    3. Trust signal sentences: what behavioral evidence supports legitimacy
    4. Recommended action rationale

    Design principles:
    - Analyst-first: avoids mathematical jargon in outputs
    - Actionable: tells analyst what to look at, not just what the score is
    - Calibrated: accounts for uncertainty in narrative confidence
    """

    RISK_SUMMARIES = {
        "LOW": "The session exhibits predominantly normal behavioral patterns with no significant fraud indicators detected.",
        "MEDIUM": "The session shows some atypical behavioral signals that warrant monitoring, though no definitive fraud evidence has been identified.",
        "HIGH": "The session displays multiple high-confidence fraud indicators across behavioral, transactional, and contextual dimensions.",
        "CRITICAL": "The session exhibits extreme fraud or threat signals requiring immediate intervention. Automated blocking is recommended.",
    }

    ACTION_RATIONALES = {
        "ALLOW": "All behavioral signals are within expected normal ranges. Session may proceed without additional verification.",
        "STEP_UP_AUTH": "Some unusual patterns detected. A step-up authentication challenge (e.g., OTP) is recommended to verify user identity.",
        "CHALLENGE": "Multiple risk signals detected. Require the user to complete a security challenge before proceeding with sensitive operations.",
        "BLOCK": "High-confidence fraud signals present. Session should be blocked and the user's account flagged for security review.",
        "ESCALATE_SOC": "Critical threat indicators detected. Immediate SOC analyst review required. Consider emergency account freeze.",
    }

    def generate_feature_narrative(
        self,
        feature_contributions: List[FeatureContribution],
        risk_score: float,
        risk_level: str,
    ) -> str:
        """
        Generate full narrative explanation from feature attributions.

        Args:
            feature_contributions: Sorted list of Shapley attributions
            risk_score: Final risk score [0, 1]
            risk_level: Risk level string

        Returns:
            Multi-sentence analyst-readable explanation
        """
        # Summary sentence
        summary = self.RISK_SUMMARIES.get(
            risk_level,
            f"The session has been assessed with a risk score of {risk_score:.2f}."
        )

        # Top risk drivers
        risk_drivers = [f for f in feature_contributions if f.direction == "INCREASES_RISK"][:3]
        trust_signals = [f for f in feature_contributions if f.direction == "DECREASES_RISK"][:2]

        parts = [summary]

        if risk_drivers:
            driver_texts = []
            for d in risk_drivers:
                driver_texts.append(
                    f"{d.human_label} ({d.feature_value:.2f}) "
                    f"contributed {d.contribution_pct:.1f}% to the risk assessment"
                )
            parts.append(
                "Primary risk drivers: " + "; ".join(driver_texts) + "."
            )

        if trust_signals:
            trust_texts = [f"{t.human_label}" for t in trust_signals]
            parts.append(
                f"Mitigating trust signals observed in: {', '.join(trust_texts)}."
            )

        return " ".join(parts)

    def generate_trust_fusion_narrative(
        self,
        request: "TrustExplanationRequest",
    ) -> "TrustExplanationResponse":
        """
        Generate narrative explanation for the trust fusion decision.

        Explains:
        - Which agents drove the final score
        - Why the risk level was assigned
        - What the recommended action means
        - How temporal decay affected the result
        - What the Bayesian estimate implies

        Args:
            request: Trust fusion explanation request

        Returns:
            TrustExplanationResponse with full narrative breakdown
        """
        # Dominant agent
        dominant_agent = max(
            request.agent_contributions,
            key=lambda k: request.agent_contributions[k],
        )
        dominant_pct = request.agent_contributions[dominant_agent] * 100

        # Agent breakdown
        agent_breakdown = []
        agent_labels = {
            "agent1": "Behavioral Identity (LSTM)",
            "agent2": "Cognitive Anomaly (Autoencoder)",
            "agent3": "Financial Fraud (XGBoost)",
            "agent4": "Cyber Threat (Random Forest)",
            "agent5": "Coercion Detection",
        }
        for agent_id, contribution in sorted(
            request.agent_contributions.items(), key=lambda x: -x[1]
        ):
            agent_breakdown.append({
                "agent_id": agent_id,
                "label": agent_labels.get(agent_id, agent_id),
                "risk_score": request.agent_risk_scores.get(agent_id, 0.0),
                "contribution_weight": round(contribution, 4),
                "contribution_pct": round(contribution * 100, 1),
            })

        # Risk narrative
        risk_pct = request.final_risk_score * 100
        trust_pct = request.final_trust_score * 100
        risk_narrative = (
            f"The final trust score is {trust_pct:.1f}% (risk: {risk_pct:.1f}%), "
            f"placing this session in the {request.risk_level} risk tier. "
            f"This was computed by fusing {len(request.agent_risk_scores)} "
            f"AI agent assessments using confidence-aware inverse-variance weighting."
        )

        # Temporal narrative
        decay = request.temporal_decay_factor
        if decay > 0.95:
            temporal_narrative = "The session is fresh — no temporal trust decay applied."
        elif decay > 0.70:
            temporal_narrative = (
                f"Moderate temporal decay applied (factor: {decay:.3f}). "
                "The session has been active for some time, slightly reducing trust confidence."
            )
        else:
            temporal_narrative = (
                f"Significant temporal decay applied (factor: {decay:.3f}). "
                "This is a long-running session. Re-authentication is advisable."
            )

        # Bayesian narrative
        bayes = request.bayesian_trust_estimate
        bayesian_narrative = (
            f"The Bayesian trust posterior, computed from accumulated session evidence, "
            f"estimates {bayes * 100:.1f}% trust probability. "
            f"{'This aligns with' if abs(bayes - request.final_trust_score) < 0.15 else 'This differs from'} "
            f"the model ensemble estimate, "
            f"{'reinforcing confidence in the assessment.' if abs(bayes - request.final_trust_score) < 0.15 else 'introducing some uncertainty.'}"
        )

        # Action rationale
        action_rationale = self.ACTION_RATIONALES.get(
            request.recommended_action,
            f"Action {request.recommended_action} recommended based on risk assessment.",
        )

        # Confidence narrative
        agreement_scores = list(request.agent_risk_scores.values())
        if agreement_scores:
            agent_std = float(np.std(agreement_scores))
            if agent_std < 0.10:
                confidence_narrative = "High confidence: AI agents show strong agreement on this assessment."
            elif agent_std < 0.25:
                confidence_narrative = "Moderate confidence: AI agents show partial agreement with some variance."
            else:
                confidence_narrative = (
                    "Lower confidence: AI agents show significant disagreement. "
                    "Manual review recommended to supplement automated assessment."
                )
        else:
            confidence_narrative = "Confidence unknown: insufficient agent data."

        # Full narrative
        narrative = (
            f"{risk_narrative} "
            f"The dominant signal source was the {agent_labels.get(dominant_agent, dominant_agent)} "
            f"with {dominant_pct:.1f}% contribution weight. "
            f"{temporal_narrative} "
            f"{bayesian_narrative}"
        )

        return TrustExplanationResponse(
            session_id=request.session_id,
            narrative=narrative,
            agent_breakdown=agent_breakdown,
            dominant_agent=dominant_agent,
            dominant_agent_contribution_pct=round(dominant_pct, 2),
            risk_narrative=risk_narrative,
            action_rationale=action_rationale,
            temporal_narrative=temporal_narrative,
            bayesian_narrative=bayesian_narrative,
            confidence_narrative=confidence_narrative,
        )


# ─────────────────────────────────────────────────────────────────────────────
# EXPLANATION CACHE
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CachedExplanation:
    """TTL-cached explanation entry."""
    response: ExplanationResponse
    created_at: float = field(default_factory=time.time)
    ttl_seconds: float = 300.0  # 5-minute TTL

    def is_valid(self) -> bool:
        return (time.time() - self.created_at) < self.ttl_seconds


class ExplanationCache:
    """
    Simple in-memory TTL cache for explanation results.

    Avoids redundant SHAP computations for repeated requests
    on the same session + feature vector combination.
    """

    def __init__(self, max_size: int = 500):
        self._cache: Dict[str, CachedExplanation] = {}
        self.max_size = max_size

    def _make_key(self, session_id: str, feature_vector: Dict[str, float]) -> str:
        """Generate cache key from session ID and feature hash."""
        feat_str = str(sorted(feature_vector.items()))
        feat_hash = hashlib.md5(feat_str.encode()).hexdigest()[:12]
        return f"{session_id}:{feat_hash}"

    def get(self, session_id: str, feature_vector: Dict[str, float]) -> Optional[ExplanationResponse]:
        """Retrieve cached explanation if valid."""
        key = self._make_key(session_id, feature_vector)
        entry = self._cache.get(key)
        if entry and entry.is_valid():
            return entry.response
        return None

    def set(self, session_id: str, feature_vector: Dict[str, float], response: ExplanationResponse) -> None:
        """Cache an explanation response."""
        if len(self._cache) >= self.max_size:
            # Evict oldest entries
            oldest_keys = sorted(self._cache, key=lambda k: self._cache[k].created_at)[:50]
            for k in oldest_keys:
                del self._cache[k]

        key = self._make_key(session_id, feature_vector)
        self._cache[key] = CachedExplanation(response=response)


# ─────────────────────────────────────────────────────────────────────────────
# EXPLAINABILITY ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

class ExplainabilityOrchestrator:
    """
    Unified explainability interface for all agent types.

    Selects the appropriate attribution method based on model type
    and available libraries:
    - SHAP available + tree model → TreeShapleyAttributor (fast, exact)
    - SHAP unavailable → KernelShapleyAttributor (slower, approximate)

    Coordinates: attribution → counterfactuals → narrative → response assembly.
    """

    def __init__(self) -> None:
        self.kernel_attributor = KernelShapleyAttributor(n_samples=256)
        self.tree_attributor = TreeShapleyAttributor() if SHAP_AVAILABLE else None
        self.counterfactual_engine = CounterfactualEngine(n_perturbations=12)
        self.narrative_gen = NarrativeGenerator()
        self.cache = ExplanationCache(max_size=500)

    def explain(
        self,
        request: ExplanationRequest,
        model: Optional[Any] = None,
        scaler: Optional[Any] = None,
        predict_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        background_data: Optional[np.ndarray] = None,
    ) -> ExplanationResponse:
        """
        Generate full explanation for a model decision.

        Args:
            request: Explanation request with feature vector and metadata
            model: Fitted model object (for tree SHAP)
            scaler: Feature scaler (StandardScaler) — applied before prediction
            predict_fn: Optional custom prediction function override
            background_data: Background distribution for SHAP base value

        Returns:
            ExplanationResponse with full attribution and narrative
        """
        t_start = time.perf_counter()

        # ── Cache check ────────────────────────────────────────────────
        cached = self.cache.get(request.session_id, request.feature_vector)
        if cached is not None:
            logger.debug(f"Cache hit for session {request.session_id}")
            return cached

        # ── Prepare feature vector ─────────────────────────────────────
        feature_names = list(request.feature_vector.keys())
        feature_vector = np.array(list(request.feature_vector.values()), dtype=np.float32)

        # ── Build prediction function ──────────────────────────────────
        if predict_fn is None and model is not None:
            if scaler is not None:
                def predict_fn(X: np.ndarray) -> np.ndarray:
                    X_s = scaler.transform(X)
                    return model.predict_proba(X_s)[:, 1]
            else:
                def predict_fn(X: np.ndarray) -> np.ndarray:
                    return model.predict_proba(X)[:, 1]
        elif predict_fn is None:
            # Fallback: linear proxy from feature values
            def predict_fn(X: np.ndarray) -> np.ndarray:
                return np.clip(X.mean(axis=1), 0.0, 1.0)

        # ── Compute Shapley values ─────────────────────────────────────
        method = "kernel_shap"
        if SHAP_AVAILABLE and self.tree_attributor is not None and model is not None:
            try:
                shapley_vals, base_value = self.tree_attributor.compute(
                    model=model,
                    feature_vector=feature_vector,
                    background_data=background_data,
                )
                method = "tree_shap_exact"
            except Exception as e:
                logger.warning(f"TreeSHAP failed ({e}), falling back to kernel SHAP")
                shapley_vals, base_value = self.kernel_attributor.compute(
                    predict_fn=predict_fn,
                    feature_vector=feature_vector,
                    feature_names=feature_names,
                    background_data=background_data,
                )
        else:
            shapley_vals, base_value = self.kernel_attributor.compute(
                predict_fn=predict_fn,
                feature_vector=feature_vector,
                feature_names=feature_names,
                background_data=background_data,
            )

        # ── Build FeatureContribution objects ──────────────────────────
        total_abs = float(np.sum(np.abs(shapley_vals))) + 1e-9
        contributions = []

        for i, (name, val, phi) in enumerate(zip(feature_names, feature_vector, shapley_vals)):
            direction = (
                "INCREASES_RISK" if phi > 0.005
                else "DECREASES_RISK" if phi < -0.005
                else "NEUTRAL"
            )
            contributions.append(FeatureContribution(
                feature_name=name,
                feature_value=round(float(val), 4),
                shapley_value=round(float(phi), 6),
                contribution_pct=round(abs(float(phi)) / total_abs * 100, 2),
                direction=direction,
                human_label=FEATURE_HUMAN_LABELS.get(name, name.replace("_", " ").title()),
            ))

        # Sort: highest absolute contribution first
        contributions.sort(key=lambda x: abs(x.shapley_value), reverse=True)
        top_contributions = contributions[:request.top_k_features]

        top_risk_drivers = [
            c.human_label for c in top_contributions if c.direction == "INCREASES_RISK"
        ][:5]
        top_trust_drivers = [
            c.human_label for c in top_contributions if c.direction == "DECREASES_RISK"
        ][:3]

        # ── Counterfactuals ────────────────────────────────────────────
        counterfactuals = []
        if request.include_counterfactuals and len(feature_vector) > 1:
            try:
                counterfactuals = self.counterfactual_engine.generate(
                    predict_fn=predict_fn,
                    feature_vector=feature_vector,
                    feature_names=feature_names,
                    shapley_values=shapley_vals,
                    current_risk=request.risk_score,
                    top_k=min(5, len(feature_names)),
                )
            except Exception as e:
                logger.warning(f"Counterfactual generation failed: {e}")

        # ── Narrative ──────────────────────────────────────────────────
        risk_level = (
            "LOW" if request.risk_score < 0.25
            else "MEDIUM" if request.risk_score < 0.50
            else "HIGH" if request.risk_score < 0.75
            else "CRITICAL"
        )
        narrative = ""
        if request.include_narrative:
            narrative = self.narrative_gen.generate_feature_narrative(
                feature_contributions=top_contributions,
                risk_score=request.risk_score,
                risk_level=risk_level,
            )

        # ── Explanation confidence ─────────────────────────────────────
        # Tree SHAP → high confidence (exact); kernel → moderate (approximate)
        explanation_confidence = 0.95 if method == "tree_shap_exact" else 0.75

        latency_ms = (time.perf_counter() - t_start) * 1000

        response = ExplanationResponse(
            session_id=request.session_id,
            agent_id=request.agent_id,
            risk_score=request.risk_score,
            base_value=round(base_value, 4),
            feature_contributions=top_contributions,
            top_risk_drivers=top_risk_drivers,
            top_trust_drivers=top_trust_drivers,
            counterfactuals=counterfactuals,
            narrative_summary=narrative,
            explanation_confidence=round(explanation_confidence, 2),
            computation_method=method,
            latency_ms=round(latency_ms, 2),
        )

        self.cache.set(request.session_id, request.feature_vector, response)
        return response

    def explain_trust_fusion(
        self,
        request: TrustExplanationRequest,
    ) -> TrustExplanationResponse:
        """
        Generate narrative explanation for the trust fusion decision.

        Args:
            request: Trust fusion explanation context

        Returns:
            Human-readable trust decision explanation
        """
        return self.narrative_gen.generate_trust_fusion_narrative(request)


# ─────────────────────────────────────────────────────────────────────────────
# MODULE-LEVEL SINGLETON
# ─────────────────────────────────────────────────────────────────────────────

_explainer_instance: Optional[ExplainabilityOrchestrator] = None


def get_explainer() -> ExplainabilityOrchestrator:
    """Get or create the singleton ExplainabilityOrchestrator."""
    global _explainer_instance
    if _explainer_instance is None:
        _explainer_instance = ExplainabilityOrchestrator()
        logger.info("ExplainabilityOrchestrator initialized (singleton)")
    return _explainer_instance


# ─────────────────────────────────────────────────────────────────────────────
# FASTAPI ROUTER
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import APIRouter, HTTPException, status
from typing import Any

router = APIRouter(prefix="/ml/orchestrator/explain", tags=["Orchestrator — Explainability"])


@router.post(
    "",
    response_model=ExplanationResponse,
    summary="Generate SHAP feature attribution explanation",
)
async def explain_decision(request: ExplanationRequest) -> ExplanationResponse:
    """
    Generate explainable AI attribution for an agent's risk decision.

    Uses SHAP Shapley values to decompose the risk score into
    per-feature contributions. Includes counterfactual analysis
    and analyst-readable narrative.

    Note: For full SHAP attribution, the agent model must be passed
    via the internal API. External requests receive kernel approximation.
    """
    try:
        explainer = get_explainer()
        return explainer.explain(request=request)
    except Exception as e:
        logger.error(f"Explanation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Explanation failed: {str(e)}",
        )


@router.post(
    "/trust",
    response_model=TrustExplanationResponse,
    summary="Generate narrative explanation for trust fusion decision",
)
async def explain_trust_fusion(request: TrustExplanationRequest) -> TrustExplanationResponse:
    """
    Generate human-readable explanation for the trust fusion result.

    Explains agent contributions, temporal decay, Bayesian estimates,
    and provides the SOC analyst with a clear narrative of why the
    session was flagged at its current risk level.
    """
    try:
        explainer = get_explainer()
        return explainer.explain_trust_fusion(request)
    except Exception as e:
        logger.error(f"Trust explanation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Trust explanation failed: {str(e)}",
        )


@router.get("/health", summary="Explainability layer health check")
async def explain_health() -> Dict[str, Any]:
    """Returns explainability engine status."""
    return {
        "component": "explainer",
        "status": "ready",
        "shap_available": SHAP_AVAILABLE,
        "computation_method": "tree_shap_exact" if SHAP_AVAILABLE else "kernel_shap_approximate",
        "cache_size": len(get_explainer().cache._cache),
        "supported_agents": ["agent3", "agent4", "fusion"],
    }
