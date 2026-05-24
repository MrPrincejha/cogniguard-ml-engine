# CogniGuard ML Engine — Complete Technical Documentation

**Service:** `ml_engine/`
**Author scope:** Agent3, Agent4, Orchestrator (trust_fusion, explainer), Data pipeline, Config, Main
**Platform:** CogniGuard — Distributed Behavioral Fraud Detection & Adaptive Trust Intelligence

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Architecture Overview](#2-architecture-overview)
3. [File-by-File Documentation](#3-file-by-file-documentation)
   - 3.1 [data/generate_synthetic.py](#31-datageneratessyntheticpy)
   - 3.2 [agents/agent3_financial.py](#32-agentsagent3financialpy)
   - 3.3 [agents/agent4_threat.py](#33-agentsagent4threatpy)
   - 3.4 [orchestrator/trust_fusion.py](#34-orchestratortrust_fusionpy)
   - 3.5 [orchestrator/explainer.py](#35-orchestratorexplainerpy)
   - 3.6 [config.py](#36-configpy)
   - 3.7 [main.py](#37-mainpy)
4. [Mathematical Foundations](#4-mathematical-foundations)
5. [API Reference](#5-api-reference)
6. [Data Flow & Inference Pipeline](#6-data-flow--inference-pipeline)
7. [Startup Sequence](#7-startup-sequence)
8. [Configuration Reference](#8-configuration-reference)
9. [Dependencies](#9-dependencies)
10. [Development Guide](#10-development-guide)

---

## 1. System Overview

CogniGuard ML Engine is an independent ML inference microservice within the CogniGuard platform. It is responsible for:

- **Financial fraud detection** (Agent 3): Transaction-level risk scoring using XGBoost with mathematically engineered behavioral features
- **Cyber threat intelligence** (Agent 4): Session-level threat scoring using hybrid rules + Random Forest + Bayesian evidence accumulation
- **Multi-agent trust fusion** (Orchestrator): Confidence-aware ensemble fusion of all 5 agent scores into a single authoritative trust score
- **Explainable AI** (Explainer): SHAP Shapley value attribution and counterfactual analysis for every decision
- **Synthetic data generation** (Data pipeline): Stochastic, statistically rigorous training data generation

The service is entirely self-contained, runs as a FastAPI microservice on port 8001, and communicates with the backend via HTTP REST.

### What this service does NOT do:
- Authentication or session management (owned by backend)
- WebSocket broadcasting (owned by backend)
- Frontend rendering (owned by frontend)
- Mobile SDK telemetry (owned by flutter_sdk)

---

## 2. Architecture Overview

```
ml_engine/
├── main.py                        ← FastAPI entry point, startup orchestration
├── config.py                      ← Pydantic BaseSettings, all env vars
│
├── data/
│   └── generate_synthetic.py      ← Stochastic dataset generation pipeline
│
├── agents/
│   ├── agent3_financial.py        ← Financial fraud engine (XGBoost + Mahalanobis)
│   └── agent4_threat.py           ← Cyber threat engine (RF + Bayesian + Graph)
│
├── orchestrator/
│   ├── trust_fusion.py            ← Multi-agent trust fusion engine
│   └── explainer.py               ← SHAP XAI + counterfactuals + narratives
│
├── models/                        ← Serialized model artifacts (.pkl, .h5)
└── tests/                         ← Validation test suite
```

### Design Principles

| Principle | Implementation |
|-----------|---------------|
| Mathematically grounded | Z-scores, Mahalanobis distance, Shannon entropy, Bayesian updates throughout |
| Probabilistic, not binary | All outputs are probability estimates with uncertainty bounds |
| Explainable by design | Every decision has SHAP attribution + counterfactual + narrative |
| Modular and extensible | Each agent is independently loadable, trainable, and serveable |
| Production-grade | Singleton registries, typed schemas, structured logging, Docker-ready |
| Temporally aware | Trust decays, risk smooths exponentially, Markov transitions model behavior |

---

## 3. File-by-File Documentation

---

### 3.1 `data/generate_synthetic.py`

#### Purpose
Generates three synthetic behavioral datasets used to train agents 3 and 4:
- `synthetic_normal.csv` — normal user sessions
- `synthetic_fraud.csv` — financial fraud sessions
- `synthetic_coercion.csv` — coercion/account-takeover sessions

#### Key Classes

| Class | Responsibility |
|-------|---------------|
| `SyntheticDataConfig` | Dataclass holding all statistical parameters (means, stds, Poisson rates, Markov matrices) |
| `run_generation_pipeline()` | Orchestrates full generation, validation, and serialization |

#### Mathematical Techniques

**Poisson Process for event arrivals:**
```
Inter-arrival times: T ~ Exp(1/rate)
Fraud: rate = 3.5s (burst)   Normal: rate = 35s (paced)
```

**Markov State Transitions:**
```
States: [0=Normal, 1=Suspicious, 2=Fraud]
Fraud transition matrix biases rapidly toward state 2
Normal matrix is sticky at state 0
```

**Shannon Entropy for behavioral irregularity:**
```
H(T) = -Σ p(t) log₂ p(t)
Low entropy → scripted/robotic; High entropy → natural human
```

**Temporal Drift Injection:**
```
drift_t = value_t + drift_rate * t + ε_t
Fraud: amount escalates (+$80/step); Coercion: typing slows (-2 WPM/step)
```

**Exponential Risk Smoothing:**
```
R_t = α * R_{t-1} + (1-α) * x_t     α = 0.3
```

**Transaction Velocity:**
```
V_t = N_t / Δt   (events per second in rolling window)
```

#### Generated Features (per event row)

| Feature | Description |
|---------|-------------|
| `transaction_amount` | Amount in USD (Gaussian, profile-dependent) |
| `typing_speed_wpm` | WPM (Markov-state amplified for fraud) |
| `mouse_entropy_bits` | Shannon entropy of mouse movement |
| `inter_arrival_time_s` | Exponential inter-event time |
| `timing_entropy_bits` | Entropy of full session timing distribution |
| `transaction_velocity` | Rolling events/second |
| `amount_z_score` | Z-score vs session mean |
| `risk_accumulator` | Exponentially smoothed risk |
| `markov_state` | Latent Markov state (0/1/2) |
| `label` | Ground truth (0=normal, 1=fraud, 2=coercion) |

#### Validation
Every generated dataset is validated for:
- Zero NaN/Inf values
- Feature range plausibility
- Label integrity (single label per dataset)
- Statistical distribution checks

---

### 3.2 `agents/agent3_financial.py`

#### Purpose
Financial fraud intelligence engine for transaction-level risk scoring. Exposes `/ml/agent3/score`.

#### Key Classes

| Class | Responsibility |
|-------|---------------|
| `FinancialFeatureEngine` | Stateless mathematical feature computation |
| `MahalanobisDetector` | Multivariate behavioral outlier detection |
| `FinancialFraudEngine` | Full training + inference orchestration |
| `FinancialModelRegistry` | Thread-safe FastAPI singleton |

#### Mathematical Techniques

**Mahalanobis Distance (multivariate anomaly):**
```
D(x) = √((x-μ)ᵀ Σ⁻¹ (x-μ))

Advantages over Euclidean:
- Covariance-aware (handles correlated features)
- Scale-invariant
- Detects correlated behavioral anomalies
Threshold: 95th percentile of normal training distribution
```

**Z-Score Anomaly:**
```
z = (x - μ) / σ
Applied to: transaction amounts, typing speed, inter-arrival times
```

**Rolling Statistical Windows:**
```
window=5 events: mean, std, CV (σ/μ), skewness, kurtosis, IQR
High CV → erratic transaction behavior → fraud signal
```

**Transaction Velocity:**
```
V = N / Δt    (events/second, rolling window)
High velocity → burst activity → automated fraud
```

**Timing Entropy:**
```
H(T) = -Σ p(t) log₂ p(t)
Low entropy → robotic timing; High → human variation
```

**Exponential Risk Smoothing:**
```
R_t = 0.3 * R_{t-1} + 0.7 * current_signal
```

**Composite Risk Fusion:**
```
risk_score = 0.70 * fraud_probability + 0.30 * mahalanobis_normalized
```

#### Model: XGBoost Classifier

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| n_estimators | 300 | Sufficient complexity without overfitting |
| max_depth | 6 | Moderate depth for fraud detection |
| learning_rate | 0.05 | Conservative, prevents overfitting |
| scale_pos_weight | n_neg/n_pos | Handles class imbalance |
| reg_alpha | 0.1 | L1 regularization |
| reg_lambda | 1.0 | L2 regularization |

#### Training Pipeline
1. Load synthetic_normal.csv + synthetic_fraud.csv
2. Fit MahalanobisDetector on normal subset
3. 80/20 stratified train/val split
4. Fit StandardScaler on training features
5. Train XGBoost with class-weighted objective
6. Evaluate AUC-ROC, precision, recall, F1
7. Serialize: classifier + scaler + MahalanobisDetector → `agent3_xgb.pkl`

#### API

```
POST /ml/agent3/score
Body: SessionContext (session_id, user_id, current_event, session_history)
Returns: FinancialScoreResponse
  - fraud_probability     [0,1]
  - risk_score            [0,1]  (fused classifier + Mahalanobis)
  - risk_level            LOW | MEDIUM | HIGH | CRITICAL
  - mahalanobis_distance  float
  - amount_z_score        float
  - velocity_signal       float
  - entropy_signal        float
  - temporal_risk         float
  - feature_vector        Dict[str, float]
  - inference_latency_ms  float

POST /ml/agent3/train
GET  /ml/agent3/health
```

---

### 3.3 `agents/agent4_threat.py`

#### Purpose
Cyber threat intelligence engine for session-level threat detection. Hybrid approach combining deterministic rules with ML and probabilistic evidence accumulation. Exposes `/ml/agent4/score`.

#### Key Classes

| Class | Responsibility |
|-------|---------------|
| `ThreatRuleEngine` | Deterministic expert rule evaluation (6 rules) |
| `BayesianRiskUpdater` | Probabilistic evidence accumulation |
| `GraphThreatAnalyzer` | IP/device/session entity relationship anomaly scoring |
| `ThreatSequenceAnalyzer` | Temporal escalation and volatility analysis |
| `CyberThreatEngine` | Full orchestration |
| `ThreatModelRegistry` | FastAPI singleton |

#### Threat Rules

| Rule | Threshold | Pattern |
|------|-----------|---------|
| Geographic velocity | >800 km/h | Impossible travel |
| Auth failures | ≥3 attempts | Brute force |
| Page dwell time | <0.5s | Automated navigation |
| Typing speed | >150 WPM | Scripted input |
| Transaction velocity | >2.0 events/s | Transaction burst |
| Mouse entropy | <0.8 bits | Robotic mouse movement |

#### Mathematical Techniques

**Bayesian Risk Update (sequential evidence accumulation):**
```
P(T|E) = P(E|T) * P(T) / P(E)

Where:
P(E) = P(E|T)*P(T) + P(E|¬T)*P(¬T)

Applied sequentially for each rule violation:
P_n = update(P_{n-1}, violation_n)

Prior: P(threat) = 0.05 (5% base rate)
Likelihoods per rule: e.g., P(geo_violation|threat) = 0.92
```

**Graph Entity Anomaly Scoring:**
```
Modeled relationships: IP ↔ device ↔ user

Signals:
- IP novelty for this user (0=known, 0.9=new)
- Device novelty for this user (0=known, 0.85=new)
- IP sharing across users (proxy/VPN detection)
- Known IP/device history mismatch
Score = mean(signals) → [0,1]
```

**Temporal Sequence Analysis:**
```
Escalation: linear regression slope on risk_accumulator sequence
  Positive slope → risk increasing → threat signal

Volatility: variance of risk_accumulator sequence
  High variance → erratic behavior

Risk Z-score: (current_risk - session_mean) / session_std
```

**Exponential Risk Smoothing:**
```
R_t = 0.35 * R_{t-1} + 0.65 * x_t
Higher α (0.35) vs agent3 → threat context requires more memory
```

**Composite Threat Score:**
```
risk_score = 0.55 * RF_probability
           + 0.25 * bayesian_threat_prob
           + 0.20 * graph_anomaly_score
```

**Disagreement Safety Blending:**
```
If std(agent_scores) > 0.35:
    risk = 0.6 * rf_risk + 0.4 * min_pool_risk
(conservative fallback when agents strongly disagree)
```

#### Model: Random Forest

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| n_estimators | 400 | More trees for stability on noisy security data |
| max_depth | 12 | Deeper trees for complex rule interaction patterns |
| class_weight | balanced (n_neg/n_pos) | Handles threat imbalance |
| oob_score | True | Out-of-bag calibration estimate |
| max_features | sqrt | Standard RF feature sampling |

#### API

```
POST /ml/agent4/score
Body: ThreatSessionContext (session_id, user_id, ip_address, device_fingerprint,
                            current_event, session_history, known_user_ips)
Returns: ThreatScoreResponse
  - threat_probability        [0,1]
  - risk_score                [0,1]  (fused RF + Bayesian + Graph)
  - risk_level                LOW | MEDIUM | HIGH | CRITICAL
  - bayesian_threat_estimate  [0,1]
  - rule_violations           Dict[str, bool]
  - rule_score                [0,1]
  - graph_anomaly_score       [0,1]
  - sequence_escalation       [0,1]
  - exponential_risk          [0,1]
  - active_threat_patterns    List[str]  (e.g. ["IMPOSSIBLE_TRAVEL", "TRANSACTION_BURST"])
  - feature_snapshot          Dict[str, float]
  - inference_latency_ms      float

POST /ml/agent4/train
GET  /ml/agent4/health
```

---

### 3.4 `orchestrator/trust_fusion.py`

#### Purpose
Central intelligence orchestrator. Combines all 5 agent scores into the final authoritative trust score with full uncertainty quantification, temporal decay, and Bayesian posterior refinement.

#### Key Classes

| Class | Responsibility |
|-------|---------------|
| `TrustFusionConfig` | Fusion parameters: weights, thresholds, decay rates |
| `AgentScore` | Typed container for per-agent inference result |
| `TemporalTrustDecay` | Exponential session-age trust degradation |
| `BayesianTrustUpdater` | Beta-Binomial trust posterior accumulation |
| `TrustFusionEngine` | Core fusion orchestration |
| `TrustFusionResult` | Authoritative output schema |

#### Mathematical Techniques

**Confidence-Aware Inverse-Variance Fusion (primary method):**
```
T_fused = Σ(s_i / σ_i²) / Σ(1 / σ_i²)

Fused uncertainty:
σ²_fused = 1 / Σ(1 / σ_i²)

Advantages:
- Mathematically optimal linear combination
- Agents with higher certainty contribute more
- Uncertainty propagates naturally
```

**Adaptive Agent Weights:**
```
effective_weight_i = prior_weight_i * (1 / σ_i²)
normalized: w_i / Σw_j

Prior weights (domain expertise):
agent1 (LSTM): 0.30      agent2 (autoencoder): 0.20
agent3 (XGBoost): 0.25   agent4 (RF): 0.15
agent5 (coercion): 0.10
```

**Bayesian Trust Posterior (Beta-Binomial):**
```
Prior: Beta(α₀, β₀)  where α₀/(α₀+β₀) = 0.85 (prior trust)
Update: each risk score contributes α (trust) or β (distrust)
Posterior mean: α/(α+β)  Variance: αβ/(α+β)²(α+β+1)

Blended into fusion: 70% ensemble + 30% Bayesian
```

**Temporal Trust Decay:**
```
T(t) = T₀ * exp(-λ * Δt)    λ = 0.001

Applied as: T_decayed = 0.5 + (T - 0.5) * decay_factor
(Decays trust toward uncertainty, not toward zero)
```

**Disagreement Safety Net:**
```
If std(agent_risk_scores) > 0.35:
    risk = 0.6 * confidence_aware_risk + 0.4 * min_pool_risk
```

**95% Confidence Interval:**
```
[T - 1.96 * sqrt(σ²_fused), T + 1.96 * sqrt(σ²_fused)]
```

#### Risk Level & Action Mapping

| Risk Score | Risk Level | Recommended Action |
|-----------|------------|-------------------|
| < 0.25 | LOW | ALLOW |
| 0.25 – 0.45 | MEDIUM | STEP_UP_AUTH |
| 0.45 – 0.65 | HIGH | CHALLENGE |
| 0.65 – 0.82 | HIGH | BLOCK |
| > 0.82 | CRITICAL | ESCALATE_SOC |

#### Runtime Reconfiguration
Agent weights, fusion method, and decay rate can be updated without redeployment via:
```
POST /ml/orchestrator/configure
Body: {"agent_weights": {"agent3": 0.35}, "decay_lambda": 0.0008}
```

#### API

```
POST /ml/orchestrator/fuse
Body: TrustFusionRequest
  - session_id
  - user_id
  - agent_scores: List[AgentScore]
  - session_start_timestamp (optional, for decay)
  - previous_trust_score (optional, for Bayesian warm start)

Returns: TrustFusionResult
  - final_trust_score         [0,1]
  - final_risk_score          [0,1]
  - risk_level                LOW|MEDIUM|HIGH|CRITICAL
  - recommended_action        ALLOW|STEP_UP_AUTH|CHALLENGE|BLOCK|ESCALATE_SOC
  - fusion_uncertainty        float  (σ²)
  - confidence_interval_lower [0,1]
  - confidence_interval_upper [0,1]
  - agent_contributions       Dict[str, float]
  - temporal_decay_factor     [0,1]
  - bayesian_trust_estimate   [0,1]
  - fusion_method             str
  - agents_missing            List[str]

GET  /ml/orchestrator/health
POST /ml/orchestrator/configure
```

---

### 3.5 `orchestrator/explainer.py`

#### Purpose
Explainable AI layer providing SHAP Shapley value attribution, counterfactual analysis, and SOC analyst readable narratives for every model decision.

#### Key Classes

| Class | Responsibility |
|-------|---------------|
| `KernelShapleyAttributor` | Model-agnostic kernel SHAP approximation |
| `TreeShapleyAttributor` | Fast exact SHAP for XGBoost/RF (uses shap library) |
| `CounterfactualEngine` | Perturbation-based what-if analysis |
| `NarrativeGenerator` | Math → SOC analyst text conversion |
| `ExplanationCache` | TTL-based result caching (5-min TTL) |
| `ExplainabilityOrchestrator` | Unified interface, method selection |

#### Mathematical Techniques

**Shapley Values (cooperative game theory):**
```
φᵢ = Σ_{S⊆N\{i}} [|S|!(|N|-|S|-1)! / |N|!] * [f(S∪{i}) - f(S)]

Properties guaranteed:
- Efficiency: Σφᵢ = f(x) - E[f(X)]
- Symmetry: equal features → equal attribution
- Dummy: zero-contribution → φᵢ = 0
- Linearity: additive over model combinations
```

**Kernel SHAP Weight:**
```
w(S) = (|N|-1)! / (|S|! * (|N|-|S|-1)!) * 1/C(|N|,|S|)
```

**Counterfactual Analysis:**
```
Δrisk = f(x with xᵢ = x') - f(x)

Algorithm:
1. Identify top-k risk-increasing features (positive SHAP)
2. Test 12 perturbation values from 5% to 50% of current value
3. Find value maximally reducing risk
4. Generate human-readable "if X then Y" statement
```

**Attribution Method Selection:**
```
if shap_library_available AND model is tree-based:
    → TreeShapleyAttributor (exact, O(TLD²), ~5ms)
else:
    → KernelShapleyAttributor (approximate, 256 samples, ~50-200ms)
```

#### Output: Feature Contributions

Each feature gets:
- `shapley_value`: φᵢ signed contribution to risk score
- `contribution_pct`: |φᵢ| / Σ|φⱼ| as percentage
- `direction`: INCREASES_RISK | DECREASES_RISK | NEUTRAL
- `human_label`: Analyst-readable name

#### Trust Fusion Narratives

The `NarrativeGenerator.generate_trust_fusion_narrative()` produces:
- **risk_narrative**: Overall trust/risk assessment with percentages
- **action_rationale**: Why the recommended action was chosen
- **temporal_narrative**: Session age decay explanation
- **bayesian_narrative**: Evidence accumulation interpretation
- **confidence_narrative**: Agent agreement assessment
- **agent_breakdown**: Per-agent weighted contribution table

#### Caching
- MD5 hash of (session_id + feature_vector) as cache key
- 5-minute TTL
- 500-entry LRU eviction
- Cache hit avoids redundant SHAP computation

#### API

```
POST /ml/orchestrator/explain
Body: ExplanationRequest
  - session_id, agent_id, feature_vector, risk_score
  - top_k_features (default: 8)
  - include_counterfactuals (default: true)
  - include_narrative (default: true)

Returns: ExplanationResponse
  - base_value              E[f(X)] — model expected output
  - feature_contributions   List[FeatureContribution]
  - top_risk_drivers        List[str]
  - top_trust_drivers       List[str]
  - counterfactuals         List[CounterfactualExplanation]
  - narrative_summary       str
  - explanation_confidence  float
  - computation_method      "tree_shap_exact" | "kernel_shap_approximate"

POST /ml/orchestrator/explain/trust
Body: TrustExplanationRequest
Returns: TrustExplanationResponse (full narrative)

GET  /ml/orchestrator/explain/health
```

---

### 3.6 `config.py`

#### Purpose
Single source of truth for all ml_engine configuration. Uses Pydantic BaseSettings for automatic environment variable binding and validation.

#### Key Design

```python
from config import settings    # Module-level singleton
settings.agent3_model_path     # → Path object
settings.is_production         # → bool
settings.agent_weights_dict    # → Dict[str, float]
```

#### Environment Variable Prefix
All variables bindable via `ML_` prefix:
```
ML_LOG_LEVEL=DEBUG
ML_AGENT3_AUTO_TRAIN=false
ML_FUSION_METHOD=min_pool
ML_FUSION_DECAY_LAMBDA=0.0005
ML_INTERNAL_API_KEY=secret123
ML_ENVIRONMENT=production
```

#### Key Settings Groups

| Group | Examples |
|-------|---------|
| Service identity | service_name, version, environment |
| API | host, port, workers, cors_origins |
| Paths | model_dir, data_dir, agent*_model_path |
| Auto-training | agent3_auto_train, auto_generate_synthetic_data |
| Synthetic data | n_normal, n_fraud, n_coercion, random_seed |
| Agent3 ML | n_estimators, max_depth, learning_rate, mahal_threshold |
| Agent4 ML | n_estimators, bayes_prior, rf/bayesian/graph weights |
| Fusion | method, agent weights, decay_lambda, bayes_prior |
| Explainer | shap_enabled, cache_ttl, n_kernel_samples |
| Security | internal_api_key, require_api_key |

#### Computed Properties
- `settings.agent_weights_dict` → fusion weight dict
- `settings.is_production` → bool
- `settings.synthetic_data_available` → bool (checks all 3 CSVs)
- `settings.summary()` → Dict for health endpoint logging

#### Validation Hooks
- `ensure_directories_exist`: creates model_dir and data_dir on startup
- `validate_fusion_weights`: warns if weights don't sum to ~1.0

---

### 3.7 `main.py`

#### Purpose
FastAPI application entry point. Orchestrates startup sequence, registers all routes, provides health endpoints, and launches Uvicorn.

#### Startup Sequence (3 phases)

```
Phase 1: Synthetic Data Check
  └─ Check if synthetic_normal/fraud/coercion.csv exist
  └─ If missing + auto_generate=True → run generate_synthetic.py pipeline
  └─ Log: n_rows, generation time

Phase 2: Agent Initialization
  ├─ Agent3: load from disk (agent3_xgb.pkl) OR auto-train if enabled
  ├─ Agent4: load from disk (agent4_rf.pkl) OR auto-train if enabled
  └─ Agent1/2/5: report disk presence (loaded by Shiva's serve files)

Phase 3: Orchestrator Initialization
  ├─ TrustFusionEngine: instantiate with settings-derived config
  └─ ExplainabilityOrchestrator: instantiate, check SHAP availability
```

#### Middleware Stack

```
1. CORSMiddleware        — allow configured origins
2. Request Timing        — X-Process-Time-Ms header on all responses
3. API Key Auth (opt.)   — X-ML-API-Key validation if require_api_key=True
```

#### Health Endpoint Logic

```
GET /ml/health

Returns 200 if any component ready (degraded allowed)
Returns 503 if all components failed

overall_status:
  "healthy"   — all components ready
  "degraded"  — some components ready
  "unhealthy" — no components ready
```

#### Error Handlers
- `404` → JSON with available docs URL
- `500` → JSON with service name, logs full traceback

#### Lifespan Pattern
Uses FastAPI's `@asynccontextmanager lifespan(app)` pattern (FastAPI ≥ 0.93).
Clean separation of startup (before `yield`) and shutdown (after `yield`).

---

## 4. Mathematical Foundations

### Summary Table

| Mathematical Concept | Where Used | Formula |
|---------------------|-----------|---------|
| Shannon Entropy | Agent3, Agent4, data gen | H(X) = -Σ p(x) log₂ p(x) |
| Z-Score Anomaly | Agent3, data gen | z = (x - μ) / σ |
| Mahalanobis Distance | Agent3 | D(x) = √((x-μ)ᵀ Σ⁻¹ (x-μ)) |
| Transaction Velocity | Agent3, Agent4 | V = N / Δt |
| Exponential Smoothing | Agent3, Agent4, data gen | R_t = α R_{t-1} + (1-α) x_t |
| Bayesian Update | Agent4, trust fusion | P(T\|E) = P(E\|T)P(T)/P(E) |
| Linear Escalation Trend | Agent4 | slope via np.polyfit |
| Markov Transitions | Data gen | P(state_t+1 \| state_t) |
| Poisson Process | Data gen | T ~ Exp(1/rate) |
| Inverse-Variance Fusion | Trust fusion | T = Σ(s_i/σ_i²) / Σ(1/σ_i²) |
| Beta-Binomial Posterior | Trust fusion | Beta(α₀+Σtrust, β₀+Σdistrust) |
| Temporal Decay | Trust fusion | T(t) = T₀ * exp(-λΔt) |
| Shapley Values | Explainer | φᵢ = Σ [factorial weights] * [f(S∪{i}) - f(S)] |
| Counterfactual Analysis | Explainer | Δrisk = f(x') - f(x) |
| 95% Confidence Interval | Trust fusion | [T ± 1.96√σ²] |

---

## 5. API Reference

### Full Endpoint List

| Method | Path | Description |
|--------|------|-------------|
| GET | /ml/health | Service health (all components) |
| GET | /ml/status | Detailed model/data/config status |
| POST | /ml/agent3/score | Financial fraud scoring |
| POST | /ml/agent3/train | Agent3 training trigger |
| GET | /ml/agent3/health | Agent3 component status |
| POST | /ml/agent4/score | Cyber threat scoring |
| POST | /ml/agent4/train | Agent4 training trigger |
| GET | /ml/agent4/health | Agent4 component status |
| POST | /ml/orchestrator/fuse | Multi-agent trust fusion |
| POST | /ml/orchestrator/explain | SHAP feature attribution |
| POST | /ml/orchestrator/explain/trust | Trust fusion narrative |
| GET | /ml/orchestrator/health | Fusion engine status |
| GET | /ml/orchestrator/explain/health | Explainer status |
| POST | /ml/orchestrator/configure | Runtime config update |
| GET | /ml/docs | Swagger UI |
| GET | /ml/redoc | ReDoc UI |

### Interactive Documentation
Available at `http://localhost:8001/ml/docs` when running in development.

---

## 6. Data Flow & Inference Pipeline

### Per-Request Flow (Backend → ML Engine → Backend)

```
Backend POST /ml/orchestrator/fuse
    │
    ├─ agent_scores[0]: agent1 risk (from agent1_serve.py)
    ├─ agent_scores[1]: agent2 risk (from agent2_serve.py)
    ├─ agent_scores[2]: agent3 risk ← POST /ml/agent3/score
    │     ├─ Feature engineering (velocity, entropy, z-score, Mahalanobis)
    │     ├─ XGBoost.predict_proba()
    │     └─ Composite: 70% XGB + 30% Mahalanobis
    ├─ agent_scores[3]: agent4 risk ← POST /ml/agent4/score
    │     ├─ Rule engine (6 rules → violations + rule_score)
    │     ├─ Bayesian update (P(threat|violations))
    │     ├─ Graph anomaly (IP/device novelty)
    │     ├─ Sequence escalation analysis
    │     └─ Composite: 55% RF + 25% Bayesian + 20% Graph
    └─ agent_scores[4]: agent5 risk (from agent5_serve.py)
    │
    ↓
TrustFusionEngine.fuse()
    ├─ Resolve per-agent uncertainty σ²
    ├─ Compute inverse-variance weights
    ├─ Confidence-aware fusion: T = Σ(s_i/σ_i²) / Σ(1/σ_i²)
    ├─ Bayesian posterior blend (70% ensemble + 30% Bayesian)
    ├─ Temporal decay: T_decay = 0.5 + (T-0.5)*exp(-λΔt)
    ├─ Confidence interval: [T ± 1.96√σ²]
    └─ Map to risk_level + recommended_action
    │
    ↓
TrustFusionResult → Backend → WebSocket → Frontend SOC Dashboard

Optional: POST /ml/orchestrator/explain
    ├─ SHAP attribution (TreeSHAP or kernel approximation)
    ├─ Counterfactual analysis (top-5 features)
    └─ SOC analyst narrative
```

---

## 7. Startup Sequence

```
docker-compose up ml_engine
    │
    ├─ [config.py] Load MLEngineSettings from env / .env file
    ├─ [main.py] configure_logging()
    ├─ [lifespan] Phase 1: _ensure_synthetic_data()
    │     ├─ Check synthetic_*.csv existence
    │     └─ [If missing] run_generation_pipeline() → 3 CSVs written
    ├─ [lifespan] Phase 2: _initialize_agents()
    │     ├─ financial_registry.initialize()
    │     │     ├─ FinancialFraudEngine.load() → agent3_xgb.pkl
    │     │     └─ [If missing + auto_train] FinancialFraudEngine.train()
    │     └─ threat_registry.initialize()
    │           ├─ CyberThreatEngine.load() → agent4_rf.pkl
    │           └─ [If missing + auto_train] CyberThreatEngine.train()
    ├─ [lifespan] Phase 3: _initialize_orchestrators()
    │     ├─ get_fusion_engine() → TrustFusionEngine singleton
    │     └─ get_explainer() → ExplainabilityOrchestrator singleton
    └─ [FastAPI] Begin serving on 0.0.0.0:8001
```

**First-run time estimate:**
- Synthetic data generation: ~5-15s (7300 rows)
- Agent3 training (XGBoost 300 trees): ~15-40s
- Agent4 training (RF 400 trees): ~20-60s
- Total cold start: ~1-2 minutes

**Subsequent runs:** ~2-5s (load from disk)

---

## 8. Configuration Reference

### Required for Production

```env
ML_ENVIRONMENT=production
ML_LOG_LEVEL=INFO
ML_LOG_JSON=true
ML_INTERNAL_API_KEY=<strong-secret>
ML_REQUIRE_API_KEY=true
ML_WORKERS=4
ML_BACKEND_URL=http://backend:8000
ML_REDIS_URL=redis://redis:6379
```

### Tunable ML Parameters

```env
# Trust fusion
ML_FUSION_METHOD=confidence_aware      # confidence_aware|weighted_average|min_pool
ML_FUSION_DECAY_LAMBDA=0.001           # Trust half-life: ~11min at 0.001
ML_FUSION_BAYES_TRUST_PRIOR=0.85       # New session trust prior

# Agent weights (should sum to ~1.0)
ML_FUSION_AGENT1_WEIGHT=0.30
ML_FUSION_AGENT2_WEIGHT=0.20
ML_FUSION_AGENT3_WEIGHT=0.25
ML_FUSION_AGENT4_WEIGHT=0.15
ML_FUSION_AGENT5_WEIGHT=0.10

# Auto-training behavior
ML_AGENT3_AUTO_TRAIN=true
ML_AGENT4_AUTO_TRAIN=true
ML_AUTO_GENERATE_SYNTHETIC_DATA=true

# Explainability
ML_EXPLAINER_CACHE_TTL_S=300
ML_EXPLAINER_DEFAULT_TOP_K=8
```

---

## 9. Dependencies

### Core ML Stack

| Package | Version | Purpose |
|---------|---------|---------|
| fastapi | ≥0.100 | API framework |
| uvicorn | ≥0.23 | ASGI server |
| pydantic | ≥2.0 | Data validation |
| pydantic-settings | ≥2.0 | Settings management |
| numpy | ≥1.24 | Numerical computing |
| pandas | ≥2.0 | Data manipulation |
| scipy | ≥1.10 | Statistical functions (entropy, mahalanobis) |
| scikit-learn | ≥1.3 | RandomForest, StandardScaler, metrics |
| xgboost | ≥2.0 | XGBoost classifier |
| shap | ≥0.43 | SHAP Shapley values (optional but recommended) |

### Installing

```bash
pip install -r requirements.txt
```

---

## 10. Development Guide

### Running Locally

```bash
cd ml_engine/

# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic data
python data/generate_synthetic.py

# 3. Train agent3
python -c "from agents.agent3_financial import FinancialFraudEngine; e=FinancialFraudEngine(); e.train()"

# 4. Train agent4
python -c "from agents.agent4_threat import CyberThreatEngine; e=CyberThreatEngine(); e.train()"

# 5. Start server (auto-trains if models missing)
python main.py
# or
uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```

### Running via Docker

```bash
docker-compose up ml_engine
```

The service is exposed on port 8001. First run will auto-generate data and train models.

### Testing an Agent3 Score

```bash
curl -X POST http://localhost:8001/ml/agent3/score \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "test_sess_001",
    "user_id": "user_42",
    "current_event": {
      "transaction_amount": 2500.00,
      "typing_speed_wpm": 120.0,
      "keystroke_timing_variance": 200.0,
      "mouse_entropy_bits": 0.9,
      "scroll_velocity_px_s": 1200.0,
      "page_dwell_time_s": 0.3,
      "inter_arrival_time_s": 1.5,
      "session_elapsed_pct": 0.2,
      "failed_auth_attempts": 2,
      "geo_velocity_km_h": 0.0
    },
    "session_history": []
  }'
```

### Testing Trust Fusion

```bash
curl -X POST http://localhost:8001/ml/orchestrator/fuse \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "test_sess_001",
    "user_id": "user_42",
    "agent_scores": [
      {"agent_id": "agent1", "risk_score": 0.12, "confidence": 0.9},
      {"agent_id": "agent2", "risk_score": 0.08, "confidence": 0.85},
      {"agent_id": "agent3", "risk_score": 0.78, "confidence": 0.92},
      {"agent_id": "agent4", "risk_score": 0.65, "confidence": 0.88},
      {"agent_id": "agent5", "risk_score": 0.15, "confidence": 0.80}
    ]
  }'
```

### Adding a New Agent
1. Create `agents/agent_new.py` following agent3/agent4 pattern
2. Add `ModelRegistry` singleton
3. Create FastAPI `router` with standard endpoints
4. Register router in `main.py`
5. Add agent weight to `TrustFusionConfig.agent_weights`
6. Add config fields to `config.py`

### Key Invariants to Preserve
- All agent scores must be in [0, 1] (risk scale, not trust scale)
- All fusion happens in `trust_fusion.py` — agents never call each other
- Model serialization always via pickle with `HIGHEST_PROTOCOL`
- Singleton registries are initialized exactly once in FastAPI lifespan
- Feature column order must match between training and inference

---

*Documentation generated for CogniGuard ML Engine v1.0.0*
*Scope: ml_engine/ microservice — owned component*
*Platform: CogniGuard Behavioral Fraud Detection & Trust Intelligence*
##Development Guide
Running Locally:
cd ml_engine/

# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic data
python data/generate_synthetic.py

# 3. Train agent3
python -c "from agents.agent3_financial import FinancialFraudEngine; e=FinancialFraudEngine(); e.train()"

# 4. Train agent4
python -c "from agents.agent4_threat import CyberThreatEngine; e=CyberThreatEngine(); e.train()"

# 5. Start server (auto-trains if models missing)
python main.py
# or
uvicorn main:app --host 0.0.0.0 --port 8001 --reload

## Running the Automated Test Suite
The repository includes an enterprise-grade automated testing suite using pytest. The tests run in a completely isolated, ephemeral file system sandbox to ensure they do not overwrite your production models or synthetic data.

# Run the entire test suite with verbose output
python -m pytest tests/ -v
What the test suite covers:

Agent Training & Inference (test_agents.py): Verifies that XGBoost and Random Forest models can train on generated data, save artifacts, and catch obvious anomalies (e.g., impossible travel, hyper-fast typing).

Trust Fusion & XAI (test_orchestrator.py): Validates inverse-variance mathematical weighting, temporal decay mechanics, missing agent fallback safety, and SHAP narrative generation.
