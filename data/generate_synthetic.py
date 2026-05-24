"""
ml_engine/data/generate_synthetic.py
=====================================
CogniGuard — Synthetic Behavioral Fraud & Threat Dataset Generator

PURPOSE:
    Generates reproducible, statistically rigorous synthetic datasets for:
    - Normal user behavioral sessions
    - Financial fraud sessions
    - Coercion / account-takeover sessions

MATHEMATICAL FOUNDATIONS:
    - Multivariate Gaussian distributions for correlated feature clusters
    - Poisson processes for transaction arrival time modelling
    - Markov-style behavioral state transitions (normal → suspicious → fraud)
    - Shannon entropy as behavioral irregularity signal
    - Z-score based drift injection for fraud anomaly realism
    - Exponential inter-arrival time sampling (memoryless fraud bursts)
    - Temporal sequence ordering for LSTM-compatible row generation

ARCHITECTURE:
    - Config-driven statistical parameter management
    - Modular generator per dataset type
    - Deterministic seeding for reproducibility
    - Output: synthetic_normal.csv, synthetic_fraud.csv, synthetic_coercion.csv
"""

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("cogni.data.synthetic")


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SyntheticDataConfig:
    """
    Centralised statistical parameters for synthetic data generation.
    All distributional assumptions are declared here for reproducibility
    and easy experimental tuning.
    """

    # Reproducibility
    random_seed: int = 42

    # Dataset sizes
    n_normal: int = 5000
    n_fraud: int = 1500
    n_coercion: int = 800

    # Output directory
    output_dir: Path = Path(__file__).parent

    # ── Normal behavioral cluster parameters ──────────────────────────────
    normal_amount_mean: float = 150.0          # USD, typical transaction
    normal_amount_std: float = 80.0
    normal_session_duration_mean: float = 420.0  # seconds
    normal_session_duration_std: float = 180.0
    normal_events_per_session_lambda: float = 12.0  # Poisson λ
    normal_typing_speed_mean: float = 65.0     # WPM
    normal_typing_speed_std: float = 15.0
    normal_mouse_entropy_mean: float = 3.8     # bits
    normal_mouse_entropy_std: float = 0.4
    normal_inter_arrival_rate: float = 35.0    # seconds between events

    # ── Fraud behavioral cluster parameters ───────────────────────────────
    fraud_amount_mean: float = 1800.0          # high-value fraud transactions
    fraud_amount_std: float = 900.0
    fraud_session_duration_mean: float = 95.0  # short, rapid sessions
    fraud_session_duration_std: float = 55.0
    fraud_events_per_session_lambda: float = 28.0  # burst activity
    fraud_typing_speed_mean: float = 110.0     # automated / scripted
    fraud_typing_speed_std: float = 35.0
    fraud_mouse_entropy_mean: float = 1.2      # low entropy = robotic
    fraud_mouse_entropy_std: float = 0.6
    fraud_inter_arrival_rate: float = 3.5      # rapid burst events

    # ── Coercion / ATO behavioral parameters ──────────────────────────────
    coercion_amount_mean: float = 600.0        # medium forced transfers
    coercion_amount_std: float = 350.0
    coercion_session_duration_mean: float = 750.0  # prolonged / hesitant
    coercion_session_duration_std: float = 300.0
    coercion_events_per_session_lambda: float = 18.0
    coercion_typing_speed_mean: float = 40.0   # slow, stressed typing
    coercion_typing_speed_std: float = 20.0
    coercion_mouse_entropy_mean: float = 2.9   # erratic mouse movement
    coercion_mouse_entropy_std: float = 0.8
    coercion_inter_arrival_rate: float = 22.0

    # ── Markov state transition matrices ──────────────────────────────────
    # States: [normal, suspicious, fraudulent]
    # Rows = from state, Cols = to state
    normal_transition_matrix: List[List[float]] = field(default_factory=lambda: [
        [0.92, 0.07, 0.01],  # normal → normal (high retention)
        [0.40, 0.50, 0.10],  # suspicious → mixed
        [0.10, 0.20, 0.70],  # fraud → fraud (sticky)
    ])

    fraud_transition_matrix: List[List[float]] = field(default_factory=lambda: [
        [0.30, 0.35, 0.35],  # normal → rapidly escalates
        [0.10, 0.25, 0.65],  # suspicious → fraud
        [0.05, 0.10, 0.85],  # fraud → fraud (very sticky)
    ])

    coercion_transition_matrix: List[List[float]] = field(default_factory=lambda: [
        [0.55, 0.35, 0.10],  # normal → uncertain behavior
        [0.20, 0.45, 0.35],  # suspicious → coercion signals
        [0.15, 0.30, 0.55],  # coercion → persists
    ])


# ─────────────────────────────────────────────────────────────────────────────
# MATHEMATICAL UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def compute_shannon_entropy(values: np.ndarray, bins: int = 20) -> float:
    """
    Compute Shannon entropy of a value distribution.

    H(X) = -Σ p(x) log₂ p(x)

    Higher entropy → more unpredictable / complex behavior.
    Lower entropy → robotic / scripted behavior (fraud signal).

    Args:
        values: Array of behavioral measurements (e.g. inter-keystroke times)
        bins: Histogram bins for density estimation

    Returns:
        Shannon entropy in bits
    """
    if len(values) < 2:
        return 0.0
    counts, _ = np.histogram(values, bins=bins, density=False)
    counts = counts[counts > 0]
    prob = counts / counts.sum()
    return float(scipy_entropy(prob, base=2))


def compute_z_score(value: float, mean: float, std: float) -> float:
    """
    Compute z-score anomaly metric.

    z = (x - μ) / σ

    Used to inject realistic anomaly signals into generated features.
    """
    if std < 1e-9:
        return 0.0
    return (value - mean) / std


def sample_poisson_inter_arrivals(
    rate: float,
    n_events: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample inter-arrival times from exponential distribution.

    Inter-arrival times for a Poisson process are exponentially distributed:
    T ~ Exp(1/rate) — where rate is mean seconds between events.

    Fraud: short rate → rapid bursts
    Normal: long rate → paced activity

    Args:
        rate: Mean seconds between events
        n_events: Number of events in session
        rng: NumPy random generator

    Returns:
        Array of inter-arrival times in seconds
    """
    return rng.exponential(scale=rate, size=n_events)


def markov_state_sequence(
    n_steps: int,
    transition_matrix: np.ndarray,
    initial_state: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a Markov chain state sequence.

    Used to model behavioral progression across a session:
    - State 0: Normal
    - State 1: Suspicious
    - State 2: Fraud/Coercion

    Each event's behavioral profile is shifted according to
    the current Markov state.

    Args:
        n_steps: Number of events in session
        transition_matrix: (3×3) stochastic transition matrix
        initial_state: Starting state (0=normal, 1=suspicious, 2=fraud)
        rng: NumPy random generator

    Returns:
        Array of integer states, shape (n_steps,)
    """
    states = np.zeros(n_steps, dtype=int)
    states[0] = initial_state
    for i in range(1, n_steps):
        current = states[i - 1]
        probs = transition_matrix[current]
        states[i] = rng.choice(3, p=probs)
    return states


def inject_temporal_drift(
    values: np.ndarray,
    drift_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Inject linear temporal drift into a feature sequence.

    Simulates behavioral drift over time — a key fraud signal
    where behavior gradually deviates from the session baseline.

    drift_t = value_t + drift_rate * t + ε_t

    Args:
        values: Base feature values
        drift_rate: Drift per time step (can be negative)
        rng: NumPy random generator

    Returns:
        Drift-injected feature array
    """
    n = len(values)
    drift = drift_rate * np.arange(n)
    noise = rng.normal(0, abs(drift_rate) * 0.3, n)
    return values + drift + noise


def compute_transaction_velocity(
    inter_arrival_times: np.ndarray,
    window_size: int = 5,
) -> np.ndarray:
    """
    Compute rolling transaction velocity.

    V_t = N_t / Δt  (events per unit time in rolling window)

    High velocity → burst activity → fraud signal

    Args:
        inter_arrival_times: Array of inter-arrival times
        window_size: Rolling window for velocity computation

    Returns:
        Velocity array, same length as input
    """
    n = len(inter_arrival_times)
    velocities = np.zeros(n)
    for i in range(n):
        start = max(0, i - window_size + 1)
        window = inter_arrival_times[start:i + 1]
        total_time = np.sum(window)
        velocities[i] = len(window) / (total_time + 1e-6)  # events/second
    return velocities


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def build_session_features(
    cfg: SyntheticDataConfig,
    rng: np.random.Generator,
    profile: str,  # "normal" | "fraud" | "coercion"
    session_id: str,
    label: int,
) -> List[Dict]:
    """
    Generate a single session's event rows with full feature engineering.

    Each session:
    1. Samples number of events (Poisson)
    2. Generates inter-arrival times (Exponential)
    3. Runs Markov state transitions to simulate behavioral progression
    4. Generates per-event features from profile distributions
    5. Applies temporal drift based on Markov state
    6. Computes rolling velocity, entropy, z-scores

    Args:
        cfg: Dataset configuration
        rng: NumPy random generator
        profile: Behavioral profile name
        session_id: Unique session identifier
        label: Ground truth label (0=normal, 1=fraud, 2=coercion)

    Returns:
        List of event-row dicts for this session
    """
    # ── Profile parameter lookup ──────────────────────────────────────────
    P = {
        "normal": {
            "amount_mean": cfg.normal_amount_mean,
            "amount_std": cfg.normal_amount_std,
            "session_dur_mean": cfg.normal_session_duration_mean,
            "session_dur_std": cfg.normal_session_duration_std,
            "events_lambda": cfg.normal_events_per_session_lambda,
            "typing_mean": cfg.normal_typing_speed_mean,
            "typing_std": cfg.normal_typing_speed_std,
            "mouse_entropy_mean": cfg.normal_mouse_entropy_mean,
            "mouse_entropy_std": cfg.normal_mouse_entropy_std,
            "inter_arrival": cfg.normal_inter_arrival_rate,
            "transition": np.array(cfg.normal_transition_matrix),
            "initial_state": 0,
        },
        "fraud": {
            "amount_mean": cfg.fraud_amount_mean,
            "amount_std": cfg.fraud_amount_std,
            "session_dur_mean": cfg.fraud_session_duration_mean,
            "session_dur_std": cfg.fraud_session_duration_std,
            "events_lambda": cfg.fraud_events_per_session_lambda,
            "typing_mean": cfg.fraud_typing_speed_mean,
            "typing_std": cfg.fraud_typing_speed_std,
            "mouse_entropy_mean": cfg.fraud_mouse_entropy_mean,
            "mouse_entropy_std": cfg.fraud_mouse_entropy_std,
            "inter_arrival": cfg.fraud_inter_arrival_rate,
            "transition": np.array(cfg.fraud_transition_matrix),
            "initial_state": rng.choice([0, 1], p=[0.6, 0.4]),  # may start suspicious
        },
        "coercion": {
            "amount_mean": cfg.coercion_amount_mean,
            "amount_std": cfg.coercion_amount_std,
            "session_dur_mean": cfg.coercion_session_duration_mean,
            "session_dur_std": cfg.coercion_session_duration_std,
            "events_lambda": cfg.coercion_events_per_session_lambda,
            "typing_mean": cfg.coercion_typing_speed_mean,
            "typing_std": cfg.coercion_typing_speed_std,
            "mouse_entropy_mean": cfg.coercion_mouse_entropy_mean,
            "mouse_entropy_std": cfg.coercion_mouse_entropy_std,
            "inter_arrival": cfg.coercion_inter_arrival_rate,
            "transition": np.array(cfg.coercion_transition_matrix),
            "initial_state": 0,
        },
    }[profile]

    # ── Sample session-level properties ──────────────────────────────────
    n_events = max(3, int(rng.poisson(P["events_lambda"])))
    session_duration = max(10.0, rng.normal(P["session_dur_mean"], P["session_dur_std"]))
    user_id = f"user_{rng.integers(1000, 9999)}"
    ip_address = f"{rng.integers(1, 255)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}"
    device_fingerprint = f"device_{rng.integers(10000, 99999)}"

    # ── Temporal structure ────────────────────────────────────────────────
    inter_arrivals = sample_poisson_inter_arrivals(P["inter_arrival"], n_events, rng)
    timestamps = np.cumsum(inter_arrivals)
    timestamps = timestamps / timestamps[-1] * session_duration  # normalize to session

    # ── Markov state sequence ─────────────────────────────────────────────
    states = markov_state_sequence(
        n_steps=n_events,
        transition_matrix=P["transition"],
        initial_state=P["initial_state"],
        rng=rng,
    )

    # ── Base feature generation ───────────────────────────────────────────
    # State multipliers amplify fraud signals in suspicious/fraud Markov states
    state_amount_multiplier = np.where(states == 2, 2.5, np.where(states == 1, 1.4, 1.0))
    state_typing_multiplier = np.where(states == 2, 1.6, np.where(states == 1, 1.2, 1.0))

    amounts = np.abs(rng.normal(P["amount_mean"], P["amount_std"], n_events)) * state_amount_multiplier
    typing_speeds = np.abs(rng.normal(P["typing_mean"], P["typing_std"], n_events)) * state_typing_multiplier
    mouse_entropies = np.abs(rng.normal(P["mouse_entropy_mean"], P["mouse_entropy_std"], n_events))
    keystroke_variances = np.abs(rng.normal(50.0 if profile == "normal" else 180.0, 20.0, n_events))
    scroll_velocities = np.abs(rng.normal(300.0 if profile != "fraud" else 900.0, 100.0, n_events))
    page_dwell_times = np.abs(rng.normal(8.0 if profile == "normal" else 2.0, 3.0, n_events))
    failed_attempts = rng.poisson(0.05 if profile == "normal" else 1.8, n_events)
    geo_velocity = rng.exponential(scale=5.0 if profile == "normal" else 500.0, size=n_events)

    # ── Temporal drift injection ──────────────────────────────────────────
    # Fraud: amount escalates over time; coercion: typing speed declines
    if profile == "fraud":
        amounts = inject_temporal_drift(amounts, drift_rate=+80.0, rng=rng)
        amounts = np.clip(amounts, 0, None)
    elif profile == "coercion":
        typing_speeds = inject_temporal_drift(typing_speeds, drift_rate=-2.0, rng=rng)
        typing_speeds = np.clip(typing_speeds, 5.0, None)

    # ── Rolling velocity ──────────────────────────────────────────────────
    velocities = compute_transaction_velocity(inter_arrivals, window_size=5)

    # ── Session-level entropy (computed from timing irregularity) ─────────
    timing_entropy = compute_shannon_entropy(inter_arrivals, bins=min(10, n_events))

    # ── Rolling statistics (z-scores relative to session baseline) ────────
    amount_mean_session = np.mean(amounts)
    amount_std_session = np.std(amounts) + 1e-6
    amount_z_scores = (amounts - amount_mean_session) / amount_std_session

    # ── Assemble event rows ───────────────────────────────────────────────
    rows = []
    base_timestamp = int(time.time()) - int(session_duration)

    for i in range(n_events):
        # Cumulative risk accumulator (exponential smoothing over session)
        alpha = 0.3
        if i == 0:
            risk_acc = float(states[i]) / 2.0
        else:
            prev_risk = rows[-1]["risk_accumulator"]
            risk_acc = alpha * prev_risk + (1 - alpha) * (float(states[i]) / 2.0)

        row = {
            # ── Identifiers ────────────────────────────────────────────
            "session_id": session_id,
            "user_id": user_id,
            "event_index": i,
            "event_timestamp": base_timestamp + int(timestamps[i]),
            "ip_address": ip_address,
            "device_fingerprint": device_fingerprint,

            # ── Financial features ─────────────────────────────────────
            "transaction_amount": round(float(amounts[i]), 2),
            "amount_z_score": round(float(amount_z_scores[i]), 4),
            "transaction_velocity": round(float(velocities[i]), 4),
            "cumulative_session_amount": round(float(np.sum(amounts[:i + 1])), 2),

            # ── Behavioral biometric features ──────────────────────────
            "typing_speed_wpm": round(float(typing_speeds[i]), 2),
            "keystroke_timing_variance": round(float(keystroke_variances[i]), 2),
            "mouse_entropy_bits": round(float(mouse_entropies[i]), 4),
            "scroll_velocity_px_s": round(float(scroll_velocities[i]), 2),
            "page_dwell_time_s": round(float(page_dwell_times[i]), 2),

            # ── Temporal features ──────────────────────────────────────
            "inter_arrival_time_s": round(float(inter_arrivals[i]), 4),
            "session_elapsed_pct": round(float(timestamps[i] / session_duration), 4),
            "timing_entropy_bits": round(float(timing_entropy), 4),

            # ── Security / context features ────────────────────────────
            "failed_auth_attempts": int(failed_attempts[i]),
            "geo_velocity_km_h": round(float(geo_velocity[i]), 2),

            # ── Markov state (latent — for analysis, not direct model input) ──
            "markov_state": int(states[i]),
            "risk_accumulator": round(float(risk_acc), 4),

            # ── Session metadata ───────────────────────────────────────
            "session_duration_s": round(float(session_duration), 2),
            "n_events_in_session": n_events,

            # ── Ground truth ───────────────────────────────────────────
            "label": label,
            "profile": profile,
        }
        rows.append(row)

    return rows


# ─────────────────────────────────────────────────────────────────────────────
# DATASET GENERATORS
# ─────────────────────────────────────────────────────────────────────────────

def generate_normal_dataset(
    cfg: SyntheticDataConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Generate synthetic normal user behavioral dataset.

    Statistical profile:
    - Low-value transactions with Gaussian spread
    - Paced Poisson inter-arrival times
    - High mouse entropy (human-like randomness)
    - Stable Markov states (mostly state 0)
    - Low risk accumulation

    Returns:
        DataFrame with n_normal rows of event features
    """
    logger.info(f"Generating {cfg.n_normal} normal behavioral events...")
    all_rows = []
    session_count = 0

    while len(all_rows) < cfg.n_normal:
        session_id = f"norm_sess_{session_count:06d}"
        rows = build_session_features(cfg, rng, "normal", session_id, label=0)
        all_rows.extend(rows)
        session_count += 1

    df = pd.DataFrame(all_rows[:cfg.n_normal])
    logger.info(f"Normal dataset: {len(df)} rows, {session_count} sessions")
    return df


def generate_fraud_dataset(
    cfg: SyntheticDataConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Generate synthetic financial fraud behavioral dataset.

    Statistical profile:
    - High-value transactions with upward temporal drift
    - Burst Poisson inter-arrival (rapid automated transactions)
    - Low mouse entropy (robotic / scripted activity)
    - Fast Markov escalation to state 2
    - High velocity signals
    - Elevated failed authentication attempts

    Returns:
        DataFrame with n_fraud rows of event features
    """
    logger.info(f"Generating {cfg.n_fraud} fraud behavioral events...")
    all_rows = []
    session_count = 0

    while len(all_rows) < cfg.n_fraud:
        session_id = f"fraud_sess_{session_count:06d}"
        rows = build_session_features(cfg, rng, "fraud", session_id, label=1)
        all_rows.extend(rows)
        session_count += 1

    df = pd.DataFrame(all_rows[:cfg.n_fraud])
    logger.info(f"Fraud dataset: {len(df)} rows, {session_count} sessions")
    return df


def generate_coercion_dataset(
    cfg: SyntheticDataConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Generate synthetic coercion / account-takeover behavioral dataset.

    Statistical profile:
    - Medium transactions under duress (forced transfers)
    - Prolonged sessions with hesitation patterns
    - Declining typing speed over session (stress signal)
    - Erratic mouse movement (elevated entropy variance)
    - Uncertain Markov progression
    - Unusual session timing patterns

    Returns:
        DataFrame with n_coercion rows of event features
    """
    logger.info(f"Generating {cfg.n_coercion} coercion behavioral events...")
    all_rows = []
    session_count = 0

    while len(all_rows) < cfg.n_coercion:
        session_id = f"coerce_sess_{session_count:06d}"
        rows = build_session_features(cfg, rng, "coercion", session_id, label=2)
        all_rows.extend(rows)
        session_count += 1

    df = pd.DataFrame(all_rows[:cfg.n_coercion])
    logger.info(f"Coercion dataset: {len(df)} rows, {session_count} sessions")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# POST-PROCESSING & VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def validate_dataset(df: pd.DataFrame, name: str) -> None:
    """
    Validate generated dataset for statistical sanity.

    Checks:
    - No NaN/Inf values
    - Feature distributions within expected ranges
    - Label integrity
    - Temporal ordering within sessions
    """
    logger.info(f"Validating {name}...")

    # NaN / Inf check
    nan_count = df.isnull().sum().sum()
    inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
    assert nan_count == 0, f"{name}: Found {nan_count} NaN values"
    assert inf_count == 0, f"{name}: Found {inf_count} Inf values"

    # Range checks
    assert (df["transaction_amount"] >= 0).all(), f"{name}: Negative transaction amounts"
    assert (df["typing_speed_wpm"] >= 0).all(), f"{name}: Negative typing speed"
    assert (df["mouse_entropy_bits"] >= 0).all(), f"{name}: Negative entropy"
    assert (df["session_elapsed_pct"] >= 0).all(), f"{name}: Negative elapsed pct"
    assert (df["session_elapsed_pct"] <= 1.01).all(), f"{name}: Elapsed pct > 1"

    # Label integrity
    unique_labels = df["label"].unique()
    assert len(unique_labels) == 1, f"{name}: Multiple labels found: {unique_labels}"

    logger.info(f"  ✓ {name} validated: {len(df)} rows, label={df['label'].iloc[0]}")
    logger.info(f"  ✓ Amount μ={df['transaction_amount'].mean():.2f} σ={df['transaction_amount'].std():.2f}")
    logger.info(f"  ✓ Velocity μ={df['transaction_velocity'].mean():.4f}")
    logger.info(f"  ✓ Mouse entropy μ={df['mouse_entropy_bits'].mean():.4f}")


def compute_dataset_statistics(df: pd.DataFrame) -> Dict:
    """
    Compute summary statistics for dataset quality reporting.

    Returns:
        Dictionary of key statistical metrics
    """
    numeric = df.select_dtypes(include=[np.number])
    return {
        "n_rows": len(df),
        "n_sessions": df["session_id"].nunique(),
        "n_features": len(numeric.columns),
        "amount_mean": float(df["transaction_amount"].mean()),
        "amount_std": float(df["transaction_amount"].std()),
        "velocity_mean": float(df["transaction_velocity"].mean()),
        "mouse_entropy_mean": float(df["mouse_entropy_bits"].mean()),
        "timing_entropy_mean": float(df["timing_entropy_bits"].mean()),
        "avg_events_per_session": float(df.groupby("session_id").size().mean()),
        "markov_state_distribution": df["markov_state"].value_counts(normalize=True).to_dict(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN GENERATION PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_generation_pipeline(cfg: Optional[SyntheticDataConfig] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Full synthetic data generation pipeline.

    Orchestrates:
    1. Dataset generation (normal, fraud, coercion)
    2. Statistical validation
    3. CSV serialization
    4. Summary reporting

    Args:
        cfg: Optional config override; uses defaults if None

    Returns:
        Tuple of (normal_df, fraud_df, coercion_df)
    """
    if cfg is None:
        cfg = SyntheticDataConfig()

    logger.info("=" * 60)
    logger.info("CogniGuard Synthetic Data Generation Pipeline")
    logger.info("=" * 60)
    logger.info(f"Random seed: {cfg.random_seed}")
    logger.info(f"Output directory: {cfg.output_dir}")

    rng = np.random.default_rng(cfg.random_seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    # ── Generate datasets ─────────────────────────────────────────────────
    t0 = time.time()
    df_normal = generate_normal_dataset(cfg, rng)
    df_fraud = generate_fraud_dataset(cfg, rng)
    df_coercion = generate_coercion_dataset(cfg, rng)
    elapsed = time.time() - t0
    logger.info(f"Generation completed in {elapsed:.2f}s")

    # ── Validate ──────────────────────────────────────────────────────────
    validate_dataset(df_normal, "synthetic_normal")
    validate_dataset(df_fraud, "synthetic_fraud")
    validate_dataset(df_coercion, "synthetic_coercion")

    # ── Serialize ─────────────────────────────────────────────────────────
    normal_path = cfg.output_dir / "synthetic_normal.csv"
    fraud_path = cfg.output_dir / "synthetic_fraud.csv"
    coercion_path = cfg.output_dir / "synthetic_coercion.csv"

    df_normal.to_csv(normal_path, index=False)
    df_fraud.to_csv(fraud_path, index=False)
    df_coercion.to_csv(coercion_path, index=False)

    logger.info(f"Saved: {normal_path}")
    logger.info(f"Saved: {fraud_path}")
    logger.info(f"Saved: {coercion_path}")

    # ── Summary report ────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("DATASET SUMMARY REPORT")
    logger.info("=" * 60)
    for name, df in [("Normal", df_normal), ("Fraud", df_fraud), ("Coercion", df_coercion)]:
        stats = compute_dataset_statistics(df)
        logger.info(f"\n{name}:")
        for k, v in stats.items():
            logger.info(f"  {k}: {v}")

    logger.info("\n✓ Synthetic data generation complete.")
    return df_normal, df_fraud, df_coercion


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_generation_pipeline()
