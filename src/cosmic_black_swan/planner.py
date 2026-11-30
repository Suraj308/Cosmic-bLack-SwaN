"""Posterior-particle Expected Information Gain for prospective binary-star observations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cosmic_black_swan.physics import binary_eclipse_model


def _predict_particles(time, particles: pd.DataFrame) -> np.ndarray:
    predictions = np.empty((len(particles), len(time)), dtype=np.float64)
    for index, row in enumerate(particles.itertuples(index=False)):
        predictions[index] = binary_eclipse_model(
            time,
            row.period_days,
            row.phase,
            row.depth_primary,
            row.depth_ratio,
            row.duration_fraction,
            getattr(row, "ellipsoidal_amplitude", 0.0),
            getattr(row, "reflection_amplitude", 0.0),
        )
    return predictions


def expected_information_gain(
    particles: pd.DataFrame,
    actions: pd.DataFrame,
    predictive_draws: int = 128,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimate E[KL(p(theta|new data, action) || p(theta))] in nats by particle reweighting."""
    required_particles = {"period_days", "phase", "depth_primary", "depth_ratio", "duration_fraction"}
    required_actions = {"action_id", "start_time_days", "duration_days", "cadence_days", "photometric_noise"}
    if not required_particles.issubset(particles.columns):
        raise ValueError(f"Posterior particles must contain {sorted(required_particles)}")
    if not required_actions.issubset(actions.columns):
        raise ValueError(f"Actions must contain {sorted(required_actions)}")
    if len(particles) < 50 or predictive_draws < 1:
        raise ValueError("Use at least 50 posterior particles and one predictive draw")
    if actions.empty:
        raise ValueError("Provide at least one observing action")
    rng = np.random.default_rng(seed)
    result = []
    particle_ceiling = float(np.log(len(particles)))
    for action in actions.itertuples(index=False):
        duration = float(action.duration_days)
        start_time = float(action.start_time_days)
        cadence = float(action.cadence_days)
        noise = float(action.photometric_noise)
        if duration <= 0 or cadence <= 0 or noise <= 0:
            raise ValueError("Action duration, cadence, and noise must be positive")
        time = np.arange(start_time, start_time + duration + cadence * 0.5, cadence)
        predictions = _predict_particles(time, particles)
        information = []
        for _ in range(predictive_draws):
            truth_index = int(rng.integers(0, len(particles)))
            observation = predictions[truth_index] + rng.normal(0.0, noise, len(time))
            residual = (observation[None, :] - predictions) / noise
            log_likelihood = -0.5 * np.square(residual).sum(axis=1)
            log_likelihood -= log_likelihood.max()
            weights = np.exp(log_likelihood)
            weights /= weights.sum() + 1e-300
            nonzero = weights > 0
            information.append(float(np.sum(weights[nonzero] * np.log(weights[nonzero] * len(particles)))))
        result.append(
            {
                "action_id": str(action.action_id),
                "duration_days": duration,
                "start_time_days": start_time,
                "cadence_days": cadence,
                "photometric_noise": noise,
                "expected_information_gain_nats": float(np.mean(information)),
                "monte_carlo_standard_error_nats": float(np.std(information, ddof=1) / np.sqrt(len(information))) if len(information) > 1 else 0.0,
                "particle_entropy_ceiling_nats": particle_ceiling,
                "near_particle_ceiling": bool(float(np.mean(information)) >= 0.98 * particle_ceiling),
                "predictive_draws": predictive_draws,
                "particle_count": int(len(particles)),
            }
        )
    return pd.DataFrame(result).sort_values("expected_information_gain_nats", ascending=False)


def plan_from_files(particles_path: Path, actions_path: Path, output_path: Path, predictive_draws: int = 128, seed: int = 42) -> dict:
    particles_path = particles_path.expanduser().resolve()
    actions_path = actions_path.expanduser().resolve()
    if particles_path.suffix.lower() == ".npz":
        with np.load(particles_path) as archive:
            particles = pd.DataFrame({key: archive[key].reshape(-1) for key in archive.files})
    else:
        particles = pd.read_csv(particles_path)
    actions = pd.read_csv(actions_path)
    scores = expected_information_gain(particles, actions, predictive_draws=predictive_draws, seed=seed)
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_path, index=False)
    selected = scores.iloc[0]
    saturated = bool(selected["near_particle_ceiling"])
    result = {
        "particle_source": str(particles_path),
        "actions_source": str(actions_path),
        "output": str(output_path),
        "selected_action": None if saturated else str(selected["action_id"]),
        "selected_eig_nats": float(selected["expected_information_gain_nats"]),
        "selection_status": "particle_ceiling_saturation; increase posterior particles and rerun" if saturated else "ranked_under_current_particle_approximation",
        "interpretation": "model-based prospective utility under the supplied posterior particles, Gaussian noise model, and action table; empirical planner benefit remains to be evaluated",
    }
    output_path.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
