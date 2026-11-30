"""Prior-predictive simulation generator with separate parameter and noise counts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from cosmic_black_swan.physics import binary_eclipse_model, white_dwarf_radius_solar, zeeman_triplet_spectrum


def _draw_prior(family: str, count: int, rng: np.random.Generator) -> pd.DataFrame:
    if family == "binary":
        return pd.DataFrame(
            {
                "period_days": np.exp(rng.uniform(np.log(0.1), np.log(13.0), count)),
                "phase": rng.uniform(0.0, 1.0, count),
                "depth_primary": rng.uniform(0.002, 0.45, count),
                "depth_ratio": rng.uniform(0.0, 1.0, count),
                "duration_fraction": rng.uniform(0.005, 0.12, count),
                "ellipsoidal_amplitude": rng.uniform(0.0, 0.02, count),
                "reflection_amplitude": rng.uniform(-0.01, 0.01, count),
                "noise_sigma": np.exp(rng.uniform(np.log(1e-4), np.log(0.03), count)),
            }
        )
    if family == "white_dwarf":
        mass = rng.uniform(0.15, 1.35, count)
        radius = white_dwarf_radius_solar(mass)
        fractional_error = rng.uniform(0.02, 0.15, count)
        return pd.DataFrame(
            {
                "mass_solar": mass,
                "radius_true_solar": radius,
                "radius_error_solar": radius * fractional_error,
            }
        )
    if family == "zeeman":
        return pd.DataFrame(
            {
                "field_gauss": rng.uniform(0.0, 20_000.0, count),
                "radial_velocity_km_s": rng.uniform(-250.0, 250.0, count),
                "line_depth": rng.uniform(0.1, 0.85, count),
                "line_sigma_angstrom": rng.uniform(0.25, 1.5, count),
                "noise_sigma": np.exp(rng.uniform(np.log(5e-4), np.log(0.04), count)),
            }
        )
    raise ValueError("family must be one of: binary, white_dwarf, zeeman")


def simulate_prior_predictive(
    output_dir: Path,
    family: str,
    parameter_draws: int = 100_000,
    noise_realizations: int = 1,
    seed: int = 42,
    chunk_size: int = 512,
    sequence_length: int = 1297,
) -> dict:
    """Generate observations from declared priors, streaming arrays to avoid high RAM use."""
    if parameter_draws < 1 or noise_realizations < 1 or chunk_size < 1:
        raise ValueError("parameter_draws, noise_realizations, and chunk_size must be positive")
    if sequence_length < 32:
        raise ValueError("sequence_length must be at least 32")
    output_dir = output_dir.expanduser().resolve() / family
    output_dir.mkdir(parents=True, exist_ok=True)
    output_files = [output_dir / "observations.npy", output_dir / "parameters.csv", output_dir / "simulation_metadata.json"]
    if any(path.exists() for path in output_files):
        raise FileExistsError(
            f"Simulation output already exists in {output_dir}. Choose a new data root or move the old run before starting; "
            "this generator does not append or resume partially written simulations."
        )
    total = parameter_draws * noise_realizations
    seed_sequence = np.random.SeedSequence(seed)
    prior_rng, noise_rng = [np.random.default_rng(child) for child in seed_sequence.spawn(2)]

    if family == "binary":
        axis = np.linspace(0.0, 27.0, sequence_length, dtype=np.float64)
        axis_name = "time_days"
    elif family == "zeeman":
        axis = np.linspace(6500.0, 6625.0, sequence_length, dtype=np.float64)
        axis_name = "wavelength_angstrom"
    else:
        axis = np.asarray([0.0, 1.0], dtype=np.float64)
        axis_name = "observed_radius_solar, radius_uncertainty_solar"
    binary_resolution = None
    if family == "binary":
        sample_interval = float(axis[1] - axis[0])
        binary_resolution = {
            "sample_interval_days": sample_interval,
            "event_width_in_samples": np.empty(parameter_draws, dtype=np.float32),
            "expected_primary_eclipse_samples_over_baseline": np.empty(parameter_draws, dtype=np.float32),
            "period_in_samples": np.empty(parameter_draws, dtype=np.float32),
        }
    zeeman_resolution = None
    zeeman_sampling = None
    if family == "zeeman":
        zeeman_resolution = np.empty(parameter_draws, dtype=np.float32)
        zeeman_sampling = np.empty(parameter_draws, dtype=np.float32)
    observation_length = 2 if family == "white_dwarf" else sequence_length
    observations = np.lib.format.open_memmap(
        output_dir / "observations.npy", mode="w+", dtype=np.float32, shape=(total, observation_length)
    )
    parameters_path = output_dir / "parameters.csv"
    next_record = 0
    first = True
    for start in range(0, parameter_draws, chunk_size):
        count = min(chunk_size, parameter_draws - start)
        params = _draw_prior(family, count, prior_rng)
        if binary_resolution is not None:
            period = params["period_days"].to_numpy()
            duration_fraction = params["duration_fraction"].to_numpy()
            binary_resolution["event_width_in_samples"][start : start + count] = (
                period * duration_fraction / sample_interval
            )
            binary_resolution["expected_primary_eclipse_samples_over_baseline"][start : start + count] = (
                27.0 * duration_fraction / sample_interval
            )
            binary_resolution["period_in_samples"][start : start + count] = period / sample_interval
        if zeeman_resolution is not None:
            shifted_center = 6562.8 * (1.0 + params["radial_velocity_km_s"].to_numpy() / 299_792.458)
            splitting = 4.67e-13 * shifted_center**2 * params["field_gauss"].to_numpy()
            zeeman_resolution[start : start + count] = splitting / params["line_sigma_angstrom"].to_numpy()
            zeeman_sampling[start : start + count] = params["line_sigma_angstrom"].to_numpy() / (axis[1] - axis[0])
        expanded = params.loc[params.index.repeat(noise_realizations)].reset_index(drop=True)
        records = len(expanded)
        if family == "binary":
            signals = np.empty((count, sequence_length), dtype=np.float32)
            for row_index, row in enumerate(params.itertuples(index=False)):
                signals[row_index] = binary_eclipse_model(
                    axis,
                    row.period_days,
                    row.phase,
                    row.depth_primary,
                    row.depth_ratio,
                    row.duration_fraction,
                    row.ellipsoidal_amplitude,
                    row.reflection_amplitude,
                )
            signals = np.repeat(signals, noise_realizations, axis=0)
            noise = noise_rng.normal(size=signals.shape) * np.repeat(params["noise_sigma"].to_numpy(), noise_realizations)[:, None]
            observations[next_record : next_record + records] = signals + noise
        elif family == "white_dwarf":
            true_radius = np.repeat(params["radius_true_solar"].to_numpy(), noise_realizations)
            error = np.repeat(params["radius_error_solar"].to_numpy(), noise_realizations)
            observed_radius = true_radius + noise_rng.normal(size=records) * error
            observations[next_record : next_record + records, 0] = observed_radius
            observations[next_record : next_record + records, 1] = error
        else:
            signals = np.empty((count, sequence_length), dtype=np.float32)
            for row_index, row in enumerate(params.itertuples(index=False)):
                signals[row_index] = zeeman_triplet_spectrum(
                    axis,
                    magnetic_field_gauss=row.field_gauss,
                    radial_velocity_km_s=row.radial_velocity_km_s,
                    line_depth=row.line_depth,
                    line_sigma_angstrom=row.line_sigma_angstrom,
                )
            signals = np.repeat(signals, noise_realizations, axis=0)
            noise = noise_rng.normal(size=signals.shape) * np.repeat(params["noise_sigma"].to_numpy(), noise_realizations)[:, None]
            observations[next_record : next_record + records] = signals + noise

        expanded.insert(0, "noise_realization_id", np.tile(np.arange(noise_realizations), count))
        expanded.insert(0, "parameter_id", np.repeat(np.arange(start, start + count), noise_realizations))
        expanded.to_csv(parameters_path, mode="a", header=first, index=False)
        first = False
        next_record += records

    del observations
    axis_path = None
    if family != "white_dwarf":
        axis_path = output_dir / f"{axis_name}.npy"
        np.save(axis_path, axis, allow_pickle=False)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "family": family,
        "parameter_draws_unique": int(parameter_draws),
        "noise_realizations_per_draw": int(noise_realizations),
        "simulated_observation_count": int(total),
        "seed": int(seed),
        "prior_sampling": "independent random draws from the declared family-specific training priors",
        "boundary_stress_cases": "not included; generate and report separately from posterior-training draws",
        "observation_axis": axis_name,
        "observation_shape": [int(total), int(observation_length)],
        "sequence_length": int(sequence_length),
        "input_representation": {
            "binary": "relative-flux simulation sampled uniformly over a 27-day baseline; the default 1297 points approximate 30-minute cadence",
            "white_dwarf": "observed radius and radius uncertainty in solar units",
            "zeeman": "normalized synthetic spectrum on a uniform Angstrom grid",
        }[family],
        "files": ["parameters.csv", "observations.npy"] + ([axis_path.name] if axis_path else []),
        "observation_columns": ["observed_radius_solar", "radius_uncertainty_solar"] if family == "white_dwarf" else None,
        "notes": {
            "binary": "trapezoidal eclipses plus low-amplitude orbital modulation; pedagogical generative model",
            "white_dwarf": "zero-temperature Nauenberg mass-radius approximation with noisy radius measurements",
            "zeeman": "weak-field unpolarized triplet toy spectrum; requires actual spectroscopic input for real inference",
        }.get(family, ""),
    }
    if binary_resolution is not None:
        event_width = binary_resolution["event_width_in_samples"]
        total_event_samples = binary_resolution["expected_primary_eclipse_samples_over_baseline"]
        period_samples = binary_resolution["period_in_samples"]
        metadata["sampling_diagnostics"] = {
            "criterion": "A resolved draw has at least two samples per eclipse, at least five expected primary-eclipse samples over the observing baseline, and two samples per orbital period.",
            "sample_interval_days": binary_resolution["sample_interval_days"],
            "median_samples_per_single_eclipse": float(np.median(event_width)),
            "fraction_single_eclipse_at_least_two_samples": float(np.mean(event_width >= 2.0)),
            "median_primary_eclipse_samples_over_baseline": float(np.median(total_event_samples)),
            "fraction_expected_primary_eclipse_samples_at_least_five": float(np.mean(total_event_samples >= 5.0)),
            "fraction_periods_at_least_two_samples": float(np.mean(period_samples >= 2.0)),
            "fraction_meeting_all_sampling_criteria": float(
                np.mean((event_width >= 2.0) & (total_event_samples >= 5.0) & (period_samples >= 2.0))
            ),
            "parameter_draws_assessed": int(parameter_draws),
        }
    if zeeman_resolution is not None:
        metadata["spectral_resolution_diagnostics"] = {
            "criterion": "Weak-field component displacement divided by intrinsic Gaussian line sigma; values below one indicate blended components in this toy line model.",
            "median_splitting_to_line_sigma": float(np.median(zeeman_resolution)),
            "fraction_splitting_below_line_sigma": float(np.mean(zeeman_resolution < 1.0)),
            "wavelength_grid_spacing_angstrom": float(axis[1] - axis[0]),
            "median_samples_per_intrinsic_line_sigma": float(np.median(zeeman_sampling)),
            "instrumental_line_spread_function_included": False,
            "parameter_draws_assessed": int(parameter_draws),
        }
    metadata_path = output_dir / "simulation_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"simulation_directory": str(output_dir), **metadata}
