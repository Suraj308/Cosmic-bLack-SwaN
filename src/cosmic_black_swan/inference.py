"""NumPyro NUTS models for three distinct data modalities."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def _binary_model(time, flux_error):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    period = numpyro.sample("period_days", dist.LogUniform(0.1, 13.0))
    phase = numpyro.sample("phase", dist.Uniform(0.0, 1.0))
    depth = numpyro.sample("depth_primary", dist.Uniform(0.002, 0.45))
    depth_ratio = numpyro.sample("depth_ratio", dist.Uniform(0.0, 1.0))
    duration_fraction = numpyro.sample("duration_fraction", dist.Uniform(0.005, 0.12))
    ellipsoidal = numpyro.sample("ellipsoidal_amplitude", dist.Uniform(0.0, 0.02))
    reflection = numpyro.sample("reflection_amplitude", dist.Uniform(-0.01, 0.01))
    extra_noise = numpyro.sample("extra_noise", dist.LogUniform(1e-4, 0.03))
    orbital_phase = jnp.mod((time / period) - phase + 0.5, 1.0) - 0.5
    secondary_phase = jnp.mod(orbital_phase, 1.0) - 0.5
    half_width = jnp.maximum(duration_fraction / 2.0, 1e-6)
    ingress = jnp.maximum(half_width * 0.18, 1e-6)
    primary = jnp.clip((half_width + ingress - jnp.abs(orbital_phase)) / (2.0 * ingress), 0.0, 1.0)
    secondary = jnp.clip((half_width + ingress - jnp.abs(secondary_phase)) / (2.0 * ingress), 0.0, 1.0)
    prediction = 1.0 - depth * primary - depth * depth_ratio * secondary
    prediction += ellipsoidal * jnp.cos(4.0 * jnp.pi * orbital_phase)
    prediction += reflection * jnp.cos(2.0 * jnp.pi * orbital_phase)
    sigma = jnp.sqrt(flux_error**2 + extra_noise**2)
    return prediction, sigma


def _white_dwarf_model(radius_observed, radius_error):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    mass = numpyro.sample("mass_solar", dist.Uniform(0.15, 1.35))
    m_ch = 1.44
    term = (m_ch / mass) ** (2.0 / 3.0) - (mass / m_ch) ** (2.0 / 3.0)
    radius_model = 0.0112 * jnp.sqrt(jnp.maximum(term, 1e-8))
    intrinsic_scatter = numpyro.sample("intrinsic_scatter_solar", dist.HalfNormal(0.002))
    sigma = jnp.sqrt(radius_error**2 + intrinsic_scatter**2)
    numpyro.sample("observed_radius_solar", dist.Normal(radius_model, sigma), obs=radius_observed)


def _zeeman_model(wavelength, observed_flux, flux_error, field_max_gauss: float):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    center = numpyro.sample("line_center_angstrom", dist.Uniform(float(wavelength.min()), float(wavelength.max())))
    field = numpyro.sample("field_gauss", dist.Uniform(0.0, float(field_max_gauss)))
    velocity = numpyro.sample("radial_velocity_km_s", dist.Uniform(-250.0, 250.0))
    depth = numpyro.sample("line_depth", dist.Uniform(0.1, 0.85))
    width = numpyro.sample("line_sigma_angstrom", dist.Uniform(0.25, 1.5))
    continuum = numpyro.sample("continuum_offset", dist.Normal(0.0, 0.03))
    intrinsic_noise = numpyro.sample("intrinsic_noise", dist.LogUniform(5e-4, 0.04))
    shifted_center = center * (1.0 + velocity / 299792.458)
    delta = 4.67e-13 * shifted_center**2 * field
    sigma = jnp.maximum(width, 1e-4)
    pi = jnp.exp(-0.5 * ((wavelength - shifted_center) / sigma) ** 2)
    blue = jnp.exp(-0.5 * ((wavelength - (shifted_center - delta)) / sigma) ** 2)
    red = jnp.exp(-0.5 * ((wavelength - (shifted_center + delta)) / sigma) ** 2)
    prediction = 1.0 + continuum - depth * (pi + blue + red) / 3.0
    total_error = jnp.sqrt(flux_error**2 + intrinsic_noise**2)
    numpyro.sample("observed_spectrum", dist.Normal(prediction, total_error), obs=observed_flux)


def _binary_period_initialization(time: np.ndarray, flux: np.ndarray, errors: np.ndarray) -> dict:
    from astropy.timeseries import BoxLeastSquares

    baseline = float(np.ptp(time))
    maximum_period = min(13.0, baseline / 2.0)
    if maximum_period <= 0.1:
        raise ValueError("Binary period search requires a time baseline longer than 0.2 days")
    durations = np.geomspace(0.005, min(1.5, maximum_period * 0.12), 16)
    search = BoxLeastSquares(time, flux, dy=errors).autopower(
        duration=durations,
        objective="snr",
        minimum_period=0.1,
        maximum_period=maximum_period,
        frequency_factor=20.0,
    )
    finite_power = np.isfinite(search.power)
    if not finite_power.any():
        raise ValueError("Box Least Squares did not produce a finite period estimate")
    best = int(np.nanargmax(search.power))
    period = float(search.period[best])
    phase = float(np.mod(search.transit_time[best] / period, 1.0))
    depth = float(search.depth[best])
    duration_fraction = float(search.duration[best] / period)
    return {
        "period_days": float(np.clip(period, 0.1, 13.0)),
        "phase": phase,
        "depth_primary": float(np.clip(depth, 0.002, 0.45)),
        "depth_ratio": 0.5,
        "duration_fraction": float(np.clip(duration_fraction, 0.005, 0.12)),
        "ellipsoidal_amplitude": 0.005,
        "reflection_amplitude": 0.0,
        "extra_noise": float(np.clip(np.median(errors), 1e-4, 0.03)),
    }


def run_numpyro_nuts(
    family: str,
    input_path: Path,
    output_dir: Path,
    warmup: int = 1000,
    samples: int = 1500,
    chains: int = 4,
    seed: int = 42,
    field_max_gauss: float = 20_000.0,
) -> dict:
    """Run posterior sampling for an explicitly matched physical-data family."""
    try:
        import jax.numpy as jnp
        import numpyro
        from numpyro.diagnostics import summary
        from numpyro.infer import MCMC, NUTS
        from numpyro.infer.initialization import init_to_value
    except ImportError as exc:
        raise RuntimeError("Install the physics dependencies with `pip install -e '.[physics]'`") from exc
    if warmup < 1 or samples < 1 or chains < 1:
        raise ValueError("warmup, samples, and chains must be positive")
    input_path = input_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve() / family
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(input_path)

    if family == "binary":
        required = {"time_days", "flux", "flux_err"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Binary input CSV requires columns {sorted(required)}")
        time = frame["time_days"].to_numpy(dtype=np.float64)
        flux = frame["flux"].to_numpy(dtype=np.float64)
        errors = frame["flux_err"].to_numpy(dtype=np.float64)
        valid = np.isfinite(time) & np.isfinite(flux) & np.isfinite(errors) & (errors > 0)
        time, flux, errors = time[valid], flux[valid], errors[valid]
        order = np.argsort(time)
        time, flux, errors = time[order], flux[order], errors[order]
        if len(time) < 32 or np.median(flux) <= 0:
            raise ValueError("Binary fit requires at least 32 valid samples and positive median flux")
        median = float(np.median(flux))
        observed = flux / median
        errors = errors / median
        time_origin_days = float(time[0])
        time = time - time_origin_days
        arrays = (jnp.asarray(time), jnp.asarray(errors))
        binary_initial_values = _binary_period_initialization(time, observed, errors)

        def model():
            prediction, sigma = _binary_model(*arrays)
            numpyro.sample("flux", numpyro.distributions.Normal(prediction, sigma), obs=jnp.asarray(observed))

    elif family == "white_dwarf":
        required = {"radius_solar", "radius_error_solar"}
        if not required.issubset(frame.columns):
            raise ValueError(f"White-dwarf input CSV requires columns {sorted(required)}")
        values = frame[["radius_solar", "radius_error_solar"]].to_numpy(dtype=np.float64)
        if len(values) != 1 or not np.isfinite(values).all() or (values[:, 1] <= 0).any():
            raise ValueError("Provide exactly one finite radius measurement with positive uncertainty")
        radius_observed, radius_error = jnp.asarray(values[0, 0]), jnp.asarray(values[0, 1])

        def model():
            _white_dwarf_model(radius_observed, radius_error)

    elif family == "zeeman":
        required = {"wavelength_angstrom", "normalized_flux", "flux_err"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Zeeman input CSV requires columns {sorted(required)}")
        wave = frame["wavelength_angstrom"].to_numpy(dtype=np.float64)
        observed = frame["normalized_flux"].to_numpy(dtype=np.float64)
        errors = frame["flux_err"].to_numpy(dtype=np.float64)
        valid = np.isfinite(wave) & np.isfinite(observed) & np.isfinite(errors) & (errors > 0)
        wave, observed, errors = wave[valid], observed[valid], errors[valid]
        order = np.argsort(wave)
        wave, observed, errors = wave[order], observed[order], errors[order]
        if len(wave) < 32 or field_max_gauss <= 0:
            raise ValueError("Zeeman fit requires 32+ spectral samples and a positive field prior maximum")
        wave_j, flux_j, error_j = map(jnp.asarray, (wave, observed, errors))

        def model():
            _zeeman_model(wave_j, flux_j, error_j, field_max_gauss)

    else:
        raise ValueError("family must be one of: binary, white_dwarf, zeeman")

    kernel_options = {"target_accept_prob": 0.9, "max_tree_depth": 10}
    if family == "binary":
        kernel_options["init_strategy"] = init_to_value(values=binary_initial_values)
    kernel = NUTS(model, **kernel_options)
    sampler = MCMC(kernel, num_warmup=warmup, num_samples=samples, num_chains=chains, progress_bar=True)
    from jax import random

    sampler.run(random.PRNGKey(seed))
    grouped_samples = sampler.get_samples(group_by_chain=True)
    flat_samples = sampler.get_samples(group_by_chain=False)
    np.savez_compressed(output_dir / "nuts_posterior_samples.npz", **{key: np.asarray(value) for key, value in flat_samples.items()})
    diagnostics = summary(grouped_samples, group_by_chain=True)
    posterior_summary = {}
    for name, stats in diagnostics.items():
        posterior_summary[name] = {
            key: float(np.asarray(value))
            for key, value in stats.items()
            if np.asarray(value).ndim == 0
        }
    rhat_values = [
        values["r_hat"] for values in posterior_summary.values()
        if "r_hat" in values and np.isfinite(values["r_hat"])
    ]
    ess_values = [
        values["n_eff"] for values in posterior_summary.values()
        if "n_eff" in values and np.isfinite(values["n_eff"])
    ]
    extra_fields = sampler.get_extra_fields(group_by_chain=True)
    divergence_count = int(np.asarray(extra_fields.get("diverging", [])).sum())
    max_rhat = float(max(rhat_values)) if rhat_values else None
    min_ess = float(min(ess_values)) if ess_values else None
    converged = (
        max_rhat is not None
        and max_rhat <= 1.01
        and min_ess is not None
        and min_ess >= 400
        and divergence_count == 0
    )
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "family": family,
        "input_file": str(input_path),
        "warmup": warmup,
        "samples_per_chain": samples,
        "chains": chains,
        "seed": seed,
        "field_max_gauss": field_max_gauss if family == "zeeman" else None,
        "binary_bls_initialization": binary_initial_values if family == "binary" else None,
        "binary_time_origin_days": time_origin_days if family == "binary" else None,
        "posterior_summary": posterior_summary,
        "sampling_diagnostics": {
            "max_finite_r_hat": max_rhat,
            "min_finite_effective_sample_size": min_ess,
            "divergences": divergence_count,
            "thresholds": {"max_r_hat": 1.01, "min_effective_sample_size": 400, "divergences": 0},
            "status": "passes_basic_thresholds" if converged else "needs_review",
            "note": "These thresholds do not establish mixing across distinct period or field modes; inspect traces and posterior predictive checks.",
        },
        "model_assumptions": {
            "binary": "one-sector trapezoidal eclipsing-binary approximation; priors match the binary simulator; Box Least Squares provides one warm start but does not guarantee exploration of alternate period modes",
            "white_dwarf": "zero-temperature Nauenberg relation; temperature/composition corrections and independent mass evidence are omitted",
            "zeeman": f"weak-field triplet toy model; sampled velocity, line-depth, line-width, and noise priors match the simulator ranges; the field prior is 0 to {field_max_gauss:g} G; line identity and instrumental line-spread function are omitted",
        }[family],
    }
    (output_dir / "nuts_run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
