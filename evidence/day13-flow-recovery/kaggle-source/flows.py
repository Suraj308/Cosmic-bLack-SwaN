"""Conditional RealNVP normalizing flow trained on prior-predictive simulations."""

from __future__ import annotations

import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PARAMETER_SPECS = {
    "binary": [
        ("period_days", 0.1, 13.0, "log"),
        ("phase", 0.0, 1.0, "linear"),
        ("depth_primary", 0.002, 0.45, "linear"),
        ("depth_ratio", 0.0, 1.0, "linear"),
        ("duration_fraction", 0.005, 0.12, "linear"),
        ("ellipsoidal_amplitude", 0.0, 0.02, "linear"),
        ("reflection_amplitude", -0.01, 0.01, "linear"),
        ("noise_sigma", 1e-4, 0.03, "log"),
    ],
    "zeeman": [
        ("field_gauss", 0.0, 20_000.0, "linear"),
        ("radial_velocity_km_s", -250.0, 250.0, "linear"),
        ("line_depth", 0.1, 0.85, "linear"),
        ("line_sigma_angstrom", 0.25, 1.5, "linear"),
        ("noise_sigma", 5e-4, 0.04, "log"),
    ],
}


def _to_unconstrained(values: np.ndarray, specs: list[tuple]) -> np.ndarray:
    transformed = []
    for index, (_, low, high, scale) in enumerate(specs):
        if scale == "log":
            low, high = np.log(low), np.log(high)
            value = np.log(np.maximum(values[:, index], np.exp(low)))
        else:
            value = values[:, index]
        unit = np.clip((value - low) / (high - low), 1e-5, 1.0 - 1e-5)
        transformed.append(np.log(unit) - np.log1p(-unit))
    return np.stack(transformed, axis=1).astype(np.float32)


def _from_unconstrained(values: np.ndarray, specs: list[tuple]) -> np.ndarray:
    unit = 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))
    physical = []
    for index, (_, low, high, scale) in enumerate(specs):
        if scale == "log":
            low, high = np.log(low), np.log(high)
        value = low + unit[:, :, index] * (high - low)
        physical.append(np.exp(value) if scale == "log" else value)
    return np.stack(physical, axis=-1)


def _conditional_realnvp_class(torch, nn):
    """Build the flow module after Torch has been imported by a public entry point."""

    class Coupling(nn.Module):
        def __init__(self, dimension: int, context_dimension: int, mask: np.ndarray):
            super().__init__()
            self.register_buffer("mask", torch.as_tensor(mask, dtype=torch.float32))
            self.network = nn.Sequential(
                nn.Linear(dimension + context_dimension, 256),
                nn.GELU(),
                nn.Linear(256, 256),
                nn.GELU(),
                nn.Linear(256, 2 * dimension),
            )

        def _parameters_for_transform(self, values, condition):
            mask = self.mask.expand_as(values)
            raw_shift, raw_scale = self.network(
                torch.cat((values * mask, condition), dim=-1)
            ).chunk(2, dim=-1)
            active = 1.0 - mask
            shift = raw_shift * active
            log_scale = 1.5 * torch.tanh(raw_scale / 1.5) * active
            return shift, log_scale

        def inverse(self, values, condition):
            shift, log_scale = self._parameters_for_transform(values, condition)
            active = 1.0 - self.mask
            transformed = values * self.mask + active * (
                (values - shift) * torch.exp(-log_scale)
            )
            return transformed, -log_scale.sum(dim=-1)

        def forward(self, values, condition):
            shift, log_scale = self._parameters_for_transform(values, condition)
            active = 1.0 - self.mask
            return values * self.mask + active * (values * torch.exp(log_scale) + shift)

    class ConditionalRealNVP(nn.Module):
        def __init__(self, dimension: int, context_dimension: int, layers: int = 8):
            super().__init__()
            if dimension < 1:
                raise ValueError("A RealNVP flow requires at least one target dimension")
            if context_dimension < 1:
                raise ValueError("The conditioning observation must have at least one value")
            if layers < 1:
                raise ValueError("The flow must contain at least one coupling layer")
            masks = [
                np.asarray([(index + layer) % 2 for index in range(dimension)], dtype=np.float32)
                for layer in range(layers)
            ]
            self.layers = nn.ModuleList(
                [Coupling(dimension, context_dimension, mask) for mask in masks]
            )

        def log_prob(self, values, condition):
            total_logdet = torch.zeros(values.shape[0], device=values.device)
            current = values
            for layer in reversed(self.layers):
                current, logdet = layer.inverse(current, condition)
                total_logdet = total_logdet + logdet
            log_base = -0.5 * (current.square() + math.log(2.0 * math.pi)).sum(dim=-1)
            return log_base + total_logdet

        def sample(self, base, condition):
            current = base
            for layer in self.layers:
                current = layer(current, condition)
            return current

    return ConditionalRealNVP


def train_conditional_flow(
    simulation_dir: Path,
    epochs: int = 60,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    seed: int = 42,
    eval_sources: int = 1000,
    posterior_samples: int = 256,
    early_stopping_patience: int = 8,
    output_dir: Path | None = None,
) -> dict:
    """Fit q(theta|simulated observation), early-stop on validation groups, and evaluate untouched test groups."""
    try:
        import torch
        from sklearn.model_selection import GroupShuffleSplit
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("Install Torch with `pip install -e '.[deep]'` to train the flow") from exc
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    if eval_sources < 1 or posterior_samples < 1 or early_stopping_patience < 1:
        raise ValueError("eval_sources, posterior_samples, and early_stopping_patience must be positive")
    simulation_dir = simulation_dir.expanduser().resolve()
    metadata_path = simulation_dir / "simulation_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing simulation metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    family = metadata.get("family")
    if family not in PARAMETER_SPECS:
        if family == "white_dwarf":
            raise ValueError("The one-parameter white-dwarf mass-radius model does not use a normalizing flow")
        raise ValueError(f"Unsupported simulation family in metadata: {family!r}")
    specs = PARAMETER_SPECS[family]
    parameters_path = simulation_dir / "parameters.csv"
    observations_path = simulation_dir / "observations.npy"
    if not parameters_path.exists() or not observations_path.exists():
        raise FileNotFoundError("Simulation directory needs parameters.csv and observations.npy")
    parameters = pd.read_csv(parameters_path)
    observations = np.load(observations_path, mmap_mode="r", allow_pickle=False)
    if len(parameters) != len(observations):
        raise ValueError("Simulation parameter table and observation matrix are misaligned")
    required_columns = {spec[0] for spec in specs} | {"parameter_id"}
    missing_columns = sorted(required_columns.difference(parameters.columns))
    if missing_columns:
        raise ValueError(f"Simulation parameter table is missing columns: {missing_columns}")
    if observations.ndim != 2 or not len(parameters):
        raise ValueError("Simulation observations must be a non-empty two-dimensional array")
    theta = parameters[[spec[0] for spec in specs]].to_numpy(dtype=np.float64)
    if not np.isfinite(theta).all() or not np.isfinite(observations).all():
        raise ValueError("Simulation parameters and observations must contain only finite values")
    target = _to_unconstrained(theta, specs)
    group_ids = parameters["parameter_id"].to_numpy()
    if np.unique(group_ids).size < 2:
        raise ValueError("At least two unique parameter draws are needed for a held-out split")
    outer_splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_indices, remaining_indices = next(outer_splitter.split(target, groups=group_ids))
    validation_test_splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1)
    validation_local, test_local = next(
        validation_test_splitter.split(
            target[remaining_indices], groups=group_ids[remaining_indices]
        )
    )
    validation_indices = remaining_indices[validation_local]
    test_indices = remaining_indices[test_local]

    context = np.asarray(observations, dtype=np.float32)
    context_mean = context[train_indices].mean(axis=0, keepdims=True)
    context_std = context[train_indices].std(axis=0, keepdims=True)
    context_std = np.where(context_std < 1e-6, 1.0, context_std)
    context = (context - context_mean) / context_std
    context = np.nan_to_num(context, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    context_dim = context.shape[1]
    ConditionalRealNVP = _conditional_realnvp_class(torch, nn)
    model = ConditionalRealNVP(target.shape[1], context_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    train_data = TensorDataset(torch.from_numpy(target[train_indices]), torch.from_numpy(context[train_indices]))
    loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, drop_last=False)
    validation_target = torch.from_numpy(target[validation_indices]).to(device)
    validation_context = torch.from_numpy(context[validation_indices]).to(device)

    history = []
    best_validation_nll = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    for epoch in range(epochs):
        model.train()
        losses = []
        for target_batch, context_batch in loader:
            target_batch = target_batch.to(device)
            context_batch = context_batch.to(device)
            loss = -model.log_prob(target_batch, context_batch).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            validation_nll = float(-model.log_prob(validation_target, validation_context).mean().cpu())
        history.append({"epoch": epoch + 1, "train_nll": float(np.mean(losses)), "validation_nll": validation_nll})
        if validation_nll < best_validation_nll - 1e-4:
            best_validation_nll = validation_nll
            best_epoch = epoch + 1
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= early_stopping_patience:
            break

    if best_state is None:
        raise RuntimeError("Flow training did not produce a finite validation checkpoint")
    model.load_state_dict(best_state)

    model.eval()
    unique_test_ids = np.unique(group_ids[test_indices])
    eval_count = min(eval_sources, len(unique_test_ids))
    chosen_ids = np.random.default_rng(seed + 17).choice(unique_test_ids, size=eval_count, replace=False)
    eval_global = np.asarray(
        [test_indices[np.flatnonzero(group_ids[test_indices] == item)[0]] for item in chosen_ids]
    )
    condition = torch.from_numpy(context[eval_global]).to(device)
    truth = theta[eval_global]
    with torch.no_grad():
        base = torch.randn(eval_count, posterior_samples, target.shape[1], device=device)
        tiled_context = condition[:, None, :].expand(-1, posterior_samples, -1).reshape(eval_count * posterior_samples, context_dim)
        raw_draws = model.sample(base.reshape(eval_count * posterior_samples, -1), tiled_context)
        unconstrained = raw_draws.cpu().numpy().reshape(eval_count, posterior_samples, -1)
    samples = _from_unconstrained(unconstrained, specs)
    coverage = {}
    for index, (name, lower, upper, _) in enumerate(specs):
        parameter_samples = samples[:, :, index]
        parameter_truth = truth[:, index]
        lower_50 = np.quantile(parameter_samples, 0.25, axis=1)
        upper_50 = np.quantile(parameter_samples, 0.75, axis=1)
        lower_90 = np.quantile(parameter_samples, 0.05, axis=1)
        upper_90 = np.quantile(parameter_samples, 0.95, axis=1)
        coverage[name] = {
            "interval_50_empirical_coverage": float(np.mean((parameter_truth >= lower_50) & (parameter_truth <= upper_50))),
            "interval_90_empirical_coverage": float(np.mean((parameter_truth >= lower_90) & (parameter_truth <= upper_90))),
            "median_90_interval_width": float(np.median(upper_90 - lower_90)),
            "median_90_width_fraction_of_prior_range": float(np.median(upper_90 - lower_90) / (upper - lower)),
        }

    output_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else simulation_dir / "flow"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "conditional_realnvp.pt"
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "family": family,
            "input_representation": metadata["input_representation"],
            "parameter_specs": specs,
            "context_dim": context_dim,
            "context_mean": context_mean.astype(np.float32),
            "context_std": context_std.astype(np.float32),
            "seed": seed,
        },
        model_path,
    )
    run = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "conditional RealNVP",
        "family": family,
        "source_group_split": "80% train, 10% validation, 10% untouched test by unique parameter_id so noise realizations of the same draw stay together",
        "parameter_draws_unique": int(metadata["parameter_draws_unique"]),
        "noise_realizations_per_draw": int(metadata["noise_realizations_per_draw"]),
        "training_records": int(len(train_indices)),
        "validation_records": int(len(validation_indices)),
        "test_records": int(len(test_indices)),
        "best_epoch": int(best_epoch),
        "best_validation_nll": float(best_validation_nll),
        "epochs_requested": int(epochs),
        "epochs_run": int(len(history)),
        "early_stopping_patience": int(early_stopping_patience),
        "eval_parameter_draws": int(eval_count),
        "posterior_samples_per_eval_draw": int(posterior_samples),
        "heldout_interval_coverage": coverage,
        "input_representation": metadata["input_representation"],
        "interpretation": "synthetic prior-predictive approximation only; the simulator input is not the real-TESS feature sequence",
        "model_file": str(model_path),
        "training_history": history,
    }
    (output_dir / "flow_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return run


def sample_flow_posterior(model_path: Path, observation_path: Path, output_path: Path, samples: int = 5000, seed: int = 42) -> dict:
    """Draw q(theta|x) samples from a trained conditional RealNVP checkpoint."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("Install Torch with `pip install -e '.[deep]'` to use the flow") from exc
    if samples < 1:
        raise ValueError("samples must be positive")

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    specs = [tuple(spec) for spec in checkpoint["parameter_specs"]]
    context_dim = int(checkpoint["context_dim"])
    context_mean = np.asarray(checkpoint["context_mean"], dtype=np.float32).reshape(1, -1)
    context_std = np.asarray(checkpoint["context_std"], dtype=np.float32).reshape(1, -1)
    observation = np.asarray(np.load(observation_path, allow_pickle=False), dtype=np.float32).reshape(1, -1)
    if not np.isfinite(observation).all():
        raise ValueError("Observation must contain only finite values")
    if observation.shape[1] != context_dim:
        raise ValueError(f"Observation has {observation.shape[1]} values; checkpoint expects {context_dim}")
    condition_np = np.nan_to_num((observation - context_mean) / context_std, nan=0.0, posinf=0.0, neginf=0.0)

    torch.manual_seed(seed)
    dimension = len(specs)
    ConditionalRealNVP = _conditional_realnvp_class(torch, nn)
    model = ConditionalRealNVP(dimension, context_dim)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        base = torch.randn(samples, dimension)
        condition = torch.as_tensor(condition_np).expand(samples, -1)
        unconstrained = model.sample(base, condition).numpy().reshape(1, samples, dimension)
    physical = _from_unconstrained(unconstrained, specs)[0]
    posterior = pd.DataFrame(physical, columns=[spec[0] for spec in specs])
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    posterior.to_csv(output_path, index=False)
    summary = {
        name: {
            "mean": float(posterior[name].mean()),
            "median": float(posterior[name].median()),
            "lower_90": float(posterior[name].quantile(0.05)),
            "upper_90": float(posterior[name].quantile(0.95)),
        }
        for name in posterior.columns
    }
    result = {
        "family": checkpoint["family"],
        "input_representation": checkpoint.get("input_representation", "legacy checkpoint; verify manually"),
        "model": str(Path(model_path).resolve()),
        "observation": str(Path(observation_path).resolve()),
        "posterior_samples": int(samples),
        "summary": summary,
        "samples_file": str(output_path),
        "interpretation": "amortized posterior proposal under the simulator's priors and input representation; check simulation coverage and real-data posterior predictive fit",
    }
    output_path.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
