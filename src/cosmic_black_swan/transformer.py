"""Masked-patch self-supervised Transformer for TESS light-curve sequences."""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PATCH_SIZE = 8


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_transformer(
    data_root: Path,
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    mask_fraction: float = 0.15,
    seed: int = 42,
    evaluation_masks: int = 12,
) -> dict:
    """Train on source-disjoint training stars and score only held-out sources.

    Each token represents eight consecutive normalized cadences. The model reconstructs
    masked patches; its held-out residual is a ranking component, not a probability.
    """
    try:
        import torch
        from sklearn.model_selection import GroupShuffleSplit
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("Install the optional deep dependencies with `pip install -e '.[deep]'`") from exc

    if epochs < 1 or batch_size < 1 or not 0.0 < mask_fraction < 1.0:
        raise ValueError("epochs and batch_size must be positive; mask_fraction must be in (0, 1)")
    data_root = data_root.expanduser().resolve()
    feature_path = data_root / "features.csv"
    series_path = data_root / "series.npy"
    if not feature_path.exists() or not series_path.exists():
        raise FileNotFoundError("Run `cbs featurize` before training the Transformer")
    frame = pd.read_csv(feature_path)
    series = np.load(series_path, mmap_mode="r")
    if len(frame) != len(series) or series.ndim != 2 or series.shape[1] % PATCH_SIZE:
        raise ValueError("Features and sequence tensor are misaligned or have an unsupported length")
    if frame["source_id"].nunique() < 5:
        raise ValueError("Need at least five distinct source IDs for a source-disjoint split")

    _seed_everything(seed)
    groups = frame["source_id"].astype(str).to_numpy()
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_indices, test_indices = next(split.split(np.zeros(len(frame)), groups=groups))
    values = np.asarray(series, dtype=np.float32)
    patches = values.reshape(len(values), -1, PATCH_SIZE)
    train_tensor = torch.from_numpy(patches[train_indices].copy())
    test_tensor = torch.from_numpy(patches[test_indices].copy())
    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=batch_size, shuffle=True, drop_last=False)

    class MaskedPatchTransformer(nn.Module):
        def __init__(self, patch_size: int, max_tokens: int, d_model: int = 64, layers: int = 3, heads: int = 4):
            super().__init__()
            self.input_projection = nn.Linear(patch_size + 1, d_model)
            self.position = nn.Parameter(torch.zeros(1, max_tokens, d_model))
            block = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=heads,
                dim_feedforward=4 * d_model,
                dropout=0.1,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(block, num_layers=layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d_model)
            self.output_projection = nn.Linear(d_model, patch_size)
            nn.init.trunc_normal_(self.position, std=0.02)

        def forward(self, patch_values, masked):
            mask_channel = masked.to(dtype=patch_values.dtype).unsqueeze(-1)
            visible_values = patch_values.masked_fill(masked.unsqueeze(-1), 0.0)
            inputs = torch.cat((visible_values, mask_channel), dim=-1)
            hidden = self.input_projection(inputs) + self.position[:, : inputs.shape[1]]
            hidden = self.norm(self.encoder(hidden))
            return self.output_projection(hidden)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    token_count = int(patches.shape[1])
    model = MaskedPatchTransformer(PATCH_SIZE, token_count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_function = nn.SmoothL1Loss(reduction="none")
    rng = np.random.default_rng(seed)

    history: list[dict] = []
    for epoch in range(epochs):
        model.train()
        epoch_losses = []
        for (batch,) in train_loader:
            batch = batch.to(device)
            mask = torch.rand(batch.shape[:2], device=device) < mask_fraction
            # Ensure each sequence has at least one hidden patch.
            empty = ~mask.any(dim=1)
            if empty.any():
                mask[empty, torch.randint(token_count, (int(empty.sum()),), device=device)] = True
            reconstruction = model(batch, mask)
            element_loss = loss_function(reconstruction, batch)
            loss = element_loss[mask].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch + 1, "masked_patch_smooth_l1": float(np.mean(epoch_losses))})

    model.eval()
    residuals = np.zeros(len(test_indices), dtype=np.float64)
    mask_rng = np.random.default_rng(seed + 7919)
    with torch.no_grad():
        for start in range(0, len(test_tensor), batch_size):
            batch = test_tensor[start : start + batch_size].to(device)
            masked_losses = []
            for _ in range(evaluation_masks):
                mask_array = mask_rng.random((len(batch), token_count)) < mask_fraction
                empty = ~mask_array.any(axis=1)
                if empty.any():
                    mask_array[np.flatnonzero(empty), mask_rng.integers(0, token_count, int(empty.sum()))] = True
                mask = torch.as_tensor(mask_array, device=device)
                prediction = model(batch, mask)
                patch_error = torch.abs(prediction - batch).mean(dim=-1)
                per_sequence = (patch_error * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                masked_losses.append(per_sequence.cpu().numpy())
            residuals[start : start + len(batch)] = np.mean(masked_losses, axis=0)

    audit_columns = ["source_id", "observation_id", "sector", "path"]
    if "relative_rms" in frame:
        audit_columns.append("relative_rms")
    heldout = frame.iloc[test_indices][audit_columns].copy()
    heldout["transformer_masked_patch_mae"] = residuals
    heldout["transformer_percentile"] = pd.Series(residuals).rank(pct=True).to_numpy()
    out_dir = data_root / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    score_path = out_dir / "transformer_holdout.csv"
    heldout.sort_values("transformer_masked_patch_mae", ascending=False).to_csv(score_path, index=False)
    model_dir = data_root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "masked_patch_transformer.pt"
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "patch_size": PATCH_SIZE,
            "sequence_length": int(series.shape[1]),
            "token_count": token_count,
            "d_model": 64,
            "layers": 3,
            "heads": 4,
            "seed": seed,
        },
        model_path,
    )
    rms_correlation = None
    if "relative_rms" in heldout:
        correlation = spearmanr(heldout["transformer_masked_patch_mae"], heldout["relative_rms"], nan_policy="omit")
        rms_correlation = {
            "spearman_rho": float(correlation.statistic) if np.isfinite(correlation.statistic) else None,
            "p_value": float(correlation.pvalue) if np.isfinite(correlation.pvalue) else None,
            "interpretation": "audit for association between reconstruction error and raw light-curve variability; not a correction",
        }
    run = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "masked-patch Transformer encoder",
        "objective": "self-supervised masked-patch reconstruction",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "mask_fraction": mask_fraction,
        "device": str(device),
        "train_observations": int(len(train_indices)),
        "heldout_observations": int(len(test_indices)),
        "train_unique_sources": int(frame.iloc[train_indices]["source_id"].nunique()),
        "heldout_unique_sources": int(frame.iloc[test_indices]["source_id"].nunique()),
        "score_interpretation": "held-out masked reconstruction residual; ranking component, not anomaly probability",
        "relative_rms_score_audit": rms_correlation,
        "score_file": str(score_path),
        "model_file": str(model_path),
        "training_history": history,
    }
    (out_dir / "transformer_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    return run
