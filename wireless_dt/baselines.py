from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import RoundDimensions, load_split
from .metrics import channel_error_energy, score_components


def nearest_neighbor_indices(positions: np.ndarray, train_indices: np.ndarray, query_indices: np.ndarray) -> np.ndarray:
    query = positions[query_indices, :2][:, None, :]
    train = positions[train_indices, :2][None, :, :]
    distances = ((query - train) ** 2).sum(-1)
    return train_indices[np.argmin(distances, axis=1)]


def evaluate_knn(
    positions: np.ndarray,
    channels: np.ndarray,
    split_path: str | Path,
    setup_path: str | Path,
    batch_size: int = 8,
) -> dict[str, float]:
    split = load_split(split_path)
    train_indices = split["train_indices"]
    val_indices = split["val_indices"]
    nearest = nearest_neighbor_indices(positions, train_indices, val_indices)
    dims = RoundDimensions.from_json(setup_path)
    totals = {"c1_pas": 0.0, "c2_pdp": 0.0}
    total_error = 0.0
    total_energy = 0.0
    for start in range(0, len(val_indices), batch_size):
        query = val_indices[start : start + batch_size]
        prediction = torch.from_numpy(np.array(channels[nearest[start : start + len(query)]], copy=True))
        target = torch.from_numpy(np.array(channels[query], copy=True))
        metrics = score_components(prediction, target, dims)
        error, energy = channel_error_energy(prediction, target)
        weight = len(query)
        totals["c1_pas"] += float(metrics["c1_pas"]) * weight
        totals["c2_pdp"] += float(metrics["c2_pdp"]) * weight
        total_error += float(error)
        total_energy += float(energy)
    c1 = totals["c1_pas"] / len(val_indices)
    c2 = totals["c2_pdp"] / len(val_indices)
    c3 = total_error / max(total_energy, 1e-20)
    return {"c1_pas": c1, "c2_pdp": c2, "c3_nmse": c3, "score": 0.4 * c1 + 0.4 * c2 + 0.2 / (1.0 + c3)}
