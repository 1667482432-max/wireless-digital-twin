from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import RoundDimensions
from .metrics import channel_error_energy, score_components
from .utils import choose_device


@torch.inference_mode()
def evaluate_npy_files(
    prediction_path: str | Path,
    target_path: str | Path,
    dims: RoundDimensions,
    device_name: str = "auto",
    batch_size: int = 2,
) -> dict[str, float]:
    prediction = np.load(prediction_path, mmap_mode="r")
    target = np.load(target_path, mmap_mode="r")
    if prediction.shape != target.shape:
        raise ValueError(f"Shape mismatch: {prediction.shape} vs {target.shape}")
    device = choose_device(device_name)
    totals: dict[str, float] = {}
    count = 0
    total_error = 0.0
    total_energy = 0.0
    for start in range(0, len(target), batch_size):
        end = min(start + batch_size, len(target))
        pred_batch = torch.from_numpy(np.array(prediction[start:end], copy=True)).to(device)
        target_batch = torch.from_numpy(np.array(target[start:end], copy=True)).to(device)
        metrics = score_components(pred_batch, target_batch, dims)
        error, energy = channel_error_energy(pred_batch, target_batch)
        total_error += float(error)
        total_energy += float(energy)
        size = end - start
        count += size
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + float(value) * size
    result = {name: value / count for name, value in totals.items()}
    result["c3_nmse"] = total_error / max(total_energy, 1e-20)
    result["score"] = 0.4 * result["c1_pas"] + 0.4 * result["c2_pdp"] + 0.2 / (1.0 + result["c3_nmse"])
    return result
