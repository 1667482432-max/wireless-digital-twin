from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import ProjectConfig, resolve_path
from .data import RoundDimensions, load_split, validate_arrays
from .losses import training_loss
from .map_features import load_bev
from .metrics import score_components
from .model import PcaCoordinateField
from .pca import PcaBasis, fit_pca_basis, load_pca_basis
from .utils import choose_device, save_json, seed_everything


class PcaChannelDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        positions: np.ndarray,
        channels: np.ndarray,
        indices: np.ndarray,
        scores: np.ndarray,
        score_std: np.ndarray,
        rms: np.ndarray,
    ):
        self.positions = positions
        self.channels = channels
        self.indices = indices.astype(np.int64)
        self.scores = scores.astype(np.float32)
        self.score_std = score_std.astype(np.float32)
        self.rms = rms.astype(np.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        channel = np.array(self.channels[index], dtype=np.complex64, copy=True)
        return {
            "index": torch.tensor(index, dtype=torch.int64),
            "position": torch.from_numpy(np.asarray(self.positions[index], dtype=np.float32)),
            "channel": torch.from_numpy(channel),
            "scores": torch.from_numpy(self.scores[item]),
            "normalized_scores": torch.from_numpy(self.scores[item] / np.maximum(self.score_std, 1e-6)),
            "log_rms": torch.tensor(np.log(max(float(self.rms[item]), 1e-30)), dtype=torch.float32),
        }


def _project_indices(basis: PcaBasis, channels: np.ndarray, indices: np.ndarray, chunk_size: int = 4) -> np.ndarray:
    projected = np.empty((len(indices), basis.rank), dtype=np.float32)
    for start in range(0, len(indices), chunk_size):
        chunk_indices = indices[start : start + chunk_size]
        projected[start : start + len(chunk_indices)] = basis.project(np.asarray(channels[chunk_indices]), chunk_size=len(chunk_indices))
    return projected


def _rms_indices(channels: np.ndarray, indices: np.ndarray, chunk_size: int = 8) -> np.ndarray:
    rms = np.empty(len(indices), dtype=np.float32)
    for start in range(0, len(indices), chunk_size):
        values = np.asarray(channels[indices[start : start + chunk_size]])
        rms[start : start + len(values)] = np.sqrt(np.mean(np.abs(values) ** 2, axis=(1, 2, 3)))
    return rms


def fit_or_load_basis(config: ProjectConfig, channels: np.ndarray, train_indices: np.ndarray) -> PcaBasis:
    path = resolve_path(config, config.data.pca_path)
    if path.exists():
        basis = load_pca_basis(path)
        if basis.rank != config.model.rank:
            raise ValueError(f"PCA basis rank {basis.rank} differs from config rank {config.model.rank}")
        return basis
    return fit_pca_basis(
        channels,
        train_indices,
        config.model.rank,
        path,
        normalize_samples=True,
    )


@torch.no_grad()
def _evaluate_pca(model, loader, dims, device, config, total_count):
    model.eval()
    c1 = c2 = 0.0
    error = energy = 0.0
    score_loss = amp_loss = 0.0
    count = 0
    for batch in loader:
        positions = batch["position"].to(device)
        outputs = model(positions)
        target = batch["channel"].to(device)
        target_scores = batch["normalized_scores"].to(device)
        score_loss += float(torch.mean((outputs["normalized_scores"] - target_scores) ** 2)) * len(target)
        amp_loss += float(torch.mean((outputs["log_rms"] - batch["log_rms"].to(device)) ** 2)) * len(target)
        metrics = score_components(outputs["channel"], target, dims)
        c1 += float(metrics["c1_pas"]) * len(target)
        c2 += float(metrics["c2_pdp"]) * len(target)
        error += float(torch.sum(torch.abs(outputs["channel"] - target) ** 2))
        energy += float(torch.sum(torch.abs(target) ** 2))
        count += len(target)
    c1 /= count
    c2 /= count
    c3 = error / max(energy, 1e-20)
    return {
        "c1_pas": c1,
        "c2_pdp": c2,
        "c3_nmse": c3,
        "score": 0.4 * c1 + 0.4 * c2 + 0.2 / (1.0 + c3),
        "score_mse": score_loss / count,
        "amplitude_mse": amp_loss / count,
    }


def train_pca_baseline(config: ProjectConfig, device_name: str = "auto", epochs_override: int | None = None) -> Path:
    seed_everything(config.seed)
    device = choose_device(device_name)
    dims = RoundDimensions.from_json(resolve_path(config, config.data.setup_path))
    positions = np.load(resolve_path(config, config.data.train_pos_path), mmap_mode="r")
    test_positions = np.load(resolve_path(config, config.data.test_pos_path), mmap_mode="r")
    channels = np.load(resolve_path(config, config.data.train_channel_path), mmap_mode="r")
    validate_arrays(positions, test_positions, channels, dims)
    split = load_split(resolve_path(config, config.data.split_path))
    basis = fit_or_load_basis(config, channels, split["train_indices"])
    train_indices = split["train_indices"]
    val_indices = split["val_indices"]
    all_positions = np.concatenate([np.asarray(positions), np.asarray(test_positions)], axis=0)
    center = torch.from_numpy(all_positions.mean(axis=0).astype(np.float32))
    scale = torch.from_numpy(np.maximum(np.ptp(all_positions, axis=0), 1.0).astype(np.float32))
    train_scores = _project_indices(basis, channels, train_indices)
    val_scores = _project_indices(basis, channels, val_indices)
    train_rms = _rms_indices(channels, train_indices)
    val_rms = _rms_indices(channels, val_indices)
    train_dataset = PcaChannelDataset(positions, channels, train_indices, train_scores, basis.score_std, train_rms)
    val_dataset = PcaChannelDataset(positions, channels, val_indices, val_scores, basis.score_std, val_rms)
    loader = DataLoader(train_dataset, batch_size=config.training.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.training.batch_size, shuffle=False)
    model = PcaCoordinateField(
        config.model,
        dims,
        center,
        scale,
        torch.from_numpy(basis.mean),
        torch.from_numpy(basis.components),
        torch.from_numpy(basis.score_std),
        float(np.median(np.log(np.maximum(train_rms, 1e-30)))),
    ).to(device)
    score_weights = torch.from_numpy((basis.score_std / np.maximum(basis.score_std.mean(), 1e-6)).astype(np.float32)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay)
    epochs = epochs_override or config.training.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=config.training.learning_rate * 0.03)
    checkpoint_dir = resolve_path(config, config.training.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_score = -float("inf")
    history = []
    best_path = checkpoint_dir / "best.pt"
    for epoch in range(epochs):
        model.train()
        start_time = time.perf_counter()
        running = 0.0
        count = 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["position"].to(device), decode=False)
            target_scores = batch["normalized_scores"].to(device)
            target_log_rms = batch["log_rms"].to(device)
            coefficient_error = outputs["normalized_scores"] - target_scores
            loss = torch.mean((coefficient_error * score_weights[None, :]) ** 2) + config.training.amplitude_weight * torch.mean(
                (outputs["log_rms"] - target_log_rms) ** 2
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip_norm)
            optimizer.step()
            running += float(loss) * len(target_scores)
            count += len(target_scores)
        scheduler.step()
        record = {"epoch": epoch, "train_score_loss": running / count, "seconds": time.perf_counter() - start_time}
        if (epoch + 1) % config.training.validate_every == 0:
            validation = _evaluate_pca(model, val_loader, dims, device, config, len(val_dataset))
            record.update({f"val_{k}": v for k, v in validation.items()})
            if validation["score"] > best_score:
                best_score = validation["score"]
                raw_config = dataclasses.asdict(config)
                raw_config["source_path"] = str(raw_config["source_path"])
                torch.save({"model": model.state_dict(), "config": raw_config, "dimensions": dataclasses.asdict(dims), "basis_path": str(resolve_path(config, config.data.pca_path)), "epoch": epoch, "best_score": best_score}, best_path)
        history.append(record)
        save_json(checkpoint_dir / "history.json", {"history": history, "best_score": best_score})
        print(f"pca_epoch={epoch + 1}/{epochs} train={record['train_score_loss']:.5g} " + " ".join(f"{k}={v:.5g}" for k, v in record.items() if k.startswith("val_")), flush=True)
    return best_path
