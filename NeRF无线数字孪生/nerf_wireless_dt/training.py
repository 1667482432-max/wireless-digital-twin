from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import BevMap, Dimensions, PcaBasis, RayChannelDataset, nearest_neighbors
from .metrics import score_components
from .model import NeRFChannelField


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but the installed PyTorch build has no CUDA support")
    return torch.device(name)


def load_split(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        train_indices = archive["train_indices"].astype(np.int64)
        val_indices = archive["val_indices"].astype(np.int64)
        invalid = archive["invalid_indices"].astype(np.int64)
    if len(train_indices) != 1484 or len(val_indices) != 500 or len(invalid) != 16:
        raise ValueError("Expected the fixed 1484/500 split with exactly 16 zero-channel samples")
    return train_indices, val_indices, invalid


def project_indices(basis: PcaBasis, channels: np.ndarray, indices: np.ndarray, chunk: int = 4) -> tuple[np.ndarray, np.ndarray]:
    score_parts: list[np.ndarray] = []
    rms_parts: list[np.ndarray] = []
    for start in range(0, len(indices), chunk):
        values = np.asarray(channels[indices[start : start + chunk]])
        scores, rms = basis.project(values, chunk_size=chunk)
        score_parts.append(scores)
        rms_parts.append(rms)
    return np.concatenate(score_parts), np.concatenate(rms_parts)


def _common(config: Config):
    dims = Dimensions.load(config.path(config.data.setup_path))
    positions = np.load(config.path(config.data.train_pos_path), mmap_mode="r")
    test_positions = np.load(config.path(config.data.test_pos_path), mmap_mode="r")
    channels = np.load(config.path(config.data.train_channel_path), mmap_mode="r")
    expected = (len(positions), dims.bs_antennas, dims.ue_antennas, dims.subcarriers)
    if channels.shape != expected or channels.dtype != np.complex64:
        raise ValueError(f"Unexpected channel array: {channels.shape}, {channels.dtype}")
    train_indices, val_indices, _ = load_split(config.path(config.data.split_path))
    basis = PcaBasis.load(config.path(config.data.pca_path))
    if basis.rank != config.model.rank:
        raise ValueError(f"PCA rank {basis.rank} does not match model rank {config.model.rank}")
    bev = BevMap.load(config.path(config.data.bev_path))
    return dims, positions, test_positions, channels, train_indices, val_indices, basis, bev


def _dataset(
    query_positions,
    query_channels,
    query_indices,
    positions,
    channels,
    anchor_indices,
    neighbor_ids,
    distances,
    anchor_scores,
    anchor_rms,
    target_scores,
    target_rms,
    bev,
    dims,
    ray_samples,
):
    return RayChannelDataset(
        query_positions,
        query_channels,
        query_indices,
        bev,
        np.asarray(dims.base_station, dtype=np.float32),
        ray_samples,
        positions,
        channels,
        anchor_indices,
        neighbor_ids,
        distances,
        anchor_scores,
        anchor_rms,
        target_scores,
        target_rms,
    )


def _forward(model: NeRFChannelField, batch: dict[str, torch.Tensor], device: torch.device, decode: bool):
    nearest = batch["nearest_channel"].to(device) if decode else None
    return model(
        batch["position"].to(device),
        batch["ray"].to(device),
        batch["neighbor_scores"].to(device),
        batch["neighbor_log_rms"].to(device),
        batch["neighbor_distances"].to(device),
        batch["neighbor_offsets"].to(device),
        nearest,
        decode,
    )


def validate(model: NeRFChannelField, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    c1_sum = c2_sum = error_sum = energy_sum = 0.0
    samples = 0
    with torch.inference_mode():
        for batch in loader:
            prediction = _forward(model, batch, device, decode=True)["channel"]
            target = batch["channel"].to(device)
            metrics = score_components(prediction, target)
            count = len(target)
            c1_sum += float(metrics["c1_pas"]) * count
            c2_sum += float(metrics["c2_pdp"]) * count
            error_sum += float(torch.sum(torch.abs(prediction - target) ** 2))
            energy_sum += float(torch.sum(torch.abs(target) ** 2))
            samples += count
    c1, c2 = c1_sum / samples, c2_sum / samples
    c3 = error_sum / max(energy_sum, 1e-20)
    score = 0.4 * c1 + 0.4 * c2 + 0.2 / (1.0 + c3)
    return {"c1_pas": c1, "c2_pdp": c2, "c3_nmse": c3, "score": score}


def train(config: Config, device_name: str = "auto", epochs: int | None = None, neighbors: int = 8) -> Path:
    seed_everything(config.seed)
    device = choose_device(device_name)
    dims, positions, test_positions, channels, train_idx, val_idx, basis, bev = _common(config)
    anchor_positions = np.asarray(positions[train_idx])
    anchor_scores_raw, anchor_rms = project_indices(basis, channels, train_idx)
    anchor_scores = anchor_scores_raw / basis.score_std
    train_neighbors, train_distances = nearest_neighbors(anchor_positions, anchor_positions, neighbors, exclude_self=True)
    val_neighbors, val_distances = nearest_neighbors(np.asarray(positions[val_idx]), anchor_positions, neighbors)
    val_scores, val_rms = project_indices(basis, channels, val_idx)
    train_ds = _dataset(
        positions, channels, train_idx, positions, channels, train_idx, train_neighbors, train_distances,
        anchor_scores, anchor_rms, anchor_scores, anchor_rms, bev, dims, config.model.ray_samples,
    )
    val_ds = _dataset(
        positions, channels, val_idx, positions, channels, train_idx, val_neighbors, val_distances,
        anchor_scores, anchor_rms, val_scores / basis.score_std, val_rms, bev, dims, config.model.ray_samples,
    )
    train_loader = DataLoader(train_ds, batch_size=config.training.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=config.training.batch_size, shuffle=False, num_workers=0)
    all_positions = np.concatenate([np.asarray(positions), np.asarray(test_positions)])
    center = torch.from_numpy(all_positions.mean(axis=0).astype(np.float32))
    scale = torch.from_numpy(np.maximum(np.ptp(all_positions, axis=0), 1.0).astype(np.float32))
    model = NeRFChannelField(
        config.model, dims, center, scale, torch.from_numpy(basis.mean), torch.from_numpy(basis.components),
        torch.from_numpy(basis.score_std), neighbors,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay)
    total_epochs = epochs or config.training.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=config.training.learning_rate * 0.05)
    checkpoint_dir = config.root / "artifacts" / "checkpoints" / "nerf"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best.pt"
    best_score = -float("inf")
    history: list[dict[str, float | int]] = []
    for epoch in range(total_epochs):
        model.train()
        started = time.perf_counter()
        loss_sum = 0.0
        count = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = _forward(model, batch, device, decode=False)
            score_loss = torch.mean((output["normalized_scores"] - batch["target_scores"].to(device)) ** 2)
            rms_loss = torch.mean((output["log_rms"] - batch["target_log_rms"].to(device)) ** 2)
            loss = score_loss + config.training.amplitude_weight * rms_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch["position"])
            count += len(batch["position"])
        scheduler.step()
        record: dict[str, float | int] = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / count,
            "seconds": time.perf_counter() - started,
        }
        if (epoch + 1) % config.training.validate_every == 0 or epoch + 1 == total_epochs:
            metrics = validate(model, val_loader, device)
            record.update({f"val_{key}": value for key, value in metrics.items()})
            if metrics["score"] > best_score:
                best_score = metrics["score"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "dimensions": dataclasses.asdict(dims),
                        "model_config": dataclasses.asdict(config.model),
                        "neighbors": neighbors,
                        "pca_path": str(config.path(config.data.pca_path)),
                    },
                    best_path,
                )
            print(
                f"epoch={epoch + 1}/{total_epochs} loss={record['train_loss']:.6g} "
                f"C1={metrics['c1_pas']:.6f} C2={metrics['c2_pdp']:.6f} "
                f"C3={metrics['c3_nmse']:.6f} score={metrics['score']:.6f}",
                flush=True,
            )
        else:
            print(f"epoch={epoch + 1}/{total_epochs} loss={record['train_loss']:.6g}", flush=True)
        history.append(record)
        with (checkpoint_dir / "history.json").open("w", encoding="utf-8") as handle:
            json.dump({"best_score": best_score, "epochs": history}, handle, indent=2)
    return best_path


def predict(config: Config, checkpoint_path: str | Path, output_path: str | Path, device_name: str = "auto") -> Path:
    device = choose_device(device_name)
    dims, positions, test_positions, channels, train_idx, _, basis, bev = _common(config)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    neighbors = int(checkpoint["neighbors"])
    anchor_positions = np.asarray(positions[train_idx])
    anchor_scores_raw, anchor_rms = project_indices(basis, channels, train_idx)
    anchor_scores = anchor_scores_raw / basis.score_std
    neighbor_ids, distances = nearest_neighbors(np.asarray(test_positions), anchor_positions, neighbors)
    dataset = _dataset(
        test_positions, None, np.arange(len(test_positions)), positions, channels, train_idx, neighbor_ids, distances,
        anchor_scores, anchor_rms, None, None, bev, dims, config.model.ray_samples,
    )
    loader = DataLoader(dataset, batch_size=config.training.batch_size, shuffle=False, num_workers=0)
    state = checkpoint["model"]
    model = NeRFChannelField(
        config.model,
        dims,
        state["position_center"].cpu(),
        state["position_scale"].cpu(),
        torch.from_numpy(basis.mean),
        torch.from_numpy(basis.components),
        torch.from_numpy(basis.score_std),
        neighbors,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".partial.npy")
    array = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.complex64,
        shape=(500, dims.bs_antennas, dims.ue_antennas, dims.subcarriers),
    )
    offset = 0
    with torch.inference_mode():
        for batch in loader:
            output = _forward(model, batch, device, decode=True)["channel"].cpu().numpy().astype(np.complex64)
            array[offset : offset + len(output)] = output
            offset += len(output)
    array.flush()
    del array
    temporary.replace(target)
    verified = np.load(target, mmap_mode="r")
    if verified.shape != (500, 256, 4, 192) or verified.dtype != np.complex64 or not np.isfinite(verified).all():
        raise RuntimeError("Generated submission failed shape, dtype, or finite-value validation")
    return target
