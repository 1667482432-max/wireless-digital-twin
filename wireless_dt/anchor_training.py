from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import ProjectConfig, resolve_path
from .data import RoundDimensions, load_split, validate_arrays
from .map_features import BevMap, load_bev
from .metrics import channel_error_energy, score_components
from .model import PcaCoordinateField
from .anchor_model import MapAnchorPcaField
from .pca import PcaBasis, fit_pca_basis, load_pca_basis
from .utils import choose_device, save_json, seed_everything


def neighbor_indices(query: np.ndarray, anchors: np.ndarray, anchor_source: np.ndarray | None, k: int) -> tuple[np.ndarray, np.ndarray]:
    distances = np.sqrt(((query[:, None, :2] - anchors[None, :, :2]) ** 2).sum(-1))
    if anchor_source is not None:
        for row, source in enumerate(anchor_source):
            distances[row, source] = np.inf
    order = np.argsort(distances, axis=1)[:, :k]
    return order.astype(np.int64), np.take_along_axis(distances, order, axis=1).astype(np.float32)


class AnchorDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, positions, channels, bev: BevMap, patch_size, indices, target_scores, target_rms, neighbors, distances, anchor_scores, anchor_rms, anchor_indices):
        self.positions, self.channels, self.bev, self.patch_size = positions, channels, bev, patch_size
        self.indices, self.target_scores, self.target_rms = indices.astype(np.int64), target_scores, target_rms
        self.neighbors, self.distances = neighbors, distances
        self.anchor_scores, self.anchor_rms = anchor_scores, anchor_rms
        self.anchor_indices = anchor_indices.astype(np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        source = int(self.indices[item])
        position = np.asarray(self.positions[source], dtype=np.float32)
        channel = np.array(self.channels[source], dtype=np.complex64, copy=True)
        return {
            "position": torch.from_numpy(position),
            "map_patch": torch.from_numpy(self.bev.extract_patch(position, self.patch_size)),
            "channel": torch.from_numpy(channel),
            "target_scores": torch.from_numpy(self.target_scores[item]),
            "target_log_rms": torch.tensor(np.log(max(float(self.target_rms[item]), 1e-30)), dtype=torch.float32),
            "neighbor_scores": torch.from_numpy(self.anchor_scores[self.neighbors[item]]),
            "neighbor_log_rms": torch.from_numpy(np.log(np.maximum(self.anchor_rms[self.neighbors[item]], 1e-30))),
            "neighbor_distances": torch.from_numpy(self.distances[item]),
            "nearest_channel": torch.from_numpy(np.array(self.channels[self.anchor_indices[self.neighbors[item, 0]]], dtype=np.complex64, copy=True)),
        }


def _project(basis, channels, indices, chunk=4):
    return np.concatenate([basis.project(np.asarray(channels[indices[i:i+chunk]]), chunk) for i in range(0, len(indices), chunk)], axis=0)


def train_anchor_model(config: ProjectConfig, device_name: str = "auto", epochs: int = 50, neighbors: int = 8) -> Path:
    seed_everything(config.seed)
    device = choose_device(device_name)
    dims = RoundDimensions.from_json(resolve_path(config, config.data.setup_path))
    positions = np.load(resolve_path(config, config.data.train_pos_path), mmap_mode="r")
    test_positions = np.load(resolve_path(config, config.data.test_pos_path), mmap_mode="r")
    channels = np.load(resolve_path(config, config.data.train_channel_path), mmap_mode="r")
    validate_arrays(positions, test_positions, channels, dims)
    split = load_split(resolve_path(config, config.data.split_path))
    train_indices, val_indices = split["train_indices"], split["val_indices"]
    basis_path = resolve_path(config, config.data.pca_path)
    basis = load_pca_basis(basis_path) if basis_path.exists() else fit_pca_basis(channels, train_indices, config.model.rank, basis_path, normalize_samples=True)
    anchor_positions = np.asarray(positions[train_indices])
    anchor_scores = _project(basis, channels, train_indices)
    anchor_rms = np.sqrt(np.mean(np.abs(np.asarray(channels[train_indices])) ** 2, axis=(1, 2, 3))).astype(np.float32)
    train_query_neighbors, train_distances = neighbor_indices(np.asarray(positions[train_indices]), anchor_positions, None, neighbors + 1)
    train_query_neighbors = train_query_neighbors[:, 1:]
    train_distances = train_distances[:, 1:]
    val_query_neighbors, val_distances = neighbor_indices(np.asarray(positions[val_indices]), anchor_positions, None, neighbors)
    train_target_scores = anchor_scores
    val_target_scores = _project(basis, channels, val_indices)
    val_rms = np.sqrt(np.mean(np.abs(np.asarray(channels[val_indices])) ** 2, axis=(1, 2, 3))).astype(np.float32)
    bev = load_bev(resolve_path(config, config.data.bev_path))
    all_positions = np.concatenate([np.asarray(positions), np.asarray(test_positions)])
    center = torch.from_numpy(all_positions.mean(0).astype(np.float32))
    scale = torch.from_numpy(np.maximum(np.ptp(all_positions, axis=0), 1.0).astype(np.float32))
    model = MapAnchorPcaField(config.model, dims, center, scale, torch.from_numpy(basis.mean), torch.from_numpy(basis.components), torch.from_numpy(basis.score_std), neighbors, float(np.median(np.log(np.maximum(anchor_rms, 1e-30))))).to(device)
    train_ds = AnchorDataset(positions, channels, bev, config.data.patch_size, train_indices, train_target_scores / basis.score_std, anchor_rms, train_query_neighbors, train_distances, anchor_scores / basis.score_std, anchor_rms, train_indices)
    val_ds = AnchorDataset(positions, channels, bev, config.data.patch_size, val_indices, val_target_scores / basis.score_std, val_rms, val_query_neighbors, val_distances, anchor_scores / basis.score_std, anchor_rms, train_indices)
    train_loader = DataLoader(train_ds, batch_size=config.training.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.training.batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=config.training.learning_rate * 0.05)
    checkpoint_dir = resolve_path(config, "artifacts/checkpoints/anchor")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best = -float("inf")
    best_path = checkpoint_dir / "best.pt"
    for epoch in range(epochs):
        model.train(); start = time.perf_counter(); running = 0.0; count = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(batch["position"].to(device), batch["map_patch"].to(device), batch["neighbor_scores"].to(device), batch["neighbor_log_rms"].to(device), batch["neighbor_distances"].to(device), decode=False)
            loss = torch.mean((out["normalized_scores"] - batch["target_scores"].to(device)) ** 2) + config.training.amplitude_weight * torch.mean((out["log_rms"] - batch["target_log_rms"].to(device)) ** 2)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip_norm); optimizer.step()
            running += float(loss) * len(batch["position"]); count += len(batch["position"])
        scheduler.step(); record = {"epoch": epoch, "train_loss": running / count, "seconds": time.perf_counter() - start}
        if (epoch + 1) % 5 == 0:
            model.eval(); c1 = c2 = err = eng = 0.0; total = 0
            with torch.inference_mode():
                for batch in val_loader:
                    out = model(batch["position"].to(device), batch["map_patch"].to(device), batch["neighbor_scores"].to(device), batch["neighbor_log_rms"].to(device), batch["neighbor_distances"].to(device), batch["nearest_channel"].to(device))
                    target = batch["channel"].to(device); m = score_components(out["channel"], target, dims); e, g = channel_error_energy(out["channel"], target); n = len(target); c1 += float(m["c1_pas"]) * n; c2 += float(m["c2_pdp"]) * n; err += float(e); eng += float(g); total += n
            c1 /= total; c2 /= total; c3 = err / max(eng, 1e-20); score = .4*c1 + .4*c2 + .2/(1+c3); record.update({"val_c1_pas":c1,"val_c2_pdp":c2,"val_c3_nmse":c3,"val_score":score})
            if score > best:
                best = score; torch.save({"model": model.state_dict(), "dimensions": dataclasses.asdict(dims), "config": dataclasses.asdict(config), "basis_path": str(basis_path), "neighbors": neighbors}, best_path)
        print(f"anchor_epoch={epoch+1}/{epochs} loss={record['train_loss']:.5g} " + " ".join(f"{k}={v:.5g}" for k,v in record.items() if k.startswith('val_')), flush=True)
        save_json(checkpoint_dir / "history.json", {"best_score": best})
    return best_path


def predict_anchor_model(config: ProjectConfig, checkpoint_path: str | Path, output_path: str | Path, device_name: str = "auto") -> Path:
    device = choose_device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    dims = RoundDimensions(**checkpoint["dimensions"])
    basis = load_pca_basis(checkpoint["basis_path"])
    neighbors = int(checkpoint["neighbors"])
    positions = np.load(resolve_path(config, config.data.train_pos_path), mmap_mode="r")
    channels = np.load(resolve_path(config, config.data.train_channel_path), mmap_mode="r")
    test_positions = np.load(resolve_path(config, config.data.test_pos_path), mmap_mode="r")
    split = load_split(resolve_path(config, config.data.split_path))
    anchor_indices = split["train_indices"]
    anchor_positions = np.asarray(positions[anchor_indices])
    anchor_scores = _project(basis, channels, anchor_indices) / basis.score_std
    anchor_rms = np.sqrt(np.mean(np.abs(np.asarray(channels[anchor_indices])) ** 2, axis=(1, 2, 3))).astype(np.float32)
    neighbor_ids, distances = neighbor_indices(np.asarray(test_positions), anchor_positions, None, neighbors)
    bev = load_bev(resolve_path(config, config.data.bev_path))
    state = checkpoint["model"]
    model = MapAnchorPcaField(
        config.model,
        dims,
        state["position_encoder.position_center"].cpu(),
        state["position_encoder.position_scale"].cpu(),
        torch.from_numpy(basis.mean),
        torch.from_numpy(basis.components),
        torch.from_numpy(basis.score_std),
        neighbors,
        float(np.median(np.log(np.maximum(anchor_rms, 1e-30)))),
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + ".partial.npy")
    output = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.complex64, shape=(len(test_positions), dims.bs_antennas, dims.ue_antennas, dims.subcarriers))
    with torch.inference_mode():
        for start in range(0, len(test_positions), config.training.batch_size):
            end = min(start + config.training.batch_size, len(test_positions))
            pos = np.asarray(test_positions[start:end], dtype=np.float32)
            patches = np.stack([bev.extract_patch(item, config.data.patch_size) for item in pos])
            out = model(
                torch.from_numpy(pos).to(device),
                torch.from_numpy(patches).to(device),
                torch.from_numpy(anchor_scores[neighbor_ids[start:end]]).to(device),
                torch.from_numpy(np.log(np.maximum(anchor_rms[neighbor_ids[start:end]], 1e-30))).to(device),
                torch.from_numpy(distances[start:end]).to(device),
                torch.from_numpy(np.array(channels[anchor_indices[neighbor_ids[start:end, 0]]], dtype=np.complex64, copy=True)).to(device),
            )
            output[start:end] = out["channel"].cpu().numpy().astype(np.complex64)
    output.flush(); del output
    temporary.replace(target)
    verified = np.load(target, mmap_mode="r")
    if verified.shape != (500, dims.bs_antennas, dims.ue_antennas, dims.subcarriers) or verified.dtype != np.complex64 or not np.isfinite(verified).all():
        raise RuntimeError(f"Invalid output array: {verified.shape}, {verified.dtype}")
    return target
