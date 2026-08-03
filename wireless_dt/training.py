from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ProjectConfig, resolve_path
from .data import ChannelDataset, RoundDimensions, load_split, validate_arrays
from .losses import training_loss
from .map_features import load_bev
from .metrics import channel_error_energy
from .model import MapConditionedChannelField
from .utils import choose_device, save_json, seed_everything


def _loader(dataset: ChannelDataset, config: ProjectConfig, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=shuffle,
        num_workers=config.training.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.training.num_workers > 0,
    )


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


@torch.no_grad()
def evaluate(
    model: MapConditionedChannelField,
    loader: DataLoader,
    dims: RoundDimensions,
    config: ProjectConfig,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    sample_count = 0
    total_error = 0.0
    total_energy = 0.0
    for batch in loader:
        batch = _to_device(batch, device)
        outputs = model(batch["position"], batch["map_patch"])
        _, details = training_loss(outputs, batch["channel"], dims, config.training)
        error, energy = channel_error_energy(outputs["channel"], batch["channel"])
        total_error += float(error)
        total_energy += float(energy)
        count = int(batch["position"].shape[0])
        sample_count += count
        for name, value in details.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach()) * count
    result = {name: value / max(sample_count, 1) for name, value in totals.items()}
    result["c3_nmse"] = total_error / max(total_energy, 1e-20)
    result["score"] = 0.4 * result["c1_pas"] + 0.4 * result["c2_pdp"] + 0.2 / (1.0 + result["c3_nmse"])
    return result


def train_project(
    config: ProjectConfig,
    device_name: str = "auto",
    epochs_override: int | None = None,
    resume_path: str | Path | None = None,
) -> Path:
    seed_everything(config.seed)
    device = choose_device(device_name)
    dims = RoundDimensions.from_json(resolve_path(config, config.data.setup_path))
    train_positions = np.load(resolve_path(config, config.data.train_pos_path), mmap_mode="r")
    test_positions = np.load(resolve_path(config, config.data.test_pos_path), mmap_mode="r")
    channels = np.load(resolve_path(config, config.data.train_channel_path), mmap_mode="r")
    validate_arrays(train_positions, test_positions, channels, dims)
    bev = load_bev(resolve_path(config, config.data.bev_path))
    split = load_split(resolve_path(config, config.data.split_path))

    all_positions = np.concatenate([np.asarray(train_positions), np.asarray(test_positions)], axis=0)
    center = torch.from_numpy(all_positions.mean(axis=0).astype(np.float32))
    scale = torch.from_numpy(np.maximum(np.ptp(all_positions, axis=0), 1.0).astype(np.float32))
    train_powers = split["sample_powers"][split["train_indices"]]
    log_rms_initial = float(np.median(0.5 * np.log(np.maximum(train_powers, 1e-30))))

    train_dataset = ChannelDataset(
        train_positions,
        bev,
        config.data.patch_size,
        split["train_indices"],
        channels,
    )
    val_dataset = ChannelDataset(
        train_positions,
        bev,
        config.data.patch_size,
        split["val_indices"],
        channels,
    )
    train_loader = _loader(train_dataset, config, shuffle=True)
    val_loader = _loader(val_dataset, config, shuffle=False)

    model = MapConditionedChannelField(config.model, dims, center, scale, log_rms_initial).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs_override or config.training.epochs),
        eta_min=config.training.learning_rate * 0.05,
    )
    start_epoch = 0
    best_score = -float("inf")
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint.get("best_score", best_score))

    checkpoint_dir = resolve_path(config, config.training.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    epochs = epochs_override or config.training.epochs
    best_path = checkpoint_dir / "best.pt"

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_start = time.perf_counter()
        totals: dict[str, float] = {}
        samples = 0
        for batch in train_loader:
            batch = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["position"], batch["map_patch"])
            loss, details = training_loss(outputs, batch["channel"], dims, config.training)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip_norm)
            optimizer.step()
            count = int(batch["position"].shape[0])
            samples += count
            for name, value in details.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * count
        scheduler.step()
        train_metrics = {f"train_{name}": value / samples for name, value in totals.items()}
        record: dict[str, float | int] = {
            "epoch": epoch,
            "seconds": time.perf_counter() - epoch_start,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **train_metrics,
        }
        if (epoch + 1) % config.training.validate_every == 0:
            validation = evaluate(model, val_loader, dims, config, device)
            record.update({f"val_{name}": value for name, value in validation.items()})
            score = validation["score"]
            if score > best_score:
                best_score = score
                torch.save(
                    _checkpoint_payload(model, optimizer, scheduler, epoch, best_score, config, dims),
                    best_path,
                )
        history.append(record)
        save_json(checkpoint_dir / "history.json", {"history": history, "best_score": best_score})
        metric_text = " ".join(f"{key}={value:.5g}" for key, value in record.items() if key.startswith("val_"))
        print(f"epoch={epoch + 1}/{epochs} train_loss={record['train_loss']:.5g} {metric_text}", flush=True)

    torch.save(
        _checkpoint_payload(model, optimizer, scheduler, epochs - 1, best_score, config, dims),
        checkpoint_dir / "last.pt",
    )
    return best_path


def _checkpoint_payload(
    model: MapConditionedChannelField,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_score: float,
    config: ProjectConfig,
    dims: RoundDimensions,
) -> dict[str, object]:
    raw_config = dataclasses.asdict(config)
    raw_config["source_path"] = str(raw_config["source_path"])
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "best_score": best_score,
        "config": raw_config,
        "dimensions": dataclasses.asdict(dims),
    }
