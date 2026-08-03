from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataConfig:
    setup_path: str
    map_path: str
    train_pos_path: str
    train_channel_path: str
    test_pos_path: str
    bev_path: str
    split_path: str
    cell_size_m: float = 1.0
    map_padding_m: float = 20.0
    patch_size: int = 33
    subset_size: int | None = None
    val_fraction: float = 0.2
    zero_power_epsilon: float = 0.0
    pca_path: str = "artifacts/channel_pca.npz"


@dataclass(frozen=True)
class ModelConfig:
    decoder: str = "dense"
    rank: int = 64
    map_channels: int = 5
    map_embedding_dim: int = 96
    position_frequencies: int = 8
    hidden_dim: int = 256
    hidden_layers: int = 4
    dropout: float = 0.05


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 2
    num_workers: int = 0
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    amp: bool = False
    pas_weight: float = 0.3
    pdp_weight: float = 0.3
    h_weight: float = 0.4
    amplitude_weight: float = 0.05
    validate_every: int = 1
    checkpoint_dir: str = "artifacts/checkpoints"


@dataclass(frozen=True)
class ProjectConfig:
    seed: int
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    source_path: Path


def load_config(path: str | Path) -> ProjectConfig:
    source_path = Path(path).resolve()
    with source_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = json.load(handle)
    return ProjectConfig(
        seed=int(raw["seed"]),
        data=DataConfig(**raw["data"]),
        model=ModelConfig(**raw["model"]),
        training=TrainingConfig(**raw["training"]),
        source_path=source_path,
    )


def resolve_path(config: ProjectConfig, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (config.source_path.parent.parent / path).resolve()
