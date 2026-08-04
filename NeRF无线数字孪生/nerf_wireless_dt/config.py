from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    setup_path: str
    train_pos_path: str
    train_channel_path: str
    test_pos_path: str
    bev_path: str
    split_path: str
    pca_path: str


@dataclass(frozen=True)
class ModelConfig:
    rank: int = 128
    ray_samples: int = 48
    ray_frequencies: int = 6
    position_frequencies: int = 12
    ray_hidden: int = 128
    feature_dim: int = 128
    hidden_dim: int = 512
    hidden_layers: int = 5
    dropout: float = 0.02


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 8
    learning_rate: float = 5e-4
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    amplitude_weight: float = 0.02
    validate_every: int = 5


@dataclass(frozen=True)
class Config:
    seed: int
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    root: Path

    def path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (self.root / path).resolve()


def load_config(path: str | Path) -> Config:
    source = Path(path).resolve()
    with source.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return Config(
        seed=int(raw["seed"]),
        data=DataConfig(**raw["data"]),
        model=ModelConfig(**raw["model"]),
        training=TrainingConfig(**raw["training"]),
        root=source.parent.parent,
    )
