from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from .map_features import BevMap


@dataclass(frozen=True)
class RoundDimensions:
    bs_antennas: int
    bs_h: int
    bs_v: int
    bs_polarizations: int
    ue_antennas: int
    ue_h: int
    ue_v: int
    ue_polarizations: int
    subcarriers: int
    base_station: tuple[float, float, float]

    @classmethod
    def from_json(cls, path: str | Path) -> "RoundDimensions":
        with Path(path).open("r", encoding="utf-8") as handle:
            setup = json.load(handle)
        dims = cls(
            bs_antennas=int(setup["M"]),
            bs_h=int(setup["M_H"]),
            bs_v=int(setup["M_V"]),
            bs_polarizations=int(setup["M_P"]),
            ue_antennas=int(setup["N"]),
            ue_h=int(setup["N_H"]),
            ue_v=int(setup["N_V"]),
            ue_polarizations=int(setup["N_P"]),
            subcarriers=int(setup["S"]),
            base_station=tuple(float(x) for x in setup["X"]),
        )
        if dims.bs_h * dims.bs_v * dims.bs_polarizations != dims.bs_antennas:
            raise ValueError("Base-station antenna factors do not multiply to M")
        if dims.ue_h * dims.ue_v * dims.ue_polarizations != dims.ue_antennas:
            raise ValueError("UE antenna factors do not multiply to N")
        return dims


def validate_arrays(
    train_positions: np.ndarray,
    test_positions: np.ndarray,
    channels: np.ndarray,
    dims: RoundDimensions,
) -> None:
    if train_positions.shape != (channels.shape[0], 3):
        raise ValueError("Training positions and channel sample counts differ")
    if test_positions.ndim != 2 or test_positions.shape[1] != 3:
        raise ValueError("Test positions must have shape (P_test, 3)")
    expected_tail = (dims.bs_antennas, dims.ue_antennas, dims.subcarriers)
    if channels.shape[1:] != expected_tail:
        raise ValueError(f"Expected channel tail {expected_tail}, got {channels.shape[1:]}")
    if channels.dtype != np.complex64:
        raise ValueError(f"Expected complex64 channels, got {channels.dtype}")
    for name, array in (("train positions", train_positions), ("test positions", test_positions)):
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or Inf")


def find_invalid_channels(channels: np.ndarray, epsilon: float = 1e-20) -> tuple[np.ndarray, np.ndarray]:
    powers = np.empty(channels.shape[0], dtype=np.float64)
    for index in range(channels.shape[0]):
        sample = np.asarray(channels[index])
        powers[index] = float(np.mean(sample.real.astype(np.float64) ** 2 + sample.imag.astype(np.float64) ** 2))
    invalid = np.flatnonzero((~np.isfinite(powers)) | (powers <= epsilon)).astype(np.int64)
    return invalid, powers


def farthest_point_subset(positions: np.ndarray, candidates: np.ndarray, count: int, seed: int) -> np.ndarray:
    if count >= len(candidates):
        return candidates.copy()
    xy = positions[candidates, :2].astype(np.float64)
    scale = np.maximum(np.ptp(xy, axis=0), 1e-12)
    normalized = (xy - xy.min(axis=0)) / scale
    rng = np.random.default_rng(seed)
    selected_local = np.empty(count, dtype=np.int64)
    selected_local[0] = int(rng.integers(len(candidates)))
    distances = np.sum((normalized - normalized[selected_local[0]]) ** 2, axis=1)
    for step in range(1, count):
        selected_local[step] = int(np.argmax(distances))
        new_distance = np.sum((normalized - normalized[selected_local[step]]) ** 2, axis=1)
        distances = np.minimum(distances, new_distance)
    return candidates[selected_local]


def create_split(
    positions: np.ndarray,
    channels: np.ndarray,
    output_path: str | Path,
    subset_size: int | None,
    val_fraction: float,
    epsilon: float,
    seed: int,
) -> dict[str, np.ndarray]:
    invalid, powers = find_invalid_channels(channels, epsilon)
    valid = np.setdiff1d(np.arange(len(positions), dtype=np.int64), invalid, assume_unique=True)
    selected_count = len(valid) if subset_size is None else min(int(subset_size), len(valid))
    selected = farthest_point_subset(positions, valid, selected_count, seed)
    rng = np.random.default_rng(seed)
    shuffled = selected.copy()
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_fraction)))
    val_indices = np.sort(shuffled[:val_count])
    train_indices = np.sort(shuffled[val_count:])
    result = {
        "train_indices": train_indices,
        "val_indices": val_indices,
        "selected_indices": np.sort(selected),
        "invalid_indices": invalid,
        "sample_powers": powers,
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **result)
    return result


def load_split(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


class ChannelDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        positions: np.ndarray,
        bev: BevMap,
        patch_size: int,
        indices: np.ndarray | None = None,
        channels: np.ndarray | None = None,
        mode: Literal["train", "test"] = "train",
    ) -> None:
        self.positions = positions
        self.bev = bev
        self.patch_size = patch_size
        self.indices = np.arange(len(positions), dtype=np.int64) if indices is None else indices.astype(np.int64)
        self.channels = channels
        self.mode = mode
        if mode == "train" and channels is None:
            raise ValueError("Training datasets require channels")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        source_index = int(self.indices[item])
        position = np.asarray(self.positions[source_index], dtype=np.float32)
        result = {
            "index": torch.tensor(source_index, dtype=torch.int64),
            "position": torch.from_numpy(position),
            "map_patch": torch.from_numpy(self.bev.extract_patch(position, self.patch_size)),
        }
        if self.channels is not None:
            channel = np.array(self.channels[source_index], dtype=np.complex64, copy=True)
            result["channel"] = torch.from_numpy(channel)
        return result
