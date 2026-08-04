from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Dimensions:
    bs_antennas: int
    ue_antennas: int
    subcarriers: int
    base_station: tuple[float, float, float]

    @classmethod
    def load(cls, path: Path) -> "Dimensions":
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls(int(raw["M"]), int(raw["N"]), int(raw["S"]), tuple(float(x) for x in raw["X"]))


@dataclass(frozen=True)
class BevMap:
    features: np.ndarray
    x_min: float
    y_min: float
    cell_size: float

    @classmethod
    def load(cls, path: Path) -> "BevMap":
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            features = archive["features"].astype(np.float32, copy=False)
        return cls(features, float(metadata["x_min"]), float(metadata["y_min"]), float(metadata["cell_size"]))

    def sample_ray(self, endpoint: np.ndarray, base_station: np.ndarray, samples: int) -> np.ndarray:
        # NeRF samples the physical line of sight, including possible blockers.
        t = np.linspace(0.0, 1.0, samples, dtype=np.float32)
        xy = base_station[None, :2] * (1.0 - t[:, None]) + endpoint[None, :2] * t[:, None]
        cols = np.floor((xy[:, 0] - self.x_min) / self.cell_size).astype(np.int64)
        rows = np.floor((xy[:, 1] - self.y_min) / self.cell_size).astype(np.int64)
        cols = np.clip(cols, 0, self.features.shape[2] - 1)
        rows = np.clip(rows, 0, self.features.shape[1] - 1)
        map_values = self.features[:, rows, cols].T
        ray_z = base_station[2] * (1.0 - t) + float(endpoint[2]) * t
        return np.ascontiguousarray(np.column_stack([xy, ray_z, t, map_values]), dtype=np.float32)


@dataclass(frozen=True)
class PcaBasis:
    mean: np.ndarray
    components: np.ndarray
    score_std: np.ndarray
    rank: int

    @classmethod
    def load(cls, path: Path) -> "PcaBasis":
        with np.load(path, allow_pickle=False) as archive:
            if not bool(archive["normalized"]):
                raise ValueError("NeRF project requires a per-sample RMS normalized PCA basis")
            return cls(
                archive["mean"].astype(np.float32, copy=False),
                archive["components"].astype(np.float32, copy=False),
                archive["score_std"].astype(np.float32, copy=False),
                int(archive["rank"]),
            )

    def project(self, channels: np.ndarray, chunk_size: int = 4) -> tuple[np.ndarray, np.ndarray]:
        scores = np.empty((len(channels), self.rank), dtype=np.float32)
        rms_values = np.empty(len(channels), dtype=np.float32)
        for start in range(0, len(channels), chunk_size):
            values = np.asarray(channels[start : start + chunk_size], dtype=np.complex64)
            rms = np.sqrt(np.mean(np.abs(values).astype(np.float64) ** 2, axis=(1, 2, 3)))
            real = values.view(np.float32).reshape(len(values), -1) / np.maximum(rms[:, None], 1e-15)
            scores[start : start + len(values)] = (real - self.mean) @ self.components
            rms_values[start : start + len(values)] = rms
        return scores, rms_values


def nearest_neighbors(query: np.ndarray, anchors: np.ndarray, k: int, exclude_self: bool = False) -> tuple[np.ndarray, np.ndarray]:
    distances = np.sqrt(np.sum((query[:, None, :2] - anchors[None, :, :2]) ** 2, axis=-1))
    count = k + 1 if exclude_self else k
    order = np.argpartition(distances, count - 1, axis=1)[:, :count]
    ordered_distance = np.take_along_axis(distances, order, axis=1)
    local_order = np.argsort(ordered_distance, axis=1)
    order = np.take_along_axis(order, local_order, axis=1)
    ordered_distance = np.take_along_axis(distances, order, axis=1)
    if exclude_self:
        order, ordered_distance = order[:, 1:], ordered_distance[:, 1:]
    return order.astype(np.int64), ordered_distance.astype(np.float32)


class RayChannelDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        positions: np.ndarray,
        channels: np.ndarray | None,
        indices: np.ndarray,
        bev: BevMap,
        base_station: np.ndarray,
        ray_samples: int,
        anchor_positions: np.ndarray,
        anchor_channels: np.ndarray,
        anchor_indices: np.ndarray,
        neighbor_ids: np.ndarray,
        neighbor_distances: np.ndarray,
        anchor_scores: np.ndarray,
        anchor_rms: np.ndarray,
        target_scores: np.ndarray | None,
        target_rms: np.ndarray | None,
    ) -> None:
        self.positions = positions
        self.channels = channels
        self.indices = indices.astype(np.int64)
        self.bev = bev
        self.base_station = base_station.astype(np.float32)
        self.ray_samples = ray_samples
        self.anchor_positions = anchor_positions
        self.anchor_channels = anchor_channels
        self.anchor_indices = anchor_indices.astype(np.int64)
        self.neighbor_ids = neighbor_ids
        self.neighbor_distances = neighbor_distances
        self.anchor_scores = anchor_scores
        self.anchor_rms = anchor_rms
        self.target_scores = target_scores
        self.target_rms = target_rms

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        source = int(self.indices[item])
        position = np.asarray(self.positions[source], dtype=np.float32)
        neighbors = self.neighbor_ids[item]
        anchor_positions = np.asarray(self.anchor_positions[self.anchor_indices[neighbors]], dtype=np.float32)
        result = {
            "position": torch.from_numpy(position),
            "ray": torch.from_numpy(self.bev.sample_ray(position, self.base_station, self.ray_samples)),
            "neighbor_scores": torch.from_numpy(self.anchor_scores[neighbors]),
            "neighbor_log_rms": torch.from_numpy(np.log(np.maximum(self.anchor_rms[neighbors], 1e-30))),
            "neighbor_distances": torch.from_numpy(self.neighbor_distances[item]),
            "neighbor_offsets": torch.from_numpy(anchor_positions[:, :2] - position[None, :2]),
        }
        if self.channels is not None:
            result["channel"] = torch.from_numpy(np.array(self.channels[source], dtype=np.complex64, copy=True))
        nearest_source = int(self.anchor_indices[neighbors[0]])
        result["nearest_channel"] = torch.from_numpy(
            np.array(self.anchor_channels[nearest_source], dtype=np.complex64, copy=True)
        )
        if self.target_scores is not None and self.target_rms is not None:
            result["target_scores"] = torch.from_numpy(self.target_scores[item])
            result["target_log_rms"] = torch.tensor(np.log(max(float(self.target_rms[item]), 1e-30)), dtype=torch.float32)
        return result
