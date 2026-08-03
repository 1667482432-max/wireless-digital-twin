from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class PcaBasis:
    mean: np.ndarray
    components: np.ndarray
    score_std: np.ndarray
    rank: int
    normalized: bool = False

    @property
    def real_features(self) -> int:
        return int(self.mean.shape[0])

    @property
    def complex_features(self) -> int:
        return self.real_features // 2

    def project(self, channels: np.ndarray, chunk_size: int = 8) -> np.ndarray:
        result = np.empty((len(channels), self.rank), dtype=np.float32)
        for start in range(0, len(channels), chunk_size):
            values = np.asarray(channels[start : start + chunk_size], dtype=np.complex64)
            real_values = values.view(np.float32).reshape(len(values), -1)
            if self.normalized:
                rms = np.sqrt(np.mean(real_values.astype(np.float64) ** 2, axis=1, keepdims=True) * 2.0)
                real_values = real_values / np.maximum(rms, 1e-15)
            result[start : start + len(values)] = (real_values - self.mean) @ self.components
        return result

    def reconstruct(
        self,
        scores: np.ndarray,
        shape: tuple[int, int, int],
        rms: np.ndarray | None = None,
    ) -> np.ndarray:
        real_values = np.asarray(scores, dtype=np.float32) @ self.components.T + self.mean
        channels = np.ascontiguousarray(real_values).view(np.complex64).reshape(len(scores), *shape)
        if self.normalized:
            if rms is None:
                raise ValueError("Normalized PCA reconstruction requires per-sample RMS")
            channels = channels * np.asarray(rms, dtype=np.float32).reshape(-1, 1, 1, 1)
        return channels.astype(np.complex64, copy=False)


def fit_pca_basis(
    channels: np.ndarray,
    fit_indices: np.ndarray,
    rank: int,
    output_path: str | Path,
    niter: int = 2,
    threads: int = 8,
    normalize_samples: bool = True,
) -> PcaBasis:
    torch.set_num_threads(threads)
    values = np.asarray(channels[fit_indices], dtype=np.complex64)
    real_values = values.view(np.float32).reshape(len(values), -1).copy()
    if normalize_samples:
        rms = np.sqrt(np.mean(real_values.astype(np.float64) ** 2, axis=1, keepdims=True) * 2.0)
        real_values /= np.maximum(rms, 1e-15)
    matrix = torch.from_numpy(real_values)
    if rank >= len(fit_indices):
        raise ValueError("PCA rank must be smaller than the number of fitting samples")
    _, singular_values, components = torch.pca_lowrank(matrix, q=rank, center=True, niter=niter)
    mean = matrix.mean(dim=0).numpy().astype(np.float32)
    component_values = components.numpy().astype(np.float32)
    scores = (matrix - torch.from_numpy(mean)) @ components
    score_std = scores.std(dim=0).clamp_min(1e-6).numpy().astype(np.float32)
    basis = PcaBasis(mean, component_values, score_std, rank, normalize_samples)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target,
        mean=basis.mean,
        components=basis.components,
        score_std=basis.score_std,
        rank=np.int64(rank),
        singular_values=singular_values.numpy().astype(np.float32),
        normalized=np.bool_(normalize_samples),
    )
    return basis


def load_pca_basis(path: str | Path) -> PcaBasis:
    with np.load(path, allow_pickle=False) as archive:
        return PcaBasis(
            mean=archive["mean"].astype(np.float32, copy=False),
            components=archive["components"].astype(np.float32, copy=False),
            score_std=archive["score_std"].astype(np.float32, copy=False),
            rank=int(archive["rank"]),
            normalized=bool(archive["normalized"]) if "normalized" in archive.files else False,
        )
