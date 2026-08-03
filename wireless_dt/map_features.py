from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class BevMap:
    features: np.ndarray
    x_min: float
    y_min: float
    cell_size: float
    channel_names: tuple[str, ...]

    @property
    def height(self) -> int:
        return int(self.features.shape[1])

    @property
    def width(self) -> int:
        return int(self.features.shape[2])

    @property
    def x_max(self) -> float:
        return self.x_min + self.width * self.cell_size

    @property
    def y_max(self) -> float:
        return self.y_min + self.height * self.cell_size

    def extract_patch(self, position: np.ndarray, patch_size: int) -> np.ndarray:
        if patch_size % 2 != 1:
            raise ValueError("patch_size must be odd")
        col = int(np.floor((float(position[0]) - self.x_min) / self.cell_size))
        row = int(np.floor((float(position[1]) - self.y_min) / self.cell_size))
        radius = patch_size // 2
        padded = np.pad(
            self.features,
            ((0, 0), (radius, radius), (radius, radius)),
            mode="constant",
        )
        row = int(np.clip(row, 0, self.height - 1))
        col = int(np.clip(col, 0, self.width - 1))
        return np.ascontiguousarray(
            padded[:, row : row + patch_size, col : col + patch_size],
            dtype=np.float32,
        )


def read_ply_header(path: str | Path) -> tuple[int, int]:
    with Path(path).open("rb") as handle:
        header_lines: list[str] = []
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("PLY header ended before end_header")
            decoded = line.decode("ascii").strip()
            header_lines.append(decoded)
            if decoded == "end_header":
                break
        offset = handle.tell()

    if "format binary_little_endian 1.0" not in header_lines:
        raise ValueError("Only binary_little_endian PLY files are supported")
    vertex_line = next((line for line in header_lines if line.startswith("element vertex ")), None)
    if vertex_line is None:
        raise ValueError("PLY has no vertex count")
    properties = [line for line in header_lines if line.startswith("property ")]
    expected = [
        "property double x",
        "property double y",
        "property double z",
        "property double nx",
        "property double ny",
        "property double nz",
    ]
    if properties != expected:
        raise ValueError(f"Unexpected PLY vertex properties: {properties}")
    return offset, int(vertex_line.split()[-1])


def build_bev(
    map_path: str | Path,
    train_positions: np.ndarray,
    test_positions: np.ndarray,
    output_path: str | Path,
    cell_size: float = 1.0,
    padding: float = 20.0,
    chunk_size: int = 250_000,
) -> BevMap:
    positions = np.concatenate([train_positions[:, :2], test_positions[:, :2]], axis=0)
    x_min = float(np.floor((positions[:, 0].min() - padding) / cell_size) * cell_size)
    x_max = float(np.ceil((positions[:, 0].max() + padding) / cell_size) * cell_size)
    y_min = float(np.floor((positions[:, 1].min() - padding) / cell_size) * cell_size)
    y_max = float(np.ceil((positions[:, 1].max() + padding) / cell_size) * cell_size)
    width = int(round((x_max - x_min) / cell_size))
    height = int(round((y_max - y_min) / cell_size))

    count = np.zeros(height * width, dtype=np.int64)
    sum_z = np.zeros(height * width, dtype=np.float64)
    max_z = np.full(height * width, -np.inf, dtype=np.float64)
    sum_abs_nz = np.zeros(height * width, dtype=np.float64)
    sum_vertical = np.zeros(height * width, dtype=np.float64)

    offset, vertex_count = read_ply_header(map_path)
    vertices = np.memmap(
        map_path,
        mode="r",
        dtype="<f8",
        offset=offset,
        shape=(vertex_count, 6),
    )
    for start in range(0, vertex_count, chunk_size):
        chunk = np.asarray(vertices[start : start + chunk_size])
        cols = np.floor((chunk[:, 0] - x_min) / cell_size).astype(np.int64)
        rows = np.floor((chunk[:, 1] - y_min) / cell_size).astype(np.int64)
        valid = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        if not np.any(valid):
            continue
        flat = rows[valid] * width + cols[valid]
        z = chunk[valid, 2]
        abs_nz = np.abs(chunk[valid, 5])
        np.add.at(count, flat, 1)
        np.add.at(sum_z, flat, z)
        np.maximum.at(max_z, flat, z)
        np.add.at(sum_abs_nz, flat, abs_nz)
        np.add.at(sum_vertical, flat, 1.0 - abs_nz)

    occupied = count > 0
    mean_z = np.zeros_like(sum_z)
    mean_abs_nz = np.zeros_like(sum_abs_nz)
    mean_vertical = np.zeros_like(sum_vertical)
    mean_z[occupied] = sum_z[occupied] / count[occupied]
    mean_abs_nz[occupied] = sum_abs_nz[occupied] / count[occupied]
    mean_vertical[occupied] = sum_vertical[occupied] / count[occupied]
    max_z[~occupied] = 0.0
    height_scale = max(float(max_z.max()), 1.0)
    density = np.log1p(count.astype(np.float64))
    density /= max(float(density.max()), 1.0)

    features = np.stack(
        [
            density,
            max_z / height_scale,
            mean_z / height_scale,
            mean_abs_nz,
            mean_vertical,
        ],
        axis=0,
    ).reshape(5, height, width).astype(np.float32)
    channel_names = ("log_density", "max_height", "mean_height", "horizontal", "vertical")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "x_min": x_min,
        "y_min": y_min,
        "cell_size": cell_size,
        "height_scale": height_scale,
        "vertex_count": vertex_count,
        "channel_names": channel_names,
    }
    np.savez_compressed(target, features=features, metadata=json.dumps(metadata))
    return BevMap(features, x_min, y_min, cell_size, channel_names)


def load_bev(path: str | Path) -> BevMap:
    with np.load(path, allow_pickle=False) as archive:
        features = archive["features"].astype(np.float32, copy=False)
        metadata = json.loads(str(archive["metadata"]))
    return BevMap(
        features=features,
        x_min=float(metadata["x_min"]),
        y_min=float(metadata["y_min"]),
        cell_size=float(metadata["cell_size"]),
        channel_names=tuple(metadata["channel_names"]),
    )


def plot_scene(
    bev: BevMap,
    train_positions: np.ndarray,
    test_positions: np.ndarray,
    base_station: np.ndarray,
    output_path: str | Path,
) -> None:
    target = Path(output_path)
    cache_dir = target.parent / ".matplotlib"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    extent = [bev.x_min, bev.x_max, bev.y_min, bev.y_max]
    ax.imshow(bev.features[1], origin="lower", extent=extent, cmap="gray_r", alpha=0.8)
    ax.scatter(
        train_positions[:, 0],
        train_positions[:, 1],
        s=8,
        c="#157A6E",
        label=f"Train ({len(train_positions)})",
        alpha=0.72,
    )
    ax.scatter(
        test_positions[:, 0],
        test_positions[:, 1],
        s=14,
        c="#D1495B",
        label=f"Test ({len(test_positions)})",
        alpha=0.8,
    )
    ax.scatter(base_station[0], base_station[1], s=120, c="#F5B700", marker="*", edgecolors="black", label="BS (50, 0, 25)")
    ax.set_title("Round 1 map, sampling positions, and base station")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best", frameon=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)
