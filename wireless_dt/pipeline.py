from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import ProjectConfig, resolve_path
from .data import RoundDimensions, create_split, validate_arrays
from .map_features import build_bev, load_bev, plot_scene


def prepare_project(config: ProjectConfig, force: bool = False) -> None:
    dims = RoundDimensions.from_json(resolve_path(config, config.data.setup_path))
    train_positions = np.load(resolve_path(config, config.data.train_pos_path), mmap_mode="r")
    test_positions = np.load(resolve_path(config, config.data.test_pos_path), mmap_mode="r")
    channels = np.load(resolve_path(config, config.data.train_channel_path), mmap_mode="r")
    validate_arrays(train_positions, test_positions, channels, dims)
    bev_path = resolve_path(config, config.data.bev_path)
    if force or not bev_path.exists():
        bev = build_bev(
            resolve_path(config, config.data.map_path),
            np.asarray(train_positions),
            np.asarray(test_positions),
            bev_path,
            config.data.cell_size_m,
            config.data.map_padding_m,
        )
    else:
        bev = load_bev(bev_path)
    split_path = resolve_path(config, config.data.split_path)
    if force or not split_path.exists():
        split = create_split(
            np.asarray(train_positions),
            channels,
            split_path,
            config.data.subset_size,
            config.data.val_fraction,
            config.data.zero_power_epsilon,
            config.seed,
        )
    else:
        with np.load(split_path, allow_pickle=False) as archive:
            split = {name: archive[name] for name in archive.files}
    plot_scene(
        bev,
        np.asarray(train_positions),
        np.asarray(test_positions),
        np.asarray(dims.base_station),
        resolve_path(config, "artifacts/round1_scene.png"),
    )
    print(
        f"prepared: valid={len(split['selected_indices'])} train={len(split['train_indices'])} "
        f"val={len(split['val_indices'])} invalid={len(split['invalid_indices'])}"
    )
    print(f"BEV: {bev.features.shape} -> {bev_path}")
    print(f"Scene plot: {resolve_path(config, 'artifacts/round1_scene.png')}")
