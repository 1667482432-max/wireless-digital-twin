from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ProjectConfig, resolve_path
from .data import ChannelDataset, RoundDimensions
from .map_features import load_bev
from .model import MapConditionedChannelField
from .utils import choose_device


def predict_test_channels(
    config: ProjectConfig,
    checkpoint_path: str | Path,
    output_path: str | Path = "Round1_Test_Channel.npy",
    device_name: str = "auto",
) -> Path:
    device = choose_device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    dims = RoundDimensions(**checkpoint["dimensions"])
    state = checkpoint["model"]
    center = state["position_encoder.position_center"].cpu()
    scale = state["position_encoder.position_scale"].cpu()
    model = MapConditionedChannelField(config.model, dims, center, scale).to(device)
    model.load_state_dict(state)
    model.eval()

    positions = np.load(resolve_path(config, config.data.test_pos_path), mmap_mode="r")
    bev = load_bev(resolve_path(config, config.data.bev_path))
    dataset = ChannelDataset(positions, bev, config.data.patch_size, mode="test")
    loader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + ".partial.npy")
    output = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.complex64,
        shape=(len(positions), dims.bs_antennas, dims.ue_antennas, dims.subcarriers),
    )
    cursor = 0
    with torch.inference_mode():
        for batch in loader:
            channels = model(
                batch["position"].to(device, non_blocking=True),
                batch["map_patch"].to(device, non_blocking=True),
            )["channel"]
            values = channels.cpu().numpy().astype(np.complex64, copy=False)
            output[cursor : cursor + len(values)] = values
            cursor += len(values)
    output.flush()
    del output
    if cursor != len(positions):
        raise RuntimeError(f"Wrote {cursor} predictions for {len(positions)} positions")
    temporary.replace(target)
    verified = np.load(target, mmap_mode="r")
    expected = (500, dims.bs_antennas, dims.ue_antennas, dims.subcarriers)
    if verified.shape != expected or verified.dtype != np.complex64 or not np.isfinite(verified).all():
        raise RuntimeError(f"Invalid submission array: shape={verified.shape}, dtype={verified.dtype}")
    return target

