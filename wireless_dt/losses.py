from __future__ import annotations

import torch

from .config import TrainingConfig
from .data import RoundDimensions
from .metrics import channel_nmse_per_sample, score_components


def training_loss(
    outputs: dict[str, torch.Tensor],
    target: torch.Tensor,
    dims: RoundDimensions,
    config: TrainingConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    metrics = score_components(outputs["channel"], target, dims)
    target_rms = torch.sqrt(torch.mean(torch.abs(target) ** 2, dim=(1, 2, 3)).clamp_min(1e-30))
    target_log_rms = torch.log(target_rms)
    amplitude_loss = torch.mean((outputs["log_rms"] - target_log_rms) ** 2)
    # Raw per-sample NMSE can be enormous for the valid but extremely weak channels.
    # log1p keeps their gradients useful without allowing them to erase PAS/PDP learning.
    robust_h_loss = torch.mean(torch.log1p(channel_nmse_per_sample(outputs["channel"], target)))
    loss = (
        config.h_weight * robust_h_loss
        + config.pas_weight * (1.0 - metrics["c1_pas"])
        + config.pdp_weight * (1.0 - metrics["c2_pdp"])
        + config.amplitude_weight * amplitude_loss
    )
    details = {**metrics, "robust_h_loss": robust_h_loss, "amplitude_mse": amplitude_loss, "loss": loss}
    return loss, details
