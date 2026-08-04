from __future__ import annotations

import math

import torch
from torch import nn

from .config import ModelConfig
from .data import Dimensions


def fourier_encode(values: torch.Tensor, frequencies: int) -> torch.Tensor:
    scales = (2.0 ** torch.arange(frequencies, device=values.device, dtype=values.dtype)) * math.pi
    angles = values.unsqueeze(-1) * scales
    return torch.cat([values, torch.sin(angles).flatten(-2), torch.cos(angles).flatten(-2)], dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.norm(values + self.net(values))


class RayNeRFEncoder(nn.Module):
    """NeRF alpha-compositing over physical BS-to-UE ray samples."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        encoded_xyz = 3 * (1 + 2 * config.ray_frequencies)
        # ray columns: xyz, normalized ray coordinate t, and five BEV channels.
        input_dim = encoded_xyz + 1 + 5
        self.frequencies = config.ray_frequencies
        self.sample_mlp = nn.Sequential(
            nn.Linear(input_dim, config.ray_hidden),
            nn.SiLU(),
            nn.Linear(config.ray_hidden, config.ray_hidden),
            nn.SiLU(),
        )
        self.density_head = nn.Linear(config.ray_hidden, 1)
        self.feature_head = nn.Linear(config.ray_hidden, config.feature_dim)

    def forward(self, ray: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xyz = ray[..., :3]
        scale = torch.tensor([100.0, 100.0, 30.0], device=ray.device, dtype=ray.dtype)
        xyz_encoded = fourier_encode(xyz / scale, self.frequencies)
        hidden = self.sample_mlp(torch.cat([xyz_encoded, ray[..., 3:]], dim=-1))
        sigma = torch.nn.functional.softplus(self.density_head(hidden).squeeze(-1))
        delta = torch.linalg.vector_norm(ray[:, 1:, :3] - ray[:, :-1, :3], dim=-1)
        delta = torch.cat([delta, delta[:, -1:]], dim=-1).clamp_min(1e-4)
        alpha = 1.0 - torch.exp(-sigma * delta)
        transmittance = torch.cumprod(
            torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-7], dim=1), dim=1
        )[:, :-1]
        weights = alpha * transmittance
        features = torch.sum(weights.unsqueeze(-1) * self.feature_head(hidden), dim=1)
        return features, weights


class NeRFChannelField(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        dims: Dimensions,
        position_center: torch.Tensor,
        position_scale: torch.Tensor,
        pca_mean: torch.Tensor,
        pca_components: torch.Tensor,
        pca_score_std: torch.Tensor,
        neighbors: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.dims = dims
        self.neighbors = neighbors
        self.ray_encoder = RayNeRFEncoder(config)
        self.register_buffer("position_center", position_center.float())
        self.register_buffer("position_scale", position_scale.float().clamp_min(1.0))
        self.register_buffer("base_station", torch.tensor(dims.base_station, dtype=torch.float32))
        self.register_buffer("pca_mean", pca_mean.float())
        self.register_buffer("pca_components", pca_components.float())
        self.register_buffer("pca_score_std", pca_score_std.float().clamp_min(1e-6))
        position_dim = 3 * (1 + 2 * config.position_frequencies) + 3
        anchor_dim = neighbors * (config.rank + 4)
        input_dim = config.feature_dim + position_dim + anchor_dim
        self.input = nn.Sequential(nn.Linear(input_dim, config.hidden_dim), nn.SiLU())
        self.blocks = nn.Sequential(*[ResidualBlock(config.hidden_dim, config.dropout) for _ in range(config.hidden_layers)])
        self.score_head = nn.Linear(config.hidden_dim, config.rank)
        self.rms_head = nn.Linear(config.hidden_dim, 1)
        nn.init.zeros_(self.score_head.weight)
        nn.init.zeros_(self.score_head.bias)
        nn.init.zeros_(self.rms_head.weight)
        nn.init.zeros_(self.rms_head.bias)

    def _position_features(self, positions: torch.Tensor) -> torch.Tensor:
        normalized = (positions - self.position_center) / self.position_scale
        relative = positions - self.base_station
        range_xy = torch.linalg.vector_norm(relative[:, :2], dim=-1, keepdim=True) / 100.0
        angle = torch.atan2(relative[:, 1:2], relative[:, 0:1])
        return torch.cat([fourier_encode(normalized, self.config.position_frequencies), range_xy, torch.sin(angle), torch.cos(angle)], dim=-1)

    def forward(
        self,
        positions: torch.Tensor,
        ray: torch.Tensor,
        neighbor_scores: torch.Tensor,
        neighbor_log_rms: torch.Tensor,
        neighbor_distances: torch.Tensor,
        neighbor_offsets: torch.Tensor,
        nearest_channel: torch.Tensor | None = None,
        decode: bool = True,
    ) -> dict[str, torch.Tensor]:
        ray_features, ray_weights = self.ray_encoder(ray)
        anchor_context = torch.cat(
            [neighbor_scores, torch.log1p(neighbor_distances).unsqueeze(-1), neighbor_offsets / 100.0, neighbor_log_rms.unsqueeze(-1)],
            dim=-1,
        ).flatten(1)
        hidden = self.blocks(self.input(torch.cat([self._position_features(positions), ray_features, anchor_context], dim=-1)))
        normalized_scores = neighbor_scores[:, 0] + 0.1 * torch.tanh(self.score_head(hidden))
        log_rms = neighbor_log_rms[:, 0] + 0.1 * torch.tanh(self.rms_head(hidden).squeeze(-1))
        result = {"normalized_scores": normalized_scores, "log_rms": log_rms, "ray_weights": ray_weights}
        if not decode:
            return result
        scores = normalized_scores * self.pca_score_std
        real = scores @ self.pca_components.T + self.pca_mean
        normalized = torch.view_as_complex(real.reshape(real.shape[0], -1, 2).contiguous())
        normalized = normalized.reshape(-1, self.dims.bs_antennas, self.dims.ue_antennas, self.dims.subcarriers)
        scale = torch.exp(log_rms)[:, None, None, None]
        channel = normalized * scale
        if nearest_channel is not None:
            nearest_scores = neighbor_scores[:, 0] * self.pca_score_std
            nearest_real = nearest_scores @ self.pca_components.T + self.pca_mean
            nearest_norm = torch.view_as_complex(nearest_real.reshape(nearest_real.shape[0], -1, 2).contiguous())
            nearest_norm = nearest_norm.reshape_as(normalized)
            nearest_scale = torch.exp(neighbor_log_rms[:, 0])[:, None, None, None]
            channel = channel + (nearest_channel - nearest_norm * nearest_scale) * (scale / nearest_scale.clamp_min(1e-15))
        result.update({"channel": channel, "normalized_channel": normalized})
        return result
