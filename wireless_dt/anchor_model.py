from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig
from .data import RoundDimensions
from .model import MapPatchEncoder, PositionEncoder, ResidualMlp


class MapAnchorPcaField(nn.Module):
    """A learned soft-neighbor interpolator over a fixed normalized PCA channel basis."""

    def __init__(
        self,
        model_config: ModelConfig,
        dims: RoundDimensions,
        position_center: torch.Tensor,
        position_scale: torch.Tensor,
        pca_mean: torch.Tensor,
        pca_components: torch.Tensor,
        pca_score_std: torch.Tensor,
        neighbors: int,
        log_rms_initial: float,
    ) -> None:
        super().__init__()
        self.rank = model_config.rank
        self.neighbors = neighbors
        self.dims = dims
        self.map_encoder = MapPatchEncoder(model_config.map_channels, model_config.map_embedding_dim)
        self.position_encoder = PositionEncoder(
            model_config.position_frequencies,
            position_center,
            position_scale,
            torch.tensor(dims.base_station, dtype=torch.float32),
        )
        input_dim = model_config.map_embedding_dim + self.position_encoder.output_dim + neighbors * (self.rank + 2)
        self.conditioner = ResidualMlp(input_dim, model_config.hidden_dim, model_config.hidden_layers, model_config.dropout)
        self.weight_head = nn.Linear(model_config.hidden_dim, neighbors)
        self.residual_head = nn.Linear(model_config.hidden_dim, self.rank)
        self.amplitude_head = nn.Linear(model_config.hidden_dim, 1)
        nn.init.zeros_(self.weight_head.weight)
        nn.init.zeros_(self.weight_head.bias)
        for parameter in self.weight_head.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("neighbor_bias", -20.0 * torch.arange(neighbors, dtype=torch.float32))
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.amplitude_head.weight)
        nn.init.constant_(self.amplitude_head.bias, log_rms_initial)
        self.register_buffer("pca_mean", pca_mean.float())
        self.register_buffer("pca_components", pca_components.float())
        self.register_buffer("pca_score_std", pca_score_std.float().clamp_min(1e-6))

    def forward(
        self,
        positions: torch.Tensor,
        map_patches: torch.Tensor,
        neighbor_scores: torch.Tensor,
        neighbor_log_rms: torch.Tensor,
        neighbor_distances: torch.Tensor,
        nearest_channel: torch.Tensor | None = None,
        decode: bool = True,
    ) -> dict[str, torch.Tensor]:
        map_embedding = self.map_encoder(map_patches)
        position_embedding = self.position_encoder(positions)
        distances = torch.log1p(neighbor_distances.clamp_min(0.0))
        context = torch.cat(
            [
                position_embedding,
                map_embedding,
                neighbor_scores.flatten(1),
                neighbor_log_rms.flatten(1),
                distances.flatten(1),
            ],
            dim=-1,
        )
        hidden = self.conditioner(context)
        weights = torch.softmax(self.weight_head(hidden) + self.neighbor_bias[None, :], dim=-1)
        base_scores = torch.sum(weights.unsqueeze(-1) * neighbor_scores, dim=1)
        normalized_scores = base_scores + 0.1 * torch.tanh(self.residual_head(hidden))
        log_rms = torch.sum(weights * neighbor_log_rms, dim=-1) + 0.1 * torch.tanh(self.amplitude_head(hidden).squeeze(-1))
        if not decode:
            return {"normalized_scores": normalized_scores, "log_rms": log_rms, "weights": weights}
        real_channel = normalized_scores * self.pca_score_std[None, :] @ self.pca_components.T + self.pca_mean[None, :]
        complex_channel = torch.view_as_complex(real_channel.reshape(real_channel.shape[0], -1, 2).contiguous())
        normalized_channel = complex_channel.reshape(-1, self.dims.bs_antennas, self.dims.ue_antennas, self.dims.subcarriers)
        scale = torch.exp(log_rms)[:, None, None, None]
        channel = normalized_channel * scale
        if nearest_channel is not None:
            nearest_real = neighbor_scores[:, 0] * self.pca_score_std[None, :] @ self.pca_components.T + self.pca_mean[None, :]
            nearest_complex = torch.view_as_complex(nearest_real.reshape(nearest_real.shape[0], -1, 2).contiguous())
            nearest_normalized = nearest_complex.reshape_as(normalized_channel)
            nearest_scale = torch.exp(neighbor_log_rms[:, 0])[:, None, None, None]
            nearest_pca = nearest_normalized * nearest_scale
            channel = channel + (nearest_channel - nearest_pca) * (scale / nearest_scale.clamp_min(1e-15))
        return {"channel": channel, "normalized_channel": normalized_channel, "normalized_scores": normalized_scores, "log_rms": log_rms, "weights": weights}
