from __future__ import annotations

import math

import torch
from torch import nn

from .config import ModelConfig
from .data import RoundDimensions


class MapPatchEncoder(nn.Module):
    def __init__(self, in_channels: int, embedding_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, embedding_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.network(patches).flatten(1)


class PositionEncoder(nn.Module):
    def __init__(
        self,
        frequencies: int,
        position_center: torch.Tensor,
        position_scale: torch.Tensor,
        base_station: torch.Tensor,
    ) -> None:
        super().__init__()
        self.frequencies = frequencies
        self.register_buffer("position_center", position_center.float())
        self.register_buffer("position_scale", position_scale.float().clamp_min(1e-6))
        self.register_buffer("base_station", base_station.float())
        bands = (2.0 ** torch.arange(frequencies, dtype=torch.float32)) * math.pi
        self.register_buffer("bands", bands)

    @property
    def output_dim(self) -> int:
        return 6 + 4 * self.frequencies

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        normalized = (positions - self.position_center) / self.position_scale
        xy = normalized[:, :2]
        angles = xy[:, :, None] * self.bands[None, None, :]
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(1)
        relative_xy = positions[:, :2] - self.base_station[None, :2]
        distance = torch.linalg.vector_norm(relative_xy, dim=-1, keepdim=True)
        distance_scale = torch.linalg.vector_norm(self.position_scale[:2]).clamp_min(1e-6)
        bearing = torch.atan2(relative_xy[:, 1:2], relative_xy[:, 0:1])
        physical = torch.cat(
            [
                xy,
                normalized[:, 2:3],
                distance / distance_scale,
                torch.sin(bearing),
                torch.cos(bearing),
            ],
            dim=-1,
        )
        return torch.cat([physical, fourier], dim=-1)


class ResidualMlp(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.input = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            for _ in range(layers)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self.input(values)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return hidden


class ComplexCpDecoder(nn.Module):
    def __init__(self, rank: int, dims: RoundDimensions) -> None:
        super().__init__()
        self.rank = rank
        self.dims = dims
        self.bs_factor = nn.Parameter(torch.randn(rank, dims.bs_antennas, 2) * 0.05)
        self.ue_factor = nn.Parameter(torch.randn(rank, dims.ue_antennas, 2) * 0.05)
        self.frequency_factor = nn.Parameter(torch.randn(rank, dims.subcarriers, 2) * 0.05)

    @staticmethod
    def _complex_normalized(parameter: torch.Tensor) -> torch.Tensor:
        value = torch.view_as_complex(parameter.contiguous())
        return value / torch.linalg.vector_norm(value, dim=-1, keepdim=True).clamp_min(1e-8)

    def forward(self, coefficients: torch.Tensor) -> torch.Tensor:
        bs = self._complex_normalized(self.bs_factor)
        ue = self._complex_normalized(self.ue_factor)
        frequency = self._complex_normalized(self.frequency_factor)
        channel = torch.einsum("br,rm,rn,rs->bmns", coefficients, bs, ue, frequency)
        rms = torch.sqrt(torch.mean(torch.abs(channel) ** 2, dim=(1, 2, 3), keepdim=True).clamp_min(1e-12))
        return channel / rms


class DenseComplexDecoder(nn.Module):
    def __init__(self, rank: int, dims: RoundDimensions) -> None:
        super().__init__()
        self.rank = rank
        self.dims = dims
        output_size = dims.bs_antennas * dims.ue_antennas * dims.subcarriers
        self.basis = nn.Parameter(torch.randn(rank, output_size, 2) * (output_size**-0.5))

    def forward(self, coefficients: torch.Tensor) -> torch.Tensor:
        basis = torch.view_as_complex(self.basis.contiguous())
        basis = basis / torch.linalg.vector_norm(basis, dim=-1, keepdim=True).clamp_min(1e-8)
        channel = coefficients @ basis
        channel = channel.reshape(
            -1,
            self.dims.bs_antennas,
            self.dims.ue_antennas,
            self.dims.subcarriers,
        )
        rms = torch.sqrt(torch.mean(torch.abs(channel) ** 2, dim=(1, 2, 3), keepdim=True).clamp_min(1e-12))
        return channel / rms


class MapConditionedChannelField(nn.Module):
    def __init__(
        self,
        model_config: ModelConfig,
        dims: RoundDimensions,
        position_center: torch.Tensor,
        position_scale: torch.Tensor,
        log_rms_initial: float = -12.0,
    ) -> None:
        super().__init__()
        self.model_config = model_config
        self.dims = dims
        base_station = torch.tensor(dims.base_station, dtype=torch.float32)
        self.map_encoder = MapPatchEncoder(model_config.map_channels, model_config.map_embedding_dim)
        self.position_encoder = PositionEncoder(
            model_config.position_frequencies,
            position_center,
            position_scale,
            base_station,
        )
        combined_dim = model_config.map_embedding_dim + self.position_encoder.output_dim
        self.conditioner = ResidualMlp(
            combined_dim,
            model_config.hidden_dim,
            model_config.hidden_layers,
            model_config.dropout,
        )
        self.coefficient_head = nn.Linear(model_config.hidden_dim, model_config.rank * 2)
        self.log_rms_head = nn.Linear(model_config.hidden_dim, 1)
        nn.init.zeros_(self.log_rms_head.weight)
        nn.init.constant_(self.log_rms_head.bias, log_rms_initial)
        if model_config.decoder == "dense":
            self.decoder = DenseComplexDecoder(model_config.rank, dims)
        elif model_config.decoder == "cp":
            self.decoder = ComplexCpDecoder(model_config.rank, dims)
        else:
            raise ValueError(f"Unsupported decoder: {model_config.decoder}")

    def forward(self, positions: torch.Tensor, map_patches: torch.Tensor) -> dict[str, torch.Tensor]:
        map_embedding = self.map_encoder(map_patches)
        position_embedding = self.position_encoder(positions)
        hidden = self.conditioner(torch.cat([position_embedding, map_embedding], dim=-1))
        coefficient_parts = self.coefficient_head(hidden).view(-1, self.model_config.rank, 2)
        coefficients = torch.view_as_complex(coefficient_parts.contiguous())
        normalized_channel = self.decoder(coefficients)
        log_rms = self.log_rms_head(hidden).squeeze(-1).clamp(-30.0, -5.0)
        channel = normalized_channel * torch.exp(log_rms)[:, None, None, None]
        return {
            "channel": channel,
            "normalized_channel": normalized_channel,
            "log_rms": log_rms,
        }


class PcaCoordinateField(nn.Module):
    """Coordinate MLP with a fixed PCA decoder for the reproducible baseline."""

    def __init__(
        self,
        model_config: ModelConfig,
        dims: RoundDimensions,
        position_center: torch.Tensor,
        position_scale: torch.Tensor,
        pca_mean: torch.Tensor,
        pca_components: torch.Tensor,
        pca_score_std: torch.Tensor,
        log_rms_initial: float = -12.0,
    ) -> None:
        super().__init__()
        self.model_config = model_config
        self.dims = dims
        self.position_encoder = PositionEncoder(
            model_config.position_frequencies,
            position_center,
            position_scale,
            torch.tensor(dims.base_station, dtype=torch.float32),
        )
        self.conditioner = ResidualMlp(
            self.position_encoder.output_dim,
            model_config.hidden_dim,
            model_config.hidden_layers,
            model_config.dropout,
        )
        self.score_head = nn.Linear(model_config.hidden_dim, model_config.rank)
        self.log_rms_head = nn.Linear(model_config.hidden_dim, 1)
        nn.init.zeros_(self.log_rms_head.weight)
        nn.init.constant_(self.log_rms_head.bias, log_rms_initial)
        self.register_buffer("pca_mean", pca_mean.float())
        self.register_buffer("pca_components", pca_components.float())
        self.register_buffer("pca_score_std", pca_score_std.float().clamp_min(1e-6))

    def forward(self, positions: torch.Tensor, decode: bool = True) -> dict[str, torch.Tensor]:
        hidden = self.conditioner(self.position_encoder(positions))
        normalized_scores = self.score_head(hidden)
        scores = normalized_scores * self.pca_score_std[None, :]
        log_rms = self.log_rms_head(hidden).squeeze(-1).clamp(-30.0, -5.0)
        if not decode:
            return {"scores": scores, "normalized_scores": normalized_scores, "log_rms": log_rms}
        real_channel = scores @ self.pca_components.T + self.pca_mean[None, :]
        complex_channel = torch.view_as_complex(real_channel.reshape(real_channel.shape[0], -1, 2).contiguous())
        normalized_channel = complex_channel.reshape(
            -1,
            self.dims.bs_antennas,
            self.dims.ue_antennas,
            self.dims.subcarriers,
        )
        channel = normalized_channel * torch.exp(log_rms)[:, None, None, None]
        return {
            "channel": channel,
            "normalized_channel": normalized_channel,
            "scores": scores,
            "normalized_scores": normalized_scores,
            "log_rms": log_rms,
        }
