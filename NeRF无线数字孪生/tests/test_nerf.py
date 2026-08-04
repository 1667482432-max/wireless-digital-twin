from __future__ import annotations

import unittest

import torch

from nerf_wireless_dt.config import ModelConfig
from nerf_wireless_dt.data import Dimensions
from nerf_wireless_dt.metrics import score_components
from nerf_wireless_dt.model import NeRFChannelField


class NeRFTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dims = Dimensions(2, 1, 4, (0.0, 0.0, 5.0))
        self.config = ModelConfig(
            rank=3,
            ray_samples=8,
            ray_frequencies=2,
            position_frequencies=2,
            ray_hidden=16,
            feature_dim=12,
            hidden_dim=32,
            hidden_layers=2,
            dropout=0.0,
        )
        real_features = 2 * self.dims.bs_antennas * self.dims.ue_antennas * self.dims.subcarriers
        self.model = NeRFChannelField(
            self.config,
            self.dims,
            torch.tensor([0.0, 0.0, 1.5]),
            torch.tensor([100.0, 100.0, 1.0]),
            torch.zeros(real_features),
            torch.randn(real_features, self.config.rank) * 0.05,
            torch.ones(self.config.rank),
            neighbors=2,
        )

    def test_forward_backward_and_volume_weights(self) -> None:
        batch = 2
        output = self.model(
            torch.randn(batch, 3),
            torch.randn(batch, self.config.ray_samples, 9),
            torch.randn(batch, 2, self.config.rank),
            torch.randn(batch, 2),
            torch.rand(batch, 2),
            torch.randn(batch, 2, 2),
            torch.complex(torch.randn(batch, 2, 1, 4), torch.randn(batch, 2, 1, 4)),
        )
        self.assertEqual(output["channel"].shape, (batch, 2, 1, 4))
        self.assertEqual(output["channel"].dtype, torch.complex64)
        self.assertTrue(torch.all(output["ray_weights"].sum(dim=1) <= 1.0001))
        torch.mean(torch.abs(output["channel"]) ** 2).backward()
        self.assertTrue(any(parameter.grad is not None for parameter in self.model.parameters()))

    def test_identical_channel_scores_one(self) -> None:
        target = torch.complex(torch.randn(3, 2, 1, 4), torch.randn(3, 2, 1, 4))
        metrics = score_components(target.clone(), target)
        self.assertAlmostEqual(float(metrics["c1_pas"]), 1.0, places=5)
        self.assertAlmostEqual(float(metrics["c2_pdp"]), 1.0, places=5)
        self.assertAlmostEqual(float(metrics["c3_nmse"]), 0.0, places=7)
        self.assertAlmostEqual(float(metrics["score"]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
