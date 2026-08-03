from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from wireless_dt.config import ModelConfig
from wireless_dt.data import RoundDimensions, create_split, find_invalid_channels
from wireless_dt.map_features import BevMap
from wireless_dt.metrics import score_components
from wireless_dt.model import MapConditionedChannelField
from wireless_dt.pca import PcaBasis


def small_dimensions() -> RoundDimensions:
    return RoundDimensions(
        bs_antennas=4,
        bs_h=2,
        bs_v=2,
        bs_polarizations=1,
        ue_antennas=2,
        ue_h=1,
        ue_v=2,
        ue_polarizations=1,
        subcarriers=8,
        base_station=(0.0, 0.0, 5.0),
    )


class CoreTests(unittest.TestCase):
    def test_metrics_are_exact_for_identical_channels(self) -> None:
        generator = torch.Generator().manual_seed(7)
        real = torch.randn(2, 4, 2, 8, generator=generator)
        imag = torch.randn(2, 4, 2, 8, generator=generator)
        target = torch.complex(real, imag)
        metrics = score_components(target.clone(), target, small_dimensions())
        self.assertAlmostEqual(float(metrics["c1_pas"]), 1.0, places=5)
        self.assertAlmostEqual(float(metrics["c2_pdp"]), 1.0, places=5)
        self.assertAlmostEqual(float(metrics["c3_nmse"]), 0.0, places=7)
        self.assertAlmostEqual(float(metrics["score"]), 1.0, places=5)

    def test_pas_and_pdp_follow_flat_fft_convention(self) -> None:
        generator = torch.Generator().manual_seed(11)
        channel = torch.complex(
            torch.randn(2, 4, 2, 8, generator=generator),
            torch.randn(2, 4, 2, 8, generator=generator),
        )
        from wireless_dt.metrics import pas_spectrum, pdp_spectrum

        expected_pas = (torch.abs(torch.fft.fft(channel, dim=1, norm="ortho")) ** 2).permute(0, 2, 3, 1)
        expected_pdp = torch.abs(torch.fft.fft(channel, dim=-1, norm="ortho")) ** 2
        torch.testing.assert_close(pas_spectrum(channel, small_dimensions()), expected_pas)
        torch.testing.assert_close(pdp_spectrum(channel), expected_pdp)

    def test_spectral_cosine_is_scale_invariant_for_small_channels(self) -> None:
        generator = torch.Generator().manual_seed(13)
        channel = torch.complex(
            torch.randn(2, 4, 2, 8, generator=generator),
            torch.randn(2, 4, 2, 8, generator=generator),
        ) * 1e-6
        metrics = score_components(channel * 2.5, channel, small_dimensions())
        self.assertAlmostEqual(float(metrics["c1_pas"]), 1.0, places=5)
        self.assertAlmostEqual(float(metrics["c2_pdp"]), 1.0, places=5)

    def test_model_forward_and_backward(self) -> None:
        config = ModelConfig(
            rank=3,
            map_channels=5,
            map_embedding_dim=16,
            position_frequencies=2,
            hidden_dim=32,
            hidden_layers=2,
            dropout=0.0,
        )
        model = MapConditionedChannelField(
            config,
            small_dimensions(),
            torch.tensor([0.0, 0.0, 1.5]),
            torch.tensor([100.0, 100.0, 1.0]),
        )
        output = model(torch.randn(2, 3), torch.randn(2, 5, 9, 9))
        self.assertEqual(output["channel"].shape, (2, 4, 2, 8))
        self.assertEqual(output["channel"].dtype, torch.complex64)
        loss = torch.mean(torch.abs(output["channel"]) ** 2) + output["log_rms"].mean()
        loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_only_strict_zero_channels_are_invalid(self) -> None:
        channels = np.ones((5, 4, 2, 8), dtype=np.complex64)
        channels[1] = 0
        channels[2] *= np.complex64(1e-12)
        invalid, _ = find_invalid_channels(channels, epsilon=0.0)
        np.testing.assert_array_equal(invalid, np.array([1]))

    def test_split_and_map_patch(self) -> None:
        positions = np.column_stack(
            [np.linspace(0, 9, 10), np.linspace(-5, 4, 10), np.full(10, 1.5)]
        )
        channels = np.ones((10, 4, 2, 8), dtype=np.complex64)
        channels[3] = 0
        bev = BevMap(np.ones((5, 8, 8), dtype=np.float32), -2.0, -6.0, 1.0, ("a", "b", "c", "d", "e"))
        self.assertEqual(bev.extract_patch(positions[0], 5).shape, (5, 5, 5))
        with tempfile.TemporaryDirectory() as directory:
            split = create_split(positions, channels, Path(directory) / "split.npz", 6, 0.25, 0.0, 1)
        self.assertNotIn(3, split["selected_indices"])
        self.assertEqual(len(split["train_indices"]) + len(split["val_indices"]), 6)

    def test_pca_complex_reconstruction_shape(self) -> None:
        mean = np.arange(16, dtype=np.float32)
        components = np.zeros((16, 2), dtype=np.float32)
        components[0, 0] = 1.0
        components[1, 1] = 1.0
        basis = PcaBasis(mean, components, np.ones(2, dtype=np.float32), rank=2, normalized=False)
        reconstructed = basis.reconstruct(np.zeros((3, 2), dtype=np.float32), (2, 2, 2))
        self.assertEqual(reconstructed.shape, (3, 2, 2, 2))
        self.assertEqual(reconstructed.dtype, np.complex64)


if __name__ == "__main__":
    unittest.main()
