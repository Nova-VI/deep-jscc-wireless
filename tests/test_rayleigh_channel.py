"""Physical limit checks for the optional fading-channel experiment."""
import unittest
from unittest.mock import patch
import torch
from p07.comm.channel import rayleigh, power_normalize


class RayleighChannelTests(unittest.TestCase):
    def test_perfect_csi_recovers_symbols_at_negligible_noise(self):
        generator = torch.Generator().manual_seed(318)
        real = torch.randn(16, 128, generator=generator)
        imag = torch.randn(16, 128, generator=generator)
        transmitted = power_normalize(torch.complex(real, imag))
        received = rayleigh(transmitted, 120, generator=generator)
        self.assertTrue(torch.allclose(received, transmitted, atol=2e-5, rtol=2e-5))
        self.assertTrue(torch.allclose(transmitted.abs().square().mean(1), torch.ones(16), atol=1e-6))

    def test_zero_channel_gain_is_a_finite_outage_under_mmse(self):
        transmitted = torch.ones(2, 32, dtype=torch.complex64)
        with patch('p07.comm.channel.complex_gaussian', side_effect=[
                torch.zeros(2, 1, dtype=torch.complex64),
                torch.ones(2, 32, dtype=torch.complex64)]):
            received = rayleigh(transmitted, 7)
        self.assertTrue(torch.isfinite(received).all())
        self.assertTrue(torch.equal(received, torch.zeros_like(received)))


if __name__ == '__main__':
    unittest.main()
