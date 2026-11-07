"""Check video delivery/concealment semantics independently of trained models."""
import importlib.util
from pathlib import Path
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('run_separate', ROOT / 'scripts' / 'run_separate.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class DummySuite:
    def reference(self, x):
        return {}


class VideoProtocolTests(unittest.TestCase):
    def test_frame_losses_repeat_last_delivered_frame(self):
        tx = module.ClipTransmitter(module.JpegCodec(), 'test', torch.zeros(4, 3, 16, 16), DummySuite(), 8)
        fits = [(40, 100), (50, 200), (60, 300), (70, 400)]
        self.assertEqual(tx.play([False, True, False, True], fits),
                         [(0, None), (1, (1, 50, 0)), (2, (1, 50, 0)), (3, (3, 70, 0))])

    def test_closed_gop_loss_repeats_last_frame_of_previous_gop(self):
        codec = module.H264Codec.__new__(module.H264Codec)
        tx = module.ClipTransmitter(codec, 'test', torch.zeros(6, 3, 16, 16), DummySuite(), 2)
        self.assertEqual(tx.units, [[0, 1], [2, 3], [4, 5]])
        played = tx.play([True, False, True], [(30, 100), (40, 200), (50, 300)])
        self.assertEqual(played[2:4], [(2, (0, 30, 1)), (3, (0, 30, 1))])
        self.assertEqual(played[-1], (5, (2, 50, 1)))


if __name__ == '__main__':
    unittest.main()
