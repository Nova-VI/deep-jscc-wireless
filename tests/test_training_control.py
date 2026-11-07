import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
import yaml
from PIL import Image

from p07.training import ValidationMonitor
from scripts import train


class ValidationMonitorTests(unittest.TestCase):
    def monitor(self, **overrides):
        return ValidationMonitor({"enabled": True, "min_steps": 0, "patience": 2,
                                  "min_relative_improvement": 0.005, **overrides})

    def test_plateau_and_worsening_stop(self):
        for values in ([1.0, 1.0, 1.0], [1.0, 1.1, 1.2]):
            monitor = self.monitor()
            self.assertEqual([monitor.observe(i, v) for i, v in enumerate(values, 1)],
                             [False, False, True])

    def test_cumulative_small_gains_reset_patience(self):
        monitor = self.monitor(patience=4)
        for i, v in enumerate([1.0, 0.998, 0.996, 0.994], 1):
            self.assertFalse(monitor.observe(i, v))
        self.assertEqual(monitor.bad_checks, 0)
        self.assertEqual(monitor.reference, 0.994)

    def test_minimum_steps_and_disabled_policy(self):
        monitor = self.monitor(min_steps=5)
        for step in range(1, 5):
            self.assertFalse(monitor.observe(step, 1.0))
        self.assertTrue(monitor.observe(5, 1.0))
        disabled = self.monitor(enabled=False)
        for step in range(1, 8):
            self.assertFalse(disabled.observe(step, 1.0))

    def test_state_survives_resume(self):
        monitor = self.monitor()
        monitor.observe(1, 1.0)
        monitor.observe(2, 1.0)
        resumed = self.monitor()
        resumed.load_state_dict(monitor.state_dict())
        self.assertTrue(resumed.observe(3, 1.0))

    def test_invalid_measurements_are_errors_not_plateaus(self):
        for value in [math.nan, math.inf]:
            with self.assertRaises(ValueError):
                self.monitor().observe(1, value)
        monitor = self.monitor()
        monitor.observe(1, 1.0)
        with self.assertRaises(ValueError):
            monitor.observe(1, 1.0)

    def test_training_resume_reduces_lr_and_keeps_best_checkpoint(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(prefix="p07_early_stop_test_") as temporary:
            root = Path(temporary)
            for i in range(4):
                Image.new("RGB", (32, 32), color=(64 * i, 100, 150)).save(root / f"{i}.png")
            cfg = {
                "name": "early_stop_test", "system": "B", "rho": "1/24",
                "model": {"stages": 2, "width": 8},
                "channel": {"kind": "none", "snr_train": 7},
                "data": {"root": str(root), "train": "div2k",
                         "train_dir": ".", "val_dir": ".", "crop": 32,
                         "train_limit": 4, "val_limit": 2},
                "loss": {"mse": 1.0},
                "train": {"steps": 10, "batch_size": 2, "num_workers": 0, "lr": 0.001,
                          "grad_accum_steps": 2, "log_every": 1, "val_every": 1,
                          "ckpt_every": 1, "early_stopping": {
                              "enabled": True, "patience": 2, "min_steps": 0,
                              "lr_patience": 0}},
            }
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(cfg))
            argv = ["train.py", "--config", str(path), "--runs-dir", str(root / "runs"), "--device", "cpu"]
            run = root / "runs" / cfg["name"]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                with mock.patch.object(train, "validate", side_effect=[(1.0, 10.0), (1.0, 10.0), RuntimeError("interrupted")]):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        train.main()
                state = torch.load(run / "ckpt_last.pt", weights_only=False)
                self.assertEqual(state["step"], 2)
                self.assertEqual(state["early_stopping"]["bad_checks"], 1)
                with mock.patch.object(train, "validate", return_value=(1.0, 10.0)):
                    train.main()
            done = json.loads((run / "done.json").read_text())
            self.assertEqual(done["steps"], 3)
            self.assertEqual(done["configured_steps"], 10)
            self.assertEqual(done["stop_reason"], "early_stopping")
            self.assertEqual(done["best_step"], 1)
            last = torch.load(run / "ckpt_last.pt", weights_only=False)
            best = torch.load(run / "ckpt_best.pt", weights_only=False)
            self.assertEqual(last["step"], 3)
            self.assertEqual(best["step"], 1)
            self.assertLess(last["opt"]["param_groups"][0]["lr"], 0.001)
            self.assertFalse(list(run.glob("*.tmp")))

            # A compute cap must preserve the decay milestone of the longer schedule.
            cfg["name"] = "capped"
            cfg["train"]["stop_after"] = 2
            path.write_text(yaml.safe_dump(cfg))
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                train.main()
            capped = root / "runs" / "capped"
            record = json.loads((capped / "done.json").read_text())
            self.assertEqual((record["steps"], record["configured_steps"]), (2, 10))
            self.assertEqual(record["stop_reason"], "compute_budget")
            saved = torch.load(capped / "ckpt_last.pt", weights_only=True)
            self.assertEqual(saved["opt"]["param_groups"][0]["lr"], 0.001)


if __name__ == "__main__":
    unittest.main()
