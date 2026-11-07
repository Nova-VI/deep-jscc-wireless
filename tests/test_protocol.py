import copy
import unittest
import torch
from p07.losses import Objective
from p07.models.jscc import JSCC
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


class ProtocolTests(unittest.TestCase):
    def test_training_dependencies_and_schedule(self):
        jobs = yaml.safe_load((ROOT / "jobs/experiments.yaml").read_text())
        self.assertEqual([j["priority"] for j in jobs], [1] * 10 + [2] * 10)
        trained = set()
        total = 0
        for job, evaluation in zip(jobs[:10], jobs[10:]):
            name = job["id"].split(":")[1]
            config = f"configs/runs/{name}.yaml"
            self.assertIn(config, job["cmd"])
            cfg = yaml.safe_load((ROOT / config).read_text())
            self.assertEqual(cfg["name"], name)
            self.assertIn(cfg["rho"], ("1/24", "1/12"))
            self.assertEqual(evaluation["id"], "eval-kodak:" + name)
            self.assertIn("--batch 1", evaluation["cmd"])
            t = cfg["train"]
            self.assertEqual(t["batch_size"] * t["grad_accum_steps"], 16)
            self.assertEqual((t["amp"], t["seed"], t["lr"]), (False, 0, 1e-4))
            self.assertIsNone(cfg["data"]["val_limit"])
            expected = "B" + name[1:] if cfg["system"] == "C" else (
                None if name.endswith("_s7") else "B_r1-24_s7")
            self.assertEqual(t["init_from"], expected)
            if expected:
                self.assertIn(expected, trained)
            limit = t.get("stop_after", t["steps"])
            if name == "B_r1-24_s7":
                self.assertEqual((limit, t["steps"]), (46000, 150000))
            else:
                self.assertEqual(limit, 10000 if cfg["system"] == "B" else 5000)
            self.assertLess(t["early_stopping"]["min_steps"], limit)
            trained.add(name)
            total += limit
        self.assertEqual(len(trained), 10)
        self.assertEqual(total, 111000)

    def test_accumulation_matches_full_batch(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        full = JSCC(stages=2, width=8, rho='1/24', channel='none')
        micro = copy.deepcopy(full)
        x = torch.rand(4, 3, 32, 32)
        objective = Objective({'mse': 1.0})
        objective(x, full(x, 7))[0].backward()
        for chunk in x.chunk(2):
            (objective(chunk, micro(chunk, 7))[0] / 2).backward()
        error = max((a.grad-b.grad).abs().max().item()
                    for a,b in zip(full.parameters(), micro.parameters()))
        self.assertLess(error, 1e-6)


if __name__ == '__main__':
    unittest.main()
