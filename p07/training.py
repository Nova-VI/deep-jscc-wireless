"""Validation-based stopping state, independent of training-batch fluctuations."""

from __future__ import annotations

import math


class ValidationMonitor:
    def __init__(self, config: dict):
        self.enabled = bool(config.get("enabled", False))
        self.patience = int(config.get("patience", 6))
        self.min_steps = int(config.get("min_steps", 30000))
        self.min_relative_improvement = float(config.get("min_relative_improvement", 0.005))
        if self.patience < 1 or self.min_steps < 0:
            raise ValueError("early-stopping patience must be positive and min_steps nonnegative")
        if not 0 <= self.min_relative_improvement < 1:
            raise ValueError("min_relative_improvement must be in [0, 1)")
        self.reference = math.inf
        self.bad_checks = 0
        self.last_step = 0

    def observe(self, step: int, value: float) -> bool:
        if not math.isfinite(value):
            raise ValueError("validation loss must be finite")
        if step <= self.last_step:
            raise ValueError("validation steps must increase")
        self.last_step = step
        if not math.isfinite(self.reference) or value < self.reference - max(
            abs(self.reference) * self.min_relative_improvement, 1e-12
        ):
            self.reference, self.bad_checks = value, 0
        else:
            self.bad_checks += 1
        return self.enabled and step >= self.min_steps and self.bad_checks >= self.patience

    def state_dict(self) -> dict:
        return {"reference": self.reference, "bad_checks": self.bad_checks, "last_step": self.last_step}

    def load_state_dict(self, state: dict) -> None:
        self.reference = float(state["reference"])
        self.bad_checks = int(state["bad_checks"])
        self.last_step = int(state["last_step"])
