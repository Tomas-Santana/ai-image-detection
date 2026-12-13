from collections.abc import Callable
from math import isfinite
from typing import Any


class MaxMetricStopper:
    def __init__(self, patience: int, min_gain: float = 0.0) -> None:
        if patience < 1:
            raise ValueError("patience must be at least one evaluation")
        if min_gain < 0:
            raise ValueError("min_gain cannot be negative")
        self.patience = patience
        self.min_gain = min_gain
        self.best: float | None = None
        self.evaluations_without_gain = 0

    def observe(self, value: float, save_best: Callable[[], Any]) -> bool:
        """Record a maximized metric and return whether training should pause."""
        improved = isfinite(value) and (
            self.best is None or value > self.best + self.min_gain
        )
        if improved:
            self.best = value
            self.evaluations_without_gain = 0
            save_best()
            return False

        self.evaluations_without_gain += 1
        return self.evaluations_without_gain >= self.patience

    def reset_patience(self, min_gain: float | None = None) -> None:
        """Reset the stall counter while preserving the best observed metric."""
        if min_gain is not None:
            if min_gain < 0:
                raise ValueError("min_gain cannot be negative")
            self.min_gain = min_gain
        self.evaluations_without_gain = 0
