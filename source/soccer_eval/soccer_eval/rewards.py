from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .world import World


@dataclass(frozen=True)
class Reward:
    """One reward per policy.

    `terms(world, memory)` returns raw per-match tensors. Keys in `weights` are reward terms;
    any other key is a diagnostic, summed per episode under its own name. `memory` is a dict
    of per-match tensors kept across steps; the adapter zeroes a match's rows at its reset.
    """

    terms: Callable[[World, dict], dict[str, Tensor]]
    weights: dict[str, float]

    def __call__(self, world, memory):
        raw = self.terms(world, memory)
        rewards = {
            name: raw[name].float() * weight if weight != 0 else torch.zeros_like(raw[name], dtype=torch.float32)
            for name, weight in self.weights.items()
        }
        # The adapter can reset memory before the episode tracker reads these values.
        diagnostics = {
            name: value.to(dtype=torch.float32, copy=True) for name, value in raw.items() if name not in self.weights
        }
        return rewards, diagnostics
