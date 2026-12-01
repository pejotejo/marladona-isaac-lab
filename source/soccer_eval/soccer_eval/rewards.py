from collections.abc import Callable
from dataclasses import dataclass

from torch import Tensor

from .world import World


@dataclass(frozen=True)
class Reward:
    name: str
    fn: Callable[[World], Tensor]
    weight: float


def weighted_terms(rewards, world):
    return {r.name: r.fn(world).float() * r.weight for r in rewards}
