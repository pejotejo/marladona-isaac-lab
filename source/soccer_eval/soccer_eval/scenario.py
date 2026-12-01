from collections.abc import Callable
from dataclasses import dataclass, field
from math import pi
from pathlib import Path
from typing import Literal

from .behaviors import chase
from .metrics import Metric
from .rewards import Reward
from .spawn import Place

LEARNER = "learner"
IDLE = "idle"


@dataclass(frozen=True)
class Bot:
    role: Literal["player", "keeper"]


@dataclass(init=False, eq=False)
class Scripted:
    fn: Callable
    params: dict

    def __init__(self, fn, **params):
        self.fn = fn
        self.params = params


@dataclass(frozen=True)
class Checkpoint:
    path: Path | str


@dataclass(init=False)
class OneOf:
    controls: tuple
    weights: tuple | None

    def __init__(self, *controls, weights=None):
        if not controls or (weights is not None and
                            (len(weights) != len(controls) or min(weights) < 0 or sum(weights) <= 0)):
            raise ValueError("OneOf requires choices with positive total weight")
        self.controls = controls
        self.weights = tuple(weights) if weights is not None else None


@dataclass
class SelfPlay:
    pool: int = 5
    fallback: object = field(default_factory=lambda: Scripted(chase, speed=0.35))

    def __post_init__(self):
        if self.pool < 1:
            raise ValueError("SelfPlay pool must be positive")


@dataclass
class Robot:
    place: Place
    yaw: tuple[float, float] | str = "face_ball"
    control: str | Bot | Scripted | Checkpoint | OneOf | SelfPlay = LEARNER


@dataclass(eq=False)
class Scenario:
    name: str
    ball: Place
    own: list[Robot]
    opp: list[Robot]
    ball_speed: tuple[float, float] = (0.0, 0.0)
    ball_heading: tuple[float, float] = (-pi, pi)
    duration_s: float = 20.0
    end_on: tuple[str, ...] = ("goal", "ball_out")

    def __post_init__(self):
        if (
            not self.own
            or self.own[0].control != LEARNER
            or any(r.control == LEARNER for r in [*self.own[1:], *self.opp])
        ):
            raise ValueError("Exactly own[0] must be the learner")


@dataclass
class Stage:
    scenarios: dict[Scenario, float]
    until_iteration: int | None = None
    until: Callable[[dict], bool] | None = None
    min_iterations: int = 0

    def finished(self, iteration, entered, means=None):
        if iteration - entered < self.min_iterations:
            return False
        return ((self.until_iteration is not None and iteration >= self.until_iteration)
                or bool(means and self.until and self.until(means)))


@dataclass
class Curriculum:
    stages: list[Stage]


@dataclass
class FastSAC:
    overrides: dict = field(default_factory=dict)


@dataclass
class PolicySpec:
    name: str
    algorithm: FastSAC
    rewards: list[Reward]
    train: Curriculum
    eval: list[Scenario]
    metrics: list[Metric] = field(default_factory=list)
    field_level: tuple[int, int] = (3, 3)
    num_envs: int = 1024
    team_size: int = 3

    def __post_init__(self):
        train = {s for stage in self.train.stages for s in stage.scenarios}
        if not 1 <= self.team_size <= 5 or any(
            max(len(s.own), len(s.opp)) > self.team_size for s in [*train, *self.eval]
        ):
            raise ValueError("Roster must fit the configured team size (1–5)")
        names = [s.name for s in [*train, *self.eval]]
        if len(names) != len(set(names)):
            raise ValueError("Distinct training and evaluation scenarios require unique names")
